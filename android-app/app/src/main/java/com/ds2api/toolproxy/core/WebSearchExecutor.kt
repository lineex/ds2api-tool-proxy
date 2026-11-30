package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.ToolFunction
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.FormBody
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONArray
import org.json.JSONObject
import java.net.HttpURLConnection
import java.net.URLEncoder
import java.util.concurrent.TimeUnit

object WebSearchExecutor {

    val BUILTIN_WEBSEARCH_TOOLS: List<Tool> = listOf(
        Tool(
            type = "function",
            function = ToolFunction(
                name = "websearch",
                description = "Search the internet for real-time news, facts, documentation, prices, or current events. " +
                    "Use this whenever up-to-date information or verification is needed.",
                parameters = JSONObject()
                    .put("type", "object")
                    .put(
                        "properties",
                        JSONObject()
                            .put(
                                "query",
                                JSONObject().put("type", "string").put("description", "Concise search query keywords"),
                            )
                            .put(
                                "max_results",
                                JSONObject().put("type", "integer").put("description", "Maximum number of results to return (default 6)"),
                            ),
                    )
                    .put("required", JSONArray().put("query")),
            ),
        ),
        Tool(
            type = "function",
            function = ToolFunction(
                name = "webfetch",
                description = "Fetch and extract readable plain text from a specific HTTP/HTTPS webpage URL.",
                parameters = JSONObject()
                    .put("type", "object")
                    .put(
                        "properties",
                        JSONObject().put(
                            "url",
                            JSONObject().put("type", "string").put("description", "Target webpage URL starting with http:// or https://"),
                        ),
                    )
                    .put("required", JSONArray().put("url")),
            ),
        ),
    )

    val BUILTIN_TOOL_NAMES = setOf("websearch", "webfetch")

    private const val UA =
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"

    private fun htmlUnescape(s: String): String {
        return s
            .replace("&amp;", "&")
            .replace("&lt;", "<")
            .replace("&gt;", ">")
            .replace("&quot;", "\"")
            .replace("&#39;", "'")
            .replace("&apos;", "'")
            .replace("&nbsp;", " ")
            .let { str ->
                Regex("&#(\\d+);").replace(str) { m ->
                    val code = m.groupValues[1].toIntOrNull() ?: return@replace m.value
                    code.toChar().toString()
                }
            }
            .let { str ->
                Regex("&#x([0-9a-fA-F]+);").replace(str) { m ->
                    val code = m.groupValues[1].toIntOrNull(16) ?: return@replace m.value
                    code.toChar().toString()
                }
            }
    }

    fun stripHtml(raw: String): String {
        var txt = Regex("<(script|style|noscript|svg)[^>]*>[\\s\\S]*?</\\1>", RegexOption.IGNORE_CASE).replace(raw, " ")
        txt = Regex("<[^>]+>").replace(txt, " ")
        txt = htmlUnescape(txt)
        txt = Regex("\\s+").replace(txt, " ").trim()
        return txt
    }

    fun parseDdgLite(htmlBody: String, maxResults: Int): List<JSONObject> {
        val results = ArrayList<JSONObject>()
        val links = Regex(
            """<a[^>]+class=["'][^"']*result-link[^"']*["'][^>]+href=["']([^"']+)["'][^>]*>([\s\S]*?)</a>""",
            RegexOption.IGNORE_CASE,
        ).findAll(htmlBody).toList()
        val snippets = Regex(
            """<td[^>]+class=["'][^"']*result-snippet[^"']*["'][^>]*>([\s\S]*?)</td>""",
            RegexOption.IGNORE_CASE,
        ).findAll(htmlBody).toList()

        for (i in 0 until minOf(links.size, maxResults)) {
            val lm = links[i]
            val url = htmlUnescape(lm.groupValues[1]).trim()
            val title = stripHtml(lm.groupValues[2])
            val snippet = if (i < snippets.size) stripHtml(snippets[i].groupValues[1]) else ""
            if (url.isNotEmpty() && title.isNotEmpty()) {
                results.add(JSONObject().put("title", title).put("url", url).put("snippet", snippet))
            }
        }
        return results
    }

    fun parseDdgHtml(htmlBody: String, maxResults: Int): List<JSONObject> {
        val results = ArrayList<JSONObject>()
        val splitPat = Regex("""<div[^>]+class=["'][^"']*result__body[^"']*["']""", RegexOption.IGNORE_CASE)
        val linkPat = Regex("""<a[^>]+class=["'][^"']*result__a[^"']*["'][^>]+href=["']([^"']+)["'][^>]*>([\s\S]*?)</a>""", RegexOption.IGNORE_CASE)
        val snipPat = Regex("""class=["'][^"']*result__snippet[^"']*["'][^>]*>([\s\S]*?)</(?:a|div|span)>""", RegexOption.IGNORE_CASE)
        val blocks = splitPat.split(htmlBody)
        for (idx in 1 until blocks.size) {
            val b = blocks[idx]
            val lm = linkPat.find(b) ?: continue
            val url = htmlUnescape(lm.groupValues[1]).trim()
            val title = stripHtml(lm.groupValues[2])
            val sm = snipPat.find(b)
            val snippet = if (sm != null) stripHtml(sm.groupValues[1]) else ""
            if (url.isNotEmpty() && title.isNotEmpty()) {
                results.add(JSONObject().put("title", title).put("url", url).put("snippet", snippet))
            }
            if (results.size >= maxResults) break
        }
        return results
    }

    fun parseBingHtml(htmlBody: String, maxResults: Int): List<JSONObject> {
        val results = ArrayList<JSONObject>()
        val algoPat = Regex("""<li[^>]+class=["'][^"']*b_algo[^"']*["'][^>]*>([\s\S]*?)</li>""", RegexOption.IGNORE_CASE)
        val linkPat = Regex("""<h2[^>]*>\s*<a[^>]+href=["']([^"']+)["'][^>]*>([\s\S]*?)</a>""", RegexOption.IGNORE_CASE)
        val snipPat = Regex("""<div[^>]+class=["'][^"']*b_caption[^"']*["'][^>]*>([\s\S]*?)</div>""", RegexOption.IGNORE_CASE)

        for (bm in algoPat.findAll(htmlBody)) {
            val block = bm.groupValues[1]
            val lm = linkPat.find(block) ?: continue
            val url = htmlUnescape(lm.groupValues[1]).trim()
            val title = stripHtml(lm.groupValues[2])
            val sm = snipPat.find(block)
            val snippet = if (sm != null) stripHtml(sm.groupValues[1]) else ""
            if (url.startsWith("http") && title.isNotEmpty()) {
                results.add(JSONObject().put("title", title).put("url", url).put("snippet", snippet))
            }
            if (results.size >= maxResults) break
        }
        return results
    }

    private fun buildSearchClient(): OkHttpClient {
        val base = UpstreamHttpClient.createOkHttpClient(
            timeoutSeconds = 12,
            connectTimeoutSeconds = 6,
            proxyUrl = ConfigManager.config.upstreamProxy,
        )
        return base.newBuilder()
            .followRedirects(true)
            .readTimeout(12, TimeUnit.SECONDS)
            .connectTimeout(6, TimeUnit.SECONDS)
            .build()
    }

    suspend fun executeWebsearch(query: String, maxResults: Int = 6): String = withContext(Dispatchers.IO) {
        val q = query.trim()
        if (q.isEmpty()) {
            return@withContext JSONObject().put("error", "Empty search query").toString()
        }
        val limit = maxResults.coerceIn(1, 10)
        val client = buildSearchClient()

        data class Backend(
            val name: String,
            val buildReq: () -> Request,
            val parser: (String, Int) -> List<JSONObject>,
        )

        val encQ = URLEncoder.encode(q, "UTF-8")
        val backends = listOf(
            Backend(
                name = "bing",
                buildReq = {
                    Request.Builder()
                        .url("https://cn.bing.com/search?q=$encQ&count=$limit")
                        .header("User-Agent", UA)
                        .header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
                        .get()
                        .build()
                },
                parser = ::parseBingHtml,
            ),
            Backend(
                name = "ddg_lite",
                buildReq = {
                    Request.Builder()
                        .url("https://lite.duckduckgo.com/lite/")
                        .header("User-Agent", UA)
                        .header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
                        .post(FormBody.Builder().add("q", q).build())
                        .build()
                },
                parser = ::parseDdgLite,
            ),
            Backend(
                name = "ddg_html",
                buildReq = {
                    Request.Builder()
                        .url("https://html.duckduckgo.com/html/?q=$encQ")
                        .header("User-Agent", UA)
                        .header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
                        .get()
                        .build()
                },
                parser = ::parseDdgHtml,
            ),
        )

        for (b in backends) {
            try {
                client.newCall(b.buildReq()).execute().use { resp ->
                    if (resp.code == HttpURLConnection.HTTP_OK) {
                        val bodyStr = resp.body?.string().orEmpty()
                        if (bodyStr.isNotEmpty()) {
                            val parsed = b.parser(bodyStr, limit)
                            if (parsed.isNotEmpty()) {
                                val arr = JSONArray()
                                parsed.forEach { arr.put(it) }
                                return@withContext JSONObject()
                                    .put("engine", b.name)
                                    .put("query", q)
                                    .put("results", arr)
                                    .toString()
                            }
                        }
                    }
                }
            } catch (_: Exception) {
                continue
            }
        }

        JSONObject()
            .put("query", q)
            .put("results", JSONArray())
            .put("note", "No search results parsed from upstream search engines.")
            .toString()
    }

    suspend fun executeWebfetch(url: String, maxChars: Int = 10000): String = withContext(Dispatchers.IO) {
        val target = url.trim()
        if (!target.startsWith("http://") && !target.startsWith("https://")) {
            return@withContext JSONObject().put("error", "Invalid URL: must start with http:// or https://").toString()
        }
        val client = buildSearchClient()
        try {
            val req = Request.Builder()
                .url(target)
                .header("User-Agent", UA)
                .header("Accept-Language", "zh-CN,zh;q=0.9,en;q=0.8")
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    return@withContext JSONObject().put("url", target).put("error", "HTTP ${resp.code}").toString()
                }
                val raw = resp.body?.string().orEmpty()
                var text = stripHtml(raw)
                if (text.length > maxChars) {
                    text = text.take(maxChars) + "\n...[truncated]"
                }
                return@withContext JSONObject().put("url", target).put("content", text).toString()
            }
        } catch (e: Exception) {
            JSONObject().put("url", target).put("error", e.message ?: "Request failed").toString()
        }
    }

    suspend fun executeBuiltinToolCall(tc: ToolCall): String {
        val fnName = tc.function.name
        val argsObj = try {
            val raw = tc.function.arguments.trim()
            if (raw.isEmpty()) JSONObject() else JSONObject(raw)
        } catch (_: Exception) {
            JSONObject()
        }
        return when (fnName) {
            "websearch" -> {
                val q = argsObj.optString("query", "")
                val maxRes = argsObj.optInt("max_results", 6).takeIf { it > 0 } ?: 6
                executeWebsearch(q, maxRes)
            }
            "webfetch" -> executeWebfetch(argsObj.optString("url", ""))
            else -> JSONObject().put("error", "Unknown built-in tool: $fnName").toString()
        }
    }
}
