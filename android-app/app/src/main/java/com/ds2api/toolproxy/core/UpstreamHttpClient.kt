package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.model.shallowCopy
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.flowOn
import okhttp3.ConnectionPool
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.net.InetSocketAddress
import java.net.Proxy
import java.net.URI
import java.security.SecureRandom
import java.security.cert.X509Certificate
import java.util.concurrent.TimeUnit
import javax.net.ssl.SSLContext
import javax.net.ssl.TrustManager
import javax.net.ssl.X509TrustManager

object UpstreamHttpClient {

    private val JSON_MEDIA_TYPE = "application/json; charset=utf-8".toMediaType()
    private val poolLock = Any()

    @Volatile
    private var cachedClient: OkHttpClient? = null
    private var cachedSignature: String = ""

    fun adjustPayloadForTokenLimitError(reqPayload: JSONObject, errBody: String): Boolean {
        if (errBody.isEmpty()) return false
        val low = errBody.lowercase()

        val optParams = listOf(
            "reasoning_effort", "reasoning", "enable_thinking", "thinking",
            "thinking_budget", "chat_template_kwargs", "seed", "response_format",
            "presence_penalty", "frequency_penalty", "stop",
        )
        val hasRejectHint = listOf("unsupported", "not permitted", "unexpected", "unknown", "invalid", "extra", "unrecognized").any { it in low }
        if (hasRejectHint) {
            var stripped = false
            for (optParam in optParams) {
                if (reqPayload.has(optParam) && optParam in low) {
                    reqPayload.remove(optParam)
                    stripped = true
                }
            }
            if (stripped) return true
        }

        val ctxHints = listOf(
            "max_tokens", "max_completion_tokens", "context length", "max_model_len",
            "completion tokens", "context_length_exceeded", "prompt is too long", "too many tokens", "input tokens",
        )
        if (ctxHints.none { it in low }) return false

        val ctxRegex = Regex("maximum context length is (\\d+) tokens[\\s\\S]*?(\\d+)\\s+in the messages")
        val mCtx = ctxRegex.find(low)
        if (mCtx != null) {
            val maxLen = mCtx.groupValues[1].toIntOrNull() ?: 0
            val msgToks = mCtx.groupValues[2].toIntOrNull() ?: 0
            val msgsArr = reqPayload.optJSONArray("messages")
            if (msgToks >= maxLen - 1024 && msgsArr != null) {
                val msgList = (0 until msgsArr.length()).mapNotNull { msgsArr.optJSONObject(it) }
                val reserveOut = minOf(8192, maxOf(1024, maxLen / 5))
                val targetIn = maxOf(1024, maxLen - reserveOut - 256)
                val (compacted, changed) = ContextManager.compactMessagesForContext(msgList, targetIn)
                if (changed) {
                    val newArr = org.json.JSONArray()
                    compacted.forEach { newArr.put(it) }
                    reqPayload.put("messages", newArr)
                    val newIn = ContextManager.estimateMessagesTokens(compacted)
                    val curMax = (reqPayload.opt("max_tokens") as? Number)?.toInt() ?: reserveOut
                    reqPayload.put("max_tokens", maxOf(512, minOf(curMax, maxLen - newIn - 256)))
                    return true
                }
            }
            val currMax = (reqPayload.opt("max_tokens") as? Number)?.toInt()
            val safeMax = maxOf(512, maxLen - msgToks - 256)
            if (currMax != null && safeMax < currMax) {
                reqPayload.put("max_tokens", safeMax)
                return true
            }
        }

        val msgsArr = reqPayload.optJSONArray("messages")
        if (listOf("context_length_exceeded", "prompt is too long", "too many tokens", "input tokens").any { it in low } && msgsArr != null) {
            val msgList = (0 until msgsArr.length()).mapNotNull { msgsArr.optJSONObject(it) }
            val currEst = ContextManager.estimateMessagesTokens(msgList)
            if (currEst > 2048) {
                val (compacted, changed) = ContextManager.compactMessagesForContext(msgList, maxOf(1024, (currEst * 0.65).toInt()))
                if (changed) {
                    val newArr = org.json.JSONArray()
                    compacted.forEach { newArr.put(it) }
                    reqPayload.put("messages", newArr)
                    val curMax = (reqPayload.opt("max_tokens") as? Number)?.toInt()
                    if (curMax != null && curMax > 16384) reqPayload.put("max_tokens", 16384)
                    return true
                }
            }
        }

        if (!reqPayload.has("max_tokens")) return false
        val currObj = reqPayload.opt("max_tokens")
        val currMax = (currObj as? Number)?.toInt()
        if (currMax == null) {
            reqPayload.remove("max_tokens")
            return true
        }

        val capRegex = Regex("(?:at most|must be\\s*(?:<=|less than or equal to)|maximum(?:\\s+value)?(?:\\s+is)?)\\s*(\\d+)")
        val mCap = capRegex.find(low)
        if (mCap != null) {
            val capVal = mCap.groupValues[1].toIntOrNull() ?: 0
            val safeMax = maxOf(512, capVal - 64)
            if (safeMax < currMax) {
                reqPayload.put("max_tokens", safeMax)
                return true
            }
        }

        return when {
            currMax > 65536 -> {
                reqPayload.put("max_tokens", 65536)
                true
            }
            currMax > 16384 -> {
                reqPayload.put("max_tokens", 16384)
                true
            }
            else -> {
                reqPayload.remove("max_tokens")
                true
            }
        }
    }

    private fun parseJavaProxy(proxyUrl: String?): Proxy? {
        val raw = proxyUrl?.trim()?.takeIf { it.isNotEmpty() } ?: return null
        return try {
            val normalized = if ("://" in raw) raw else "http://$raw"
            val uri = URI(normalized)
            val host = uri.host ?: return null
            val port = if (uri.port > 0) uri.port else 7890
            val type = if (uri.scheme?.lowercase()?.startsWith("socks") == true) {
                Proxy.Type.SOCKS
            } else {
                Proxy.Type.HTTP
            }
            Proxy(type, InetSocketAddress(host, port))
        } catch (_: Exception) {
            null
        }
    }

    fun createOkHttpClient(
        timeoutSeconds: Int,
        connectTimeoutSeconds: Int = 15,
        proxyUrl: String? = null,
    ): OkHttpClient {
        val trustManager = object : X509TrustManager {
            override fun checkClientTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun checkServerTrusted(chain: Array<out X509Certificate>?, authType: String?) {}
            override fun getAcceptedIssuers(): Array<X509Certificate> = emptyArray()
        }
        val sslContext = SSLContext.getInstance("TLS").apply {
            init(null, arrayOf<TrustManager>(trustManager), SecureRandom())
        }
        val builder = OkHttpClient.Builder()
            .connectionPool(ConnectionPool(20, 60, TimeUnit.SECONDS))
            .connectTimeout(connectTimeoutSeconds.toLong(), TimeUnit.SECONDS)
            .readTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .writeTimeout(timeoutSeconds.toLong(), TimeUnit.SECONDS)
            .sslSocketFactory(sslContext.socketFactory, trustManager)
            .hostnameVerifier { _, _ -> true }
            .retryOnConnectionFailure(true)

        parseJavaProxy(proxyUrl)?.let { builder.proxy(it) }
        return builder.build()
    }

    fun getClient(): OkHttpClient {
        val cfg = ConfigManager.config
        val sig = "${cfg.timeoutSeconds}|${cfg.upstreamProxy.orEmpty()}"
        synchronized(poolLock) {
            val existing = cachedClient
            if (existing != null && cachedSignature == sig) {
                return existing
            }
            val created = createOkHttpClient(
                timeoutSeconds = cfg.timeoutSeconds,
                connectTimeoutSeconds = 15,
                proxyUrl = cfg.upstreamProxy,
            )
            cachedClient = created
            cachedSignature = sig
            return created
        }
    }

    fun refreshClient() {
        synchronized(poolLock) {
            cachedClient = null
            cachedSignature = ""
        }
        getClient()
    }

    data class UpstreamTestResult(
        val ok: Boolean,
        val statusCode: Int,
        val latencyMs: Long,
        val message: String,
    )

    fun testUpstream(baseUrl: String, apiKey: String, proxyUrl: String?): UpstreamTestResult {
        val clean = baseUrl.trim().trimEnd('/')
        if (clean.isEmpty()) {
            return UpstreamTestResult(false, 0, 0, "Empty upstream URL")
        }
        val target = if (clean.endsWith("/v1")) "$clean/models" else "$clean/v1/models"
        val start = System.currentTimeMillis()
        return try {
            val client = createOkHttpClient(timeoutSeconds = 10, connectTimeoutSeconds = 6, proxyUrl = proxyUrl)
            val reqB = Request.Builder().url(target).get()
            if (apiKey.isNotEmpty()) {
                reqB.header("Authorization", "Bearer $apiKey")
            }
            client.newCall(reqB.build()).execute().use { resp ->
                val latency = System.currentTimeMillis() - start
                UpstreamTestResult(
                    ok = resp.isSuccessful,
                    statusCode = resp.code,
                    latencyMs = latency,
                    message = "HTTP Status ${resp.code}",
                )
            }
        } catch (e: Exception) {
            val latency = System.currentTimeMillis() - start
            UpstreamTestResult(false, 0, latency, e.message ?: "Connection failed")
        }
    }

    fun streamUpstreamLines(
        url: String,
        payload: JSONObject,
        headers: Map<String, String>,
        fallbackUrl: String? = null,
    ): Flow<String> = flow {
        var chosenUrl = url
        val maxAttempts = 4
        val reqPayload = payload.shallowCopy()
        var receivedLines = 0
        val client = getClient()

        for (attempt in 0 until maxAttempts) {
            currentCoroutineContext().ensureActive()
            val reqBuilder = Request.Builder()
                .url(chosenUrl)
                .post(reqPayload.toString().toRequestBody(JSON_MEDIA_TYPE))
            for ((k, v) in headers) {
                reqBuilder.header(k, v)
            }

            val call = client.newCall(reqBuilder.build())
            try {
                call.execute().use { resp ->
                    if (resp.code != 200) {
                        val errBody = resp.body?.string().orEmpty()
                        LogBus.log("[HTTPClient Upstream Error HTTP ${resp.code}] (${attempt + 1}/$maxAttempts, url=$chosenUrl): ${errBody.take(300)}")
                        if (resp.code == 400 && attempt < maxAttempts - 1 && adjustPayloadForTokenLimitError(reqPayload, errBody)) {
                            LogBus.log("[HTTPClient Auto-Adjust] Adjusted payload -> max_tokens=${reqPayload.opt("max_tokens")} and retrying...")
                            return@use
                        }
                        if (resp.code == 404 && !fallbackUrl.isNullOrEmpty() && chosenUrl != fallbackUrl) {
                            chosenUrl = fallbackUrl
                            return@use
                        }
                        throw IOException("Upstream HTTP ${resp.code}: ${errBody.take(400)}")
                    }

                    val body = resp.body ?: throw IOException("Empty upstream response body")
                    val source = body.source()
                    while (true) {
                        currentCoroutineContext().ensureActive()
                        val line = source.readUtf8Line() ?: break
                        if (line.isNotEmpty()) {
                            receivedLines++
                            emit(line)
                        }
                    }
                    return@flow
                }
            } catch (e: Exception) {
                call.cancel()
                currentCoroutineContext().ensureActive()
                if (receivedLines > 0 && e is IOException) {
                    LogBus.log("[HTTPClient] Stream closed cleanly after $receivedLines line(s).")
                    return@flow
                }
                if (attempt < maxAttempts - 1) {
                    kotlinx.coroutines.delay(350L * (attempt + 1))
                    continue
                }
                throw e
            }
        }
    }.flowOn(Dispatchers.IO)
}
