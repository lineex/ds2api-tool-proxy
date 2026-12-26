package com.ds2api.toolproxy.server

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.core.UpstreamHttpClient
import com.ds2api.toolproxy.model.ChatCompletionRequest
import io.ktor.http.CacheControl
import io.ktor.http.ContentType
import io.ktor.http.HttpHeaders
import io.ktor.http.HttpMethod
import io.ktor.http.HttpStatusCode
import io.ktor.server.application.ApplicationCall
import io.ktor.server.application.ApplicationCallPipeline
import io.ktor.server.application.call
import io.ktor.server.cio.CIO
import io.ktor.server.engine.ApplicationEngine
import io.ktor.server.engine.embeddedServer
import io.ktor.server.request.httpMethod
import io.ktor.server.request.path
import io.ktor.server.request.receiveText
import io.ktor.server.response.cacheControl
import io.ktor.server.response.header
import io.ktor.server.response.respond
import io.ktor.server.response.respondText
import io.ktor.server.response.respondTextWriter
import io.ktor.server.routing.delete
import io.ktor.server.routing.get
import io.ktor.server.routing.options
import io.ktor.server.routing.post
import io.ktor.server.routing.routing
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject

class UnauthorizedException(message: String) : RuntimeException(message)

class LocalProxyServer(
    private val adminHtmlProvider: () -> String,
    private val onRestartRequested: () -> Unit = {},
    private val onStopRequested: () -> Unit = {},
) {
    private val serverLock = Any()
    private var engine: ApplicationEngine? = null

    fun start() {
        val cfg = ConfigManager.config
        synchronized(serverLock) {
            if (engine != null) return
            val created = embeddedServer(CIO, port = cfg.proxyPort, host = cfg.proxyHost) {
                intercept(ApplicationCallPipeline.Plugins) {
                    call.response.header(HttpHeaders.AccessControlAllowOrigin, "*")
                    call.response.header(HttpHeaders.AccessControlAllowMethods, "GET, POST, PUT, DELETE, OPTIONS")
                    call.response.header(HttpHeaders.AccessControlAllowHeaders, "Authorization, Content-Type, x-api-key, api-key, anthropic-version")
                    if (call.request.httpMethod == HttpMethod.Options) {
                        call.respond(HttpStatusCode.OK, "")
                        finish()
                    }
                }

                routing {
                    options("{...}") {
                        call.respond(HttpStatusCode.OK, "")
                    }

                    // ==================== Admin Console & Control APIs ====================
                    get("/admin") {
                        call.respondText(adminHtmlProvider(), ContentType.Text.Html)
                    }
                    get("/settings") {
                        call.respondText(adminHtmlProvider(), ContentType.Text.Html)
                    }

                    get("/api/config") {
                        val obj = ConfigManager.config.toJsonObject(includeAutoStart = true)
                        call.respondJson(obj)
                    }

                    post("/api/config") {
                        val body = JSONObject(call.receiveText())
                        val updated = ConfigManager.updateConfig(body)
                        UpstreamHttpClient.refreshClient()
                        LogBus.log("[Config] 配置已保存并生效 (Port=${updated.proxyPort}, Model=${updated.defaultModel}, AutoRepair=${updated.enableAutoRepair}, BuiltinSearch=${updated.enableBuiltinWebsearch})")
                        call.respondJson(JSONObject().put("status", "ok").put("config", updated.toJsonObject(includeAutoStart = true)))
                    }

                    get("/api/autostart") {
                        call.respondJson(JSONObject().put("enabled", ConfigManager.config.autoStart))
                    }

                    post("/api/autostart") {
                        val body = JSONObject(call.receiveText())
                        val enabled = body.optBoolean("enabled", false)
                        val updated = ConfigManager.updateConfig(JSONObject().put("auto_start", enabled))
                        call.respondJson(JSONObject().put("status", "ok").put("enabled", updated.autoStart))
                    }

                    post("/api/test-upstream") {
                        val body = JSONObject(call.receiveText())
                        val cfgNow = ConfigManager.config
                        val url = body.optString("upstream_base_url", cfgNow.upstreamBaseUrl)
                        val key = body.optString("upstream_api_key", cfgNow.upstreamApiKey)
                        val proxy = body.optString("upstream_proxy", cfgNow.upstreamProxy ?: "").ifBlank { null }
                        val res = withContext(Dispatchers.IO) {
                            UpstreamHttpClient.testUpstream(url, key, proxy)
                        }
                        call.respondJson(
                            JSONObject()
                                .put("ok", res.ok)
                                .put("status_code", res.statusCode)
                                .put("latency_ms", res.latencyMs)
                                .put("message", res.message),
                        )
                    }

                    get("/api/service/status") {
                        val cfgNow = ConfigManager.config
                        val ips = ConfigManager.getLocalIpAddresses()
                        call.respondJson(
                            JSONObject()
                                .put("running", ConfigManager.isServerRunning)
                                .put("port", cfgNow.proxyPort)
                                .put("host", cfgNow.proxyHost)
                                .put("local_url", "http://127.0.0.1:${cfgNow.proxyPort}")
                                .put("lan_urls", JSONArray(ips.map { "http://$it:${cfgNow.proxyPort}" }))
                                .put("logs", JSONArray(LogBus.getRecentLogs(120))),
                        )
                    }

                    post("/api/service/logs/clear") {
                        LogBus.clear()
                        call.respondJson(JSONObject().put("status", "ok"))
                    }

                    post("/api/service/restart") {
                        call.respondJson(JSONObject().put("status", "restarting"))
                        onRestartRequested()
                    }

                    post("/api/service/stop") {
                        call.respondJson(JSONObject().put("status", "stopping"))
                        onStopRequested()
                    }

                    // ==================== Health & Root ====================
                    get("/") {
                        val accept = call.request.headers[HttpHeaders.Accept].orEmpty()
                        if ("text/html" in accept) {
                            call.respondText(adminHtmlProvider(), ContentType.Text.Html)
                        } else {
                            call.respondJson(
                                JSONObject()
                                    .put("status", "ok")
                                    .put("service", "DeepSeek Tool Calling Proxy (Android)")
                                    .put("upstream", ConfigManager.config.upstreamBaseUrl),
                            )
                        }
                    }

                    for (p in listOf("/v1", "/v1/", "/healthz", "/readyz")) {
                        get(p) {
                            call.respondJson(
                                JSONObject()
                                    .put("status", "ok")
                                    .put("service", "DeepSeek Tool Calling Proxy (Android)")
                                    .put("upstream", ConfigManager.config.upstreamBaseUrl),
                            )
                        }
                    }

                    // ==================== OpenAI Models ====================
                    for (p in listOf("/v1/models", "/models")) {
                        get(p) { call.respondJson(OpenAiHandler.listModelsPayload()) }
                        get("$p/{model_id...}") {
                            val mid = call.parameters.getAll("model_id")?.joinToString("/") ?: ConfigManager.config.defaultModel
                            call.respondJson(OpenAiHandler.buildOpenAiModelEntry(mid))
                        }
                    }

                    // ==================== OpenAI Chat Completions ====================
                    for (p in listOf("/v1/chat/completions", "/chat/completions")) {
                        post(p) {
                            handleGuarded(call) { authHdr ->
                                val body = JSONObject(call.receiveText())
                                val req = ChatCompletionRequest.fromJson(body)
                                val out = OpenAiHandler.handleChatCompletion(req, authHeader = authHdr)
                                call.respondProxyOutput(out)
                            }
                        }
                    }

                    // ==================== OpenAI Responses API ====================
                    for (p in listOf("/v1/responses", "/responses")) {
                        post("$p/input_tokens") {
                            handleGuarded(call) { _ ->
                                val body = JSONObject(call.receiveText())
                                call.respondJson(ResponsesHandler.handleInputTokens(body))
                            }
                        }
                        post(p) {
                            handleGuarded(call) { authHdr ->
                                val body = JSONObject(call.receiveText())
                                val out = ResponsesHandler.handleResponsesCreate(body, authHeader = authHdr)
                                call.respondProxyOutput(out)
                            }
                        }
                        get("$p/{response_id}") {
                            handleGuarded(call) { _ ->
                                val id = call.parameters["response_id"].orEmpty()
                                val stored = ResponsesHandler.getStoredResponse(id)
                                if (stored != null) {
                                    call.respondJson(stored)
                                } else {
                                    call.respondJson(JSONObject().put("detail", "Response ID not found"), HttpStatusCode.NotFound)
                                }
                            }
                        }
                        delete("$p/{response_id}") {
                            handleGuarded(call) { _ ->
                                val id = call.parameters["response_id"].orEmpty()
                                val deleted = ResponsesHandler.deleteStoredResponse(id)
                                call.respondJson(JSONObject().put("id", id).put("object", "response").put("deleted", deleted))
                            }
                        }
                    }

                    // ==================== Anthropic Messages API ====================
                    get("/anthropic/v1/models") {
                        call.respondJson(AnthropicHandler.listModelsPayload())
                    }
                    get("/anthropic/v1/models/{model_id...}") {
                        val mid = call.parameters.getAll("model_id")?.joinToString("/") ?: "claude-sonnet-4-6"
                        call.respondJson(AnthropicHandler.buildModelEntry(mid))
                    }

                    for (p in listOf("/anthropic/v1/messages/count_tokens", "/v1/messages/count_tokens")) {
                        post(p) {
                            handleGuarded(call) { _ ->
                                val body = JSONObject(call.receiveText())
                                call.respondJson(AnthropicHandler.handleCountTokens(body))
                            }
                        }
                    }

                    for (p in listOf("/anthropic/v1/messages", "/v1/messages", "/messages")) {
                        post(p) {
                            handleGuarded(call) { authHdr ->
                                val body = JSONObject(call.receiveText())
                                val out = AnthropicHandler.handleMessages(body, authHeader = authHdr)
                                call.respondProxyOutput(out)
                            }
                        }
                    }
                }
            }
            created.start(wait = false)
            engine = created
            ConfigManager.isServerRunning = true
            LogBus.log("[Server] Ktor CIO 代理已启动 -> http://${cfg.proxyHost}:${cfg.proxyPort} (Upstream=${cfg.upstreamBaseUrl})")
        }
    }

    fun stop() {
        synchronized(serverLock) {
            val current = engine
            engine = null
            ConfigManager.isServerRunning = false
            if (current != null) {
                try {
                    current.stop(300, 1000)
                } catch (_: Exception) {
                }
                LogBus.log("[Server] 代理服务已停止")
            }
        }
    }

    private fun extractAndVerifyApiKey(call: ApplicationCall): String? {
        val authorization = call.request.headers[HttpHeaders.Authorization]
        val xApiKey = call.request.headers["x-api-key"]
        val apiKey = call.request.headers["api-key"]

        val allowed = ConfigManager.config.proxyApiKeys
        if (allowed.isNotEmpty()) {
            val token = when {
                !authorization.isNullOrBlank() -> authorization.replace("Bearer ", "").trim()
                !xApiKey.isNullOrBlank() -> xApiKey.trim()
                !apiKey.isNullOrBlank() -> apiKey.trim()
                else -> null
            }
            if (token.isNullOrEmpty() || token !in allowed) {
                throw UnauthorizedException("Invalid or Missing API Key")
            }
        }

        return when {
            !authorization.isNullOrBlank() -> authorization
            !xApiKey.isNullOrBlank() -> "Bearer $xApiKey"
            !apiKey.isNullOrBlank() -> "Bearer $apiKey"
            else -> null
        }
    }

    private suspend fun handleGuarded(call: ApplicationCall, block: suspend (authHdr: String?) -> Unit) {
        try {
            val authHdr = extractAndVerifyApiKey(call)
            block(authHdr)
        } catch (u: UnauthorizedException) {
            call.respondJson(JSONObject().put("detail", u.message ?: "Unauthorized"), HttpStatusCode.Unauthorized)
        } catch (e: Exception) {
            LogBus.log("[Global Error] ${call.request.httpMethod.value} ${call.request.path()}: ${e.message}")
            call.respondJson(
                JSONObject().put(
                    "error",
                    JSONObject()
                        .put("message", e.message ?: "Internal server error")
                        .put("type", "internal_error")
                        .put("code", 500),
                ),
                HttpStatusCode.InternalServerError,
            )
        }
    }

    private suspend fun ApplicationCall.respondJson(obj: JSONObject, status: HttpStatusCode = HttpStatusCode.OK) {
        respondText(obj.toString(), ContentType.Application.Json, status)
    }

    private suspend fun ApplicationCall.respondProxyOutput(out: ProxyHandlerOutput) {
        when (out) {
            is ProxyHandlerOutput.JsonResult -> respondJson(out.body)
            is ProxyHandlerOutput.StreamResult -> {
                response.cacheControl(CacheControl.NoCache(null))
                response.header("X-Accel-Buffering", "no")
                respondTextWriter(contentType = ContentType.Text.EventStream, status = HttpStatusCode.OK) {
                    out.events.collect { chunk ->
                        write(chunk)
                        flush()
                    }
                }
            }
        }
    }
}
