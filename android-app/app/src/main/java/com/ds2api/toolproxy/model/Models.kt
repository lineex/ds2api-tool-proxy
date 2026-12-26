package com.ds2api.toolproxy.model

import org.json.JSONArray
import org.json.JSONObject

const val DEEPSEEK_V4_FLASH_CONTEXT_LENGTH = 1048576
const val DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS = 393216

data class ProxyConfig(
    val upstreamBaseUrl: String = "http://127.0.0.1:8000",
    val upstreamApiKey: String = "",
    val upstreamProxy: String? = null,
    val proxyPort: Int = 5002,
    val proxyHost: String = "0.0.0.0",
    val proxyApiKeys: List<String> = emptyList(),
    val defaultModel: String = "dsv4",
    val forceDefaultModel: Boolean = false,
    val enableAutoRepair: Boolean = true,
    val maxRepairAttempts: Int = 2,
    val enableBuiltinWebsearch: Boolean = false,
    val thinkingMode: String = "auto", // auto | always | off
    val defaultReasoningEffort: String = "high", // low | medium | high | max
    val enableContextCompression: Boolean = true,
    val enableAutoContinue: Boolean = true,
    val maxContinueRounds: Int = 3,
    val enableSseKeepalive: Boolean = true,
    val autoStart: Boolean = false,
    val contextLength: Int = DEEPSEEK_V4_FLASH_CONTEXT_LENGTH,
    val maxOutputTokens: Int = DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS,
    val timeoutSeconds: Int = 600,
) {
    fun toJsonObject(includeAutoStart: Boolean = true): JSONObject {
        val obj = JSONObject()
        obj.put("upstream_base_url", upstreamBaseUrl)
        obj.put("upstream_api_key", upstreamApiKey)
        obj.put("upstream_proxy", upstreamProxy ?: JSONObject.NULL)
        obj.put("proxy_port", proxyPort)
        obj.put("proxy_host", proxyHost)
        val keysArr = JSONArray()
        proxyApiKeys.forEach { keysArr.put(it) }
        obj.put("proxy_api_keys", keysArr)
        obj.put("default_model", defaultModel)
        obj.put("force_default_model", forceDefaultModel)
        obj.put("enable_auto_repair", enableAutoRepair)
        obj.put("max_repair_attempts", maxRepairAttempts)
        obj.put("enable_builtin_websearch", enableBuiltinWebsearch)
        obj.put("thinking_mode", thinkingMode)
        obj.put("default_reasoning_effort", defaultReasoningEffort)
        obj.put("enable_context_compression", enableContextCompression)
        obj.put("enable_auto_continue", enableAutoContinue)
        obj.put("max_continue_rounds", maxContinueRounds)
        obj.put("enable_sse_keepalive", enableSseKeepalive)
        if (includeAutoStart) {
            obj.put("auto_start", autoStart)
        }
        obj.put("context_length", contextLength)
        obj.put("max_output_tokens", maxOutputTokens)
        obj.put("timeout_seconds", timeoutSeconds)
        return obj
    }

    companion object {
        fun fromJson(obj: JSONObject, base: ProxyConfig = ProxyConfig()): ProxyConfig {
            val keysList = if (obj.has("proxy_api_keys") && !obj.isNull("proxy_api_keys")) {
                val arr = obj.optJSONArray("proxy_api_keys")
                if (arr != null) {
                    (0 until arr.length())
                        .mapNotNull { arr.optString(it).trim().takeIf { s -> s.isNotEmpty() } }
                } else base.proxyApiKeys
            } else base.proxyApiKeys

            val ctxRaw = obj.optIntOrNull("context_length") ?: base.contextLength
            val safeCtx = if (ctxRaw < 8192) DEEPSEEK_V4_FLASH_CONTEXT_LENGTH else ctxRaw
            val maxOutRaw = obj.optIntOrNull("max_output_tokens") ?: base.maxOutputTokens
            val safeMaxOut = maxOutRaw.coerceAtLeast(1024)

            val proxyVal = if (obj.has("upstream_proxy")) {
                obj.optStringOrNull("upstream_proxy")?.trim()?.takeIf { it.isNotEmpty() }
            } else base.upstreamProxy

            val tmRaw = (obj.optStringOrNull("thinking_mode") ?: base.thinkingMode).trim().lowercase()
            val safeTm = if (tmRaw in setOf("auto", "always", "off")) tmRaw else "auto"

            val effRaw = (obj.optStringOrNull("default_reasoning_effort") ?: base.defaultReasoningEffort).trim().lowercase()
            val safeEff = if (effRaw in setOf("low", "medium", "high", "max")) effRaw else "high"

            return ProxyConfig(
                upstreamBaseUrl = obj.optStringOrNull("upstream_base_url")?.trim() ?: base.upstreamBaseUrl,
                upstreamApiKey = obj.optStringOrNull("upstream_api_key") ?: base.upstreamApiKey,
                upstreamProxy = proxyVal,
                proxyPort = (obj.optIntOrNull("proxy_port") ?: base.proxyPort).coerceIn(1, 65535),
                proxyHost = obj.optStringOrNull("proxy_host")?.trim()?.ifEmpty { "0.0.0.0" } ?: base.proxyHost,
                proxyApiKeys = keysList,
                defaultModel = obj.optStringOrNull("default_model")?.trim()?.ifEmpty { "dsv4" } ?: base.defaultModel,
                forceDefaultModel = obj.optBoolOrNull("force_default_model") ?: base.forceDefaultModel,
                enableAutoRepair = obj.optBoolOrNull("enable_auto_repair") ?: base.enableAutoRepair,
                maxRepairAttempts = (obj.optIntOrNull("max_repair_attempts") ?: base.maxRepairAttempts).coerceIn(0, 5),
                enableBuiltinWebsearch = obj.optBoolOrNull("enable_builtin_websearch") ?: base.enableBuiltinWebsearch,
                thinkingMode = safeTm,
                defaultReasoningEffort = safeEff,
                enableContextCompression = obj.optBoolOrNull("enable_context_compression") ?: base.enableContextCompression,
                enableAutoContinue = obj.optBoolOrNull("enable_auto_continue") ?: base.enableAutoContinue,
                maxContinueRounds = (obj.optIntOrNull("max_continue_rounds") ?: base.maxContinueRounds).coerceIn(0, 10),
                enableSseKeepalive = obj.optBoolOrNull("enable_sse_keepalive") ?: base.enableSseKeepalive,
                autoStart = obj.optBoolOrNull("auto_start") ?: base.autoStart,
                contextLength = safeCtx,
                maxOutputTokens = safeMaxOut,
                timeoutSeconds = (obj.optIntOrNull("timeout_seconds") ?: base.timeoutSeconds).coerceIn(10, 3600),
            )
        }
    }
}

data class FunctionCall(
    val name: String,
    val arguments: String = "{}",
)

data class ToolCall(
    val id: String,
    val type: String = "function",
    val function: FunctionCall,
)

data class ToolFunction(
    val name: String,
    val description: String = "",
    val parameters: JSONObject? = null,
    val strict: Boolean? = null,
)

data class Tool(
    val type: String = "function",
    val function: ToolFunction? = null,
    val name: String? = null,
    val description: String? = "",
    val parameters: JSONObject? = null,
    val strict: Boolean? = null,
) {
    fun resolvedFunction(): ToolFunction {
        if (function != null) return function
        return ToolFunction(
            name = name?.takeIf { it.isNotBlank() } ?: type.ifBlank { "unknown_tool" },
            description = description ?: "",
            parameters = parameters ?: JSONObject().put("type", "object").put("properties", JSONObject()),
            strict = strict,
        )
    }

    companion object {
        fun fromJson(obj: JSONObject): Tool {
            val tType = obj.optStringOrNull("type") ?: "function"
            val fnObj = obj.optJSONObject("function")
            return if (fnObj != null) {
                Tool(
                    type = tType,
                    function = ToolFunction(
                        name = fnObj.optStringOrNull("name") ?: obj.optStringOrNull("name") ?: tType,
                        description = fnObj.optStringOrNull("description") ?: "",
                        parameters = fnObj.optJSONObject("parameters")
                            ?: JSONObject().put("type", "object").put("properties", JSONObject()),
                        strict = fnObj.optBoolOrNull("strict"),
                    ),
                )
            } else {
                val tName = obj.optStringOrNull("name") ?: tType
                var tDesc = obj.optStringOrNull("description") ?: ""
                var tParams = obj.optJSONObject("parameters") ?: obj.optJSONObject("input_schema")
                if (tParams == null) {
                    when (tType) {
                        "web_search", "web_search_preview" -> {
                            tDesc = tDesc.ifEmpty { "Search the web for current information." }
                            tParams = JSONObject()
                                .put("type", "object")
                                .put("properties", JSONObject().put("query", JSONObject().put("type", "string")))
                                .put("required", JSONArray().put("query"))
                        }
                        "custom" -> {
                            tDesc = tDesc.ifEmpty { "Custom freeform tool $tName" }
                            tParams = JSONObject()
                                .put("type", "object")
                                .put("properties", JSONObject().put("input", JSONObject().put("type", "string")))
                                .put("required", JSONArray().put("input"))
                        }
                        "shell", "local_shell" -> {
                            tDesc = tDesc.ifEmpty { "Execute a local shell command." }
                            tParams = JSONObject()
                                .put("type", "object")
                                .put("properties", JSONObject().put("command", JSONObject().put("type", "array")))
                                .put("required", JSONArray().put("command"))
                        }
                    }
                }
                Tool(
                    type = tType,
                    function = ToolFunction(
                        name = tName,
                        description = tDesc,
                        parameters = tParams ?: JSONObject().put("type", "object").put("properties", JSONObject()),
                        strict = obj.optBoolOrNull("strict"),
                    ),
                )
            }
        }
    }
}

data class ChatMessage(
    val role: String,
    val content: Any? = "",
    val name: String? = null,
    val toolCalls: List<ToolCall>? = null,
    val toolCallId: String? = null,
) {
    companion object {
        fun fromJson(obj: JSONObject): ChatMessage {
            val role = obj.optStringOrNull("role") ?: "user"
            val rawContent = if (obj.has("content") && !obj.isNull("content")) obj.get("content") else ""
            val name = obj.optStringOrNull("name")
            val tcId = obj.optStringOrNull("tool_call_id")
            val tcArr = obj.optJSONArray("tool_calls")
            val parsedTcs = if (tcArr != null && tcArr.length() > 0) {
                (0 until tcArr.length()).mapNotNull { idx ->
                    val tcObj = tcArr.optJSONObject(idx) ?: return@mapNotNull null
                    val fnObj = tcObj.optJSONObject("function") ?: return@mapNotNull null
                    val rawArgs = if (fnObj.has("arguments") && !fnObj.isNull("arguments")) {
                        val a = fnObj.get("arguments")
                        if (a is JSONObject || a is JSONArray) a.toString() else a.toString()
                    } else "{}"
                    ToolCall(
                        id = tcObj.optStringOrNull("id") ?: "call_${java.util.UUID.randomUUID().toString().replace("-", "").take(12)}",
                        type = tcObj.optStringOrNull("type") ?: "function",
                        function = FunctionCall(
                            name = fnObj.optStringOrNull("name") ?: "",
                            arguments = rawArgs,
                        ),
                    )
                }
            } else null
            return ChatMessage(
                role = role,
                content = rawContent,
                name = name,
                toolCalls = parsedTcs,
                toolCallId = tcId,
            )
        }
    }
}

data class ChatCompletionRequest(
    val model: String? = null,
    val messages: List<ChatMessage>,
    val tools: List<Tool>? = null,
    val toolChoice: Any? = null,
    val parallelToolCalls: Boolean? = null,
    val stream: Boolean = false,
    val includeUsage: Boolean = false,
    val temperature: Double? = null,
    val topP: Double? = null,
    val maxTokens: Int? = null,
    val maxCompletionTokens: Int? = null,
    val stop: Any? = null,
    val presencePenalty: Double? = null,
    val frequencyPenalty: Double? = null,
    val responseFormat: Any? = null,
    val seed: Long? = null,
    val reasoningEffort: String? = null,
    val reasoning: JSONObject? = null,
    val enableThinking: Boolean? = null,
    val thinking: JSONObject? = null,
    val thinkingBudget: Int? = null,
    val chatTemplateKwargs: JSONObject? = null,
) {
    companion object {
        fun fromJson(obj: JSONObject): ChatCompletionRequest {
            val msgsArr = obj.optJSONArray("messages") ?: JSONArray()
            val msgs = (0 until msgsArr.length()).mapNotNull { i ->
                msgsArr.optJSONObject(i)?.let { ChatMessage.fromJson(it) }
            }
            val toolsArr = obj.optJSONArray("tools")
            val parsedTools = if (toolsArr != null && toolsArr.length() > 0) {
                (0 until toolsArr.length()).mapNotNull { i ->
                    toolsArr.optJSONObject(i)?.let { Tool.fromJson(it) }
                }
            } else null

            val toolChoice = if (obj.has("tool_choice") && !obj.isNull("tool_choice")) obj.get("tool_choice") else null
            val streamOpts = obj.optJSONObject("stream_options")
            val includeUsage = streamOpts?.optBoolOrNull("include_usage") ?: false
            val stopVal = if (obj.has("stop") && !obj.isNull("stop")) obj.get("stop") else null
            val respFmt = if (obj.has("response_format") && !obj.isNull("response_format")) obj.get("response_format") else null

            return ChatCompletionRequest(
                model = obj.optStringOrNull("model"),
                messages = msgs,
                tools = parsedTools,
                toolChoice = toolChoice,
                parallelToolCalls = obj.optBoolOrNull("parallel_tool_calls"),
                stream = obj.optBoolOrNull("stream") ?: false,
                includeUsage = includeUsage,
                temperature = obj.optDoubleOrNull("temperature"),
                topP = obj.optDoubleOrNull("top_p"),
                maxTokens = obj.optIntOrNull("max_tokens"),
                maxCompletionTokens = obj.optIntOrNull("max_completion_tokens"),
                stop = stopVal,
                presencePenalty = obj.optDoubleOrNull("presence_penalty"),
                frequencyPenalty = obj.optDoubleOrNull("frequency_penalty"),
                responseFormat = respFmt,
                seed = obj.optLongOrNull("seed"),
                reasoningEffort = obj.optStringOrNull("reasoning_effort"),
                reasoning = obj.optJSONObject("reasoning"),
                enableThinking = obj.optBoolOrNull("enable_thinking"),
                thinking = obj.optJSONObject("thinking"),
                thinkingBudget = obj.optIntOrNull("thinking_budget"),
                chatTemplateKwargs = obj.optJSONObject("chat_template_kwargs"),
            )
        }
    }
}

sealed class AgentEvent {
    data class Meta(val chunkId: String?, val usage: JSONObject?) : AgentEvent()
    object Ping : AgentEvent()
    data class Reasoning(val text: String) : AgentEvent()
    data class Text(val text: String) : AgentEvent()
    data class ToolCalls(val calls: List<ToolCall>) : AgentEvent()
    data class Finish(val reason: String) : AgentEvent()
    data class Error(val error: Throwable) : AgentEvent()
}

// ==================== Safe org.json Extensions ====================

fun JSONObject.optStringOrNull(key: String): String? {
    if (!has(key) || isNull(key)) return null
    val v = get(key)
    return if (v === JSONObject.NULL) null else v.toString()
}

fun JSONObject.optIntOrNull(key: String): Int? {
    if (!has(key) || isNull(key)) return null
    val v = get(key)
    return when (v) {
        is Number -> v.toInt()
        is String -> v.trim().toIntOrNull()
        else -> null
    }
}

fun JSONObject.optLongOrNull(key: String): Long? {
    if (!has(key) || isNull(key)) return null
    val v = get(key)
    return when (v) {
        is Number -> v.toLong()
        is String -> v.trim().toLongOrNull()
        else -> null
    }
}

fun JSONObject.optDoubleOrNull(key: String): Double? {
    if (!has(key) || isNull(key)) return null
    val v = get(key)
    return when (v) {
        is Number -> v.toDouble()
        is String -> v.trim().toDoubleOrNull()
        else -> null
    }
}

fun JSONObject.optBoolOrNull(key: String): Boolean? {
    if (!has(key) || isNull(key)) return null
    val v = get(key)
    return when (v) {
        is Boolean -> v
        is String -> when (v.trim().lowercase()) {
            "true", "1", "yes", "on" -> true
            "false", "0", "no", "off" -> false
            else -> null
        }
        is Number -> v.toInt() != 0
        else -> null
    }
}

fun JSONObject.shallowCopy(): JSONObject {
    val copy = JSONObject()
    val keys = keys()
    while (keys.hasNext()) {
        val k = keys.next()
        copy.put(k, get(k))
    }
    return copy
}
