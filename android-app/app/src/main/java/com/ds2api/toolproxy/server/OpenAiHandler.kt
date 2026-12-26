package com.ds2api.toolproxy.server

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.core.AgentLoop
import com.ds2api.toolproxy.core.ContextManager
import com.ds2api.toolproxy.core.ExtractedChunk
import com.ds2api.toolproxy.core.MessageConverter
import com.ds2api.toolproxy.core.PromptInjector
import com.ds2api.toolproxy.core.ToolParser
import com.ds2api.toolproxy.core.ToolValidator
import com.ds2api.toolproxy.core.UpstreamHttpClient
import com.ds2api.toolproxy.core.WebSearchExecutor
import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.ChatCompletionRequest
import com.ds2api.toolproxy.model.DEEPSEEK_V4_FLASH_CONTEXT_LENGTH
import com.ds2api.toolproxy.model.DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.optStringOrNull
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.json.JSONArray
import org.json.JSONObject

sealed class ProxyHandlerOutput {
    data class JsonResult(val body: JSONObject) : ProxyHandlerOutput()
    data class StreamResult(val events: Flow<String>) : ProxyHandlerOutput()
}

object OpenAiHandler {

    private val VALID_FINISH_REASONS = setOf("stop", "length", "tool_calls", "content_filter")
    private val FINISH_KEYS = setOf("finish_reason", "finishreason", "stop_reason", "stopreason", "reason")
    private val RAW_FINISH_PAT = Regex("\"(finish_reason|finishReason|stop_reason|reason)\"\\s*:\\s*\"([^\"]*)\"")

    fun sanitizeAnyObj(obj: Any?): Pair<Any?, String?> {
        var detectedFinish: String? = null
        return when (obj) {
            is JSONObject -> {
                val newObj = JSONObject()
                val keys = obj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    val v = obj.get(k)
                    if (k.lowercase() in FINISH_KEYS) {
                        if (v !== JSONObject.NULL) {
                            val vLow = v.toString().lowercase()
                            val normVal = if (vLow in VALID_FINISH_REASONS) vLow else "stop"
                            newObj.put(k, normVal)
                            if (k.lowercase() in setOf("finish_reason", "finishreason") || detectedFinish == null) {
                                detectedFinish = normVal
                            }
                        } else {
                            newObj.put(k, JSONObject.NULL)
                        }
                    } else {
                        val (subV, subFinish) = sanitizeAnyObj(v)
                        newObj.put(k, subV ?: JSONObject.NULL)
                        if (subFinish != null && detectedFinish == null) detectedFinish = subFinish
                    }
                }
                newObj to detectedFinish
            }
            is JSONArray -> {
                val newArr = JSONArray()
                for (i in 0 until obj.length()) {
                    val (subItem, subFinish) = sanitizeAnyObj(obj.get(i))
                    newArr.put(subItem ?: JSONObject.NULL)
                    if (subFinish != null && detectedFinish == null) detectedFinish = subFinish
                }
                newArr to detectedFinish
            }
            else -> obj to null
        }
    }

    fun sanitizeRawLine(lineStr: String): String {
        return RAW_FINISH_PAT.replace(lineStr) { m ->
            val key = m.groupValues[1]
            val vLow = m.groupValues[2].lowercase()
            val norm = if (vLow in VALID_FINISH_REASONS) vLow else "stop"
            "\"$key\":\"$norm\""
        }
    }

    fun mapModelName(reqModel: String?): String {
        val cfg = ConfigManager.config
        val upstreamDefault = cfg.defaultModel.ifEmpty { "dsv4" }
        if (cfg.forceDefaultModel || reqModel.isNullOrBlank()) return upstreamDefault

        val cleaned = reqModel.lowercase().trim()
        val aliases = setOf(
            "deepseek-chat", "deepseek-reasoner", "deepseek-v3", "deepseek-r1",
            "deepseek-ai/deepseek-v3", "deepseek-ai/deepseek-r1",
            "deepseek-v4", "deepseek-v4-flash", "deepseek-v4-flash-w8a8-mtp",
            "deepseek-ai/deepseek-v4", "deepseek-flash", "dsv4",
            "default", "auto", "chat", "o1", "o3", "o4",
        )
        val foreignPrefixes = listOf("deepseek", "claude-", "gpt-", "o1-", "o3-", "o4-", "codex", "gemini-")
        if (cleaned in aliases || foreignPrefixes.any { cleaned.startsWith(it) }) {
            return upstreamDefault
        }
        return reqModel
    }

    fun buildUpstreamUrls(baseUrl: String): Pair<String, String?> {
        val url = baseUrl.trim().trimEnd('/')
        if (url.endsWith("/chat/completions")) return url to null
        if (url.endsWith("/v1")) return "$url/chat/completions" to "${url.dropLast(3)}/chat/completions"
        return "$url/v1/chat/completions" to "$url/chat/completions"
    }

    fun computeEffectiveMaxTokens(convertedMessages: List<JSONObject>, requestedMaxTokens: Int? = null): Int {
        val cfg = ConfigManager.config
        val ctxLimit = cfg.contextLength.coerceAtLeast(8192)
        val maxOutCap = cfg.maxOutputTokens.coerceAtLeast(4096)

        val estInputTokens = maxOf(64, ContextManager.estimateMessagesTokens(convertedMessages))
        val remainingCtx = maxOf(4096, ctxLimit - estInputTokens - 1024)

        return if (requestedMaxTokens != null && requestedMaxTokens > 0) {
            minOf(requestedMaxTokens, maxOutCap, remainingCtx)
        } else {
            minOf(maxOutCap, remainingCtx)
        }
    }

    fun buildCleanPayload(
        request: ChatCompletionRequest,
        convertedMessages: List<JSONObject>,
        thinkingEnabled: Boolean = false,
        thinkingEffort: String? = null,
    ): JSONObject {
        val payload = JSONObject()
        payload.put("model", mapModelName(request.model))
        val msgArr = JSONArray()
        convertedMessages.forEach { msgArr.put(it) }
        payload.put("messages", msgArr)
        payload.put("stream", true)
        request.temperature?.let { payload.put("temperature", it) }
        request.topP?.let { payload.put("top_p", it) }
        val effectiveMax = request.maxTokens ?: request.maxCompletionTokens
        payload.put("max_tokens", computeEffectiveMaxTokens(convertedMessages, effectiveMax))
        request.stop?.let { payload.put("stop", it) }
        request.presencePenalty?.let { payload.put("presence_penalty", it) }
        request.frequencyPenalty?.let { payload.put("frequency_penalty", it) }
        request.seed?.let { payload.put("seed", it) }
        request.responseFormat?.let { payload.put("response_format", it) }
        val reqEff = request.reasoningEffort ?: request.reasoning?.optStringOrNull("effort")
        if (!reqEff.isNullOrEmpty()) {
            payload.put("reasoning_effort", reqEff)
        } else if (thinkingEnabled && !thinkingEffort.isNullOrEmpty() && ConfigManager.config.thinkingMode == "always") {
            payload.put("reasoning_effort", if (thinkingEffort == "max") "high" else thinkingEffort)
        }
        request.enableThinking?.let { payload.put("enable_thinking", it) }
        request.chatTemplateKwargs?.let { payload.put("chat_template_kwargs", it) }
        return payload
    }

    fun extractChunkFields(rawData: String): ExtractedChunk {
        val sanitized = sanitizeRawLine(rawData)
        val parsed = JSONObject(sanitized)
        val cid = parsed.optStringOrNull("id")
        val (cleanAny, baseFinish) = sanitizeAnyObj(parsed)
        val chunk = cleanAny as JSONObject
        var detectedFinish = baseFinish

        var deltaContent = ""
        var deltaReasoning = ""
        var deltaToolCalls: JSONArray? = null

        val choices = chunk.optJSONArray("choices")
        if (choices != null && choices.length() > 0) {
            val c0 = choices.optJSONObject(0)
            if (c0 != null) {
                c0.optStringOrNull("finish_reason")?.let { detectedFinish = it }
                val delta = c0.optJSONObject("delta")
                if (delta != null) {
                    deltaContent = delta.optStringOrNull("content") ?: ""
                    deltaReasoning = delta.optStringOrNull("reasoning_content")
                        ?: delta.optStringOrNull("reasoning")
                        ?: delta.optStringOrNull("thinking")
                        ?: ""
                    deltaToolCalls = delta.optJSONArray("tool_calls")
                }
            }
        }
        val usage = chunk.optJSONObject("usage")
        return ExtractedChunk(cid, deltaContent, deltaReasoning, deltaToolCalls, detectedFinish, usage)
    }

    fun buildOpenAiModelEntry(mid: String): JSONObject {
        val cfg = ConfigManager.config
        val ctxLen = cfg.contextLength.takeIf { it > 0 } ?: DEEPSEEK_V4_FLASH_CONTEXT_LENGTH
        val maxOut = cfg.maxOutputTokens.takeIf { it > 0 } ?: DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS
        return JSONObject()
            .put("id", mid)
            .put("object", "model")
            .put("created", System.currentTimeMillis() / 1000)
            .put("owned_by", "local-deepseek")
            .put("context_length", ctxLen)
            .put("context_window", ctxLen)
            .put("max_model_len", ctxLen)
            .put("max_context_length", ctxLen)
            .put("max_input_tokens", ctxLen)
            .put("max_tokens", maxOut)
            .put("max_output_tokens", maxOut)
            .put("max_completion_tokens", maxOut)
            .put("limits", JSONObject().put("context", ctxLen).put("output", maxOut))
            .put(
                "capabilities",
                JSONObject()
                    .put("tool_calling", true)
                    .put("function_calling", true)
                    .put("reasoning", true)
                    .put("streaming", true)
                    .put("vision", true),
            )
            .put(
                "supported_parameters",
                JSONArray(
                    listOf(
                        "tools", "tool_choice", "parallel_tool_calls", "max_tokens",
                        "max_completion_tokens", "temperature", "top_p", "stop",
                        "stream", "stream_options", "response_format", "seed",
                    ),
                ),
            )
    }

    fun listModelsPayload(): JSONObject {
        val modelIds = linkedSetOf(
            ConfigManager.config.defaultModel,
            "deepseek-v4-flash",
            "deepseek-flash",
            "dsv4",
            "deepseek-chat",
            "deepseek-reasoner",
            "deepseek-ai/DeepSeek-V3",
            "deepseek-ai/DeepSeek-R1",
        )
        val arr = JSONArray()
        modelIds.filter { it.isNotBlank() }.forEach { arr.put(buildOpenAiModelEntry(it)) }
        return JSONObject().put("object", "list").put("data", arr)
    }

    suspend fun handleChatCompletion(request: ChatCompletionRequest, authHeader: String? = null): ProxyHandlerOutput {
        val cfg = ConfigManager.config
        val (primaryUrl, fallbackUrl) = buildUpstreamUrls(cfg.upstreamBaseUrl)

        val hasClientTools = !request.tools.isNullOrEmpty()
        val builtinWebsearchActive = !hasClientTools && cfg.enableBuiltinWebsearch && !ToolValidator.isToolChoiceNone(request.toolChoice)
        val effectiveTools = request.tools ?: if (builtinWebsearchActive) WebSearchExecutor.BUILTIN_WEBSEARCH_TOOLS else null
        val thinkingCfg = PromptInjector.resolveThinkingConfig(
            model = request.model,
            reasoningEffort = request.reasoningEffort,
            reasoning = request.reasoning,
            enableThinking = request.enableThinking,
            thinking = request.thinking,
            thinkingBudget = request.thinkingBudget,
            configThinkingMode = cfg.thinkingMode,
            configDefaultEffort = cfg.defaultReasoningEffort,
        )

        LogBus.log("[Proxy] Chat -> Model: ${request.model ?: cfg.defaultModel}, Stream: ${request.stream}, Tools: ${request.tools?.size ?: 0}, Thinking: ${if (thinkingCfg.enabled) thinkingCfg.effort else "off"}")

        val headers = HashMap<String, String>()
        headers["Content-Type"] = "application/json"
        if (cfg.upstreamApiKey.isNotEmpty()) {
            headers["Authorization"] = "Bearer ${cfg.upstreamApiKey}"
        } else if (!authHeader.isNullOrEmpty()) {
            headers["Authorization"] = authHeader
        }

        val targetModel = mapModelName(request.model)
        val (softInputCap, _) = UpstreamHttpClient.getEffectiveInputCap(
            primaryUrl,
            targetModel,
            maxOf(4096, cfg.contextLength.coerceAtLeast(8192) - 8192),
        )
        val convertedMsgs = MessageConverter.convertMessages(
            messages = request.messages,
            tools = effectiveTools,
            toolChoice = request.toolChoice,
            parallelToolCalls = request.parallelToolCalls,
            thinkingEnabled = thinkingCfg.enabled,
            thinkingEffort = thinkingCfg.effort,
            thinkingBudget = thinkingCfg.budgetTokens,
            responseFormat = request.responseFormat,
            enableContextCompression = cfg.enableContextCompression,
            maxInputTokens = softInputCap,
        )
        val payload = buildCleanPayload(request, convertedMsgs, thinkingCfg.enabled, thinkingCfg.effort)
        val requestedMax = request.maxTokens ?: request.maxCompletionTokens
        val respModel = request.model?.takeIf { it.isNotBlank() } ?: cfg.defaultModel

        val eventsFlow = AgentLoop.iterAgentEvents(
            upstreamUrl = primaryUrl,
            fallbackUrl = fallbackUrl,
            payload = payload,
            headers = headers,
            extractChunkFn = ::extractChunkFields,
            computeMaxTokensFn = ::computeEffectiveMaxTokens,
            hasClientTools = hasClientTools,
            tools = request.tools,
            toolChoice = request.toolChoice,
            requestedMaxTokens = requestedMax,
            builtinWebsearchActive = builtinWebsearchActive,
        )

        return if (!request.stream) {
            ProxyHandlerOutput.JsonResult(assembleNonStream(eventsFlow, effectiveTools != null, respModel))
        } else {
            ProxyHandlerOutput.StreamResult(renderOpenAiStream(eventsFlow, respModel, request.includeUsage))
        }
    }

    private suspend fun assembleNonStream(eventsFlow: Flow<AgentEvent>, hasTools: Boolean, modelName: String): JSONObject {
        val contentParts = StringBuilder()
        val reasoningParts = StringBuilder()
        val parsedTcs = ArrayList<ToolCall>()
        var finishReason = "stop"
        var chunkId = "chatcmpl-${System.currentTimeMillis() / 1000}"
        var usageIn: JSONObject? = null

        eventsFlow.collect { evt ->
            when (evt) {
                is AgentEvent.Meta -> {
                    if (!evt.chunkId.isNullOrEmpty()) chunkId = evt.chunkId
                    if (evt.usage != null) usageIn = evt.usage
                }
                is AgentEvent.Ping -> Unit
                is AgentEvent.Reasoning -> reasoningParts.append(evt.text)
                is AgentEvent.Text -> contentParts.append(evt.text)
                is AgentEvent.ToolCalls -> parsedTcs.addAll(evt.calls)
                is AgentEvent.Finish -> finishReason = evt.reason
                is AgentEvent.Error -> throw evt.error
            }
        }

        var finalContent: String? = contentParts.toString()
        if (hasTools && !finalContent.isNullOrEmpty()) {
            finalContent = ToolParser.stripAllToolTags(finalContent)
        }
        val finalReasoning = reasoningParts.toString().trim().takeIf { it.isNotEmpty() }

        val toolCallsArr = JSONArray()
        if (parsedTcs.isNotEmpty()) {
            for (tc in parsedTcs) {
                toolCallsArr.put(
                    JSONObject()
                        .put("id", tc.id)
                        .put("type", "function")
                        .put(
                            "function",
                            JSONObject()
                                .put("name", tc.function.name)
                                .put("arguments", tc.function.arguments),
                        ),
                )
            }
            finishReason = "tool_calls"
            if (finalContent.isNullOrEmpty()) finalContent = null
        }

        val msgObj = JSONObject()
            .put("role", "assistant")
            .put("content", finalContent ?: JSONObject.NULL)
        if (finalReasoning != null) msgObj.put("reasoning_content", finalReasoning)
        if (toolCallsArr.length() > 0) msgObj.put("tool_calls", toolCallsArr)

        val promptTokens = usageIn?.optInt("prompt_tokens", 0)?.takeIf { it > 0 } ?: 20
        val compTokens = usageIn?.optInt("completion_tokens", 0)?.takeIf { it > 0 } ?: maxOf(
            1,
            ((finalContent?.length ?: 0) + (finalReasoning?.length ?: 0) + toolCallsArr.toString().length) / 4,
        )

        return JSONObject()
            .put("id", chunkId)
            .put("object", "chat.completion")
            .put("created", System.currentTimeMillis() / 1000)
            .put("model", modelName)
            .put(
                "choices",
                JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put("message", msgObj)
                        .put("finish_reason", finishReason),
                ),
            )
            .put(
                "usage",
                JSONObject()
                    .put("prompt_tokens", promptTokens)
                    .put("completion_tokens", compTokens)
                    .put("total_tokens", promptTokens + compTokens),
            )
    }

    private fun formatOpenAiChunk(chunkId: String, modelName: String, delta: JSONObject, finishReason: String? = null): String {
        val chunk = JSONObject()
            .put("id", chunkId)
            .put("object", "chat.completion.chunk")
            .put("created", System.currentTimeMillis() / 1000)
            .put("model", modelName)
            .put(
                "choices",
                JSONArray().put(
                    JSONObject()
                        .put("index", 0)
                        .put("delta", delta)
                        .put("finish_reason", finishReason ?: JSONObject.NULL),
                ),
            )
        return "data: $chunk\n\n"
    }

    private fun renderOpenAiStream(
        eventsFlow: Flow<AgentEvent>,
        modelName: String,
        includeUsage: Boolean,
    ): Flow<String> = flow {
        var chunkId = "chatcmpl-${System.currentTimeMillis() / 1000}"
        emit(formatOpenAiChunk(chunkId, modelName, JSONObject().put("role", "assistant").put("content", "")))

        var totalEmittedChars = 0
        var finalFinishReason = "stop"
        var hadToolCalls = false
        var usageData: JSONObject? = null

        eventsFlow.collect { evt ->
            when (evt) {
                is AgentEvent.Meta -> {
                    if (!evt.chunkId.isNullOrEmpty()) chunkId = evt.chunkId
                    if (evt.usage != null) usageData = evt.usage
                }
                is AgentEvent.Ping -> emit(": keep-alive\n\n")
                is AgentEvent.Reasoning -> {
                    totalEmittedChars += evt.text.length
                    emit(formatOpenAiChunk(chunkId, modelName, JSONObject().put("reasoning_content", evt.text)))
                }
                is AgentEvent.Text -> {
                    totalEmittedChars += evt.text.length
                    emit(formatOpenAiChunk(chunkId, modelName, JSONObject().put("content", evt.text)))
                }
                is AgentEvent.ToolCalls -> {
                    hadToolCalls = true
                    LogBus.log("[Proxy] Parsed ${evt.calls.size} tool call(s) from stream.")
                    val tcArr = JSONArray()
                    evt.calls.forEachIndexed { idx, tc ->
                        tcArr.put(
                            JSONObject()
                                .put("index", idx)
                                .put("id", tc.id)
                                .put("type", "function")
                                .put(
                                    "function",
                                    JSONObject()
                                        .put("name", tc.function.name)
                                        .put("arguments", tc.function.arguments),
                                ),
                        )
                    }
                    totalEmittedChars += tcArr.toString().length
                    emit(formatOpenAiChunk(chunkId, modelName, JSONObject().put("tool_calls", tcArr)))
                }
                is AgentEvent.Finish -> finalFinishReason = evt.reason
                is AgentEvent.Error -> {
                    if (totalEmittedChars == 0 && !hadToolCalls) {
                        emit(formatOpenAiChunk(chunkId, modelName, JSONObject().put("content", "\n\n[代理服务提示: 上游处理异常: ${evt.error.message}]")))
                    }
                }
            }
        }

        emit(formatOpenAiChunk(chunkId, modelName, JSONObject(), finishReason = finalFinishReason))

        if (includeUsage || usageData != null) {
            val u = usageData ?: JSONObject()
            val pTok = u.optInt("prompt_tokens", 0).takeIf { it > 0 } ?: 20
            val cTok = u.optInt("completion_tokens", 0).takeIf { it > 0 } ?: maxOf(1, totalEmittedChars / 4)
            val usageChunk = JSONObject()
                .put("id", chunkId)
                .put("object", "chat.completion.chunk")
                .put("created", System.currentTimeMillis() / 1000)
                .put("model", modelName)
                .put("choices", JSONArray())
                .put(
                    "usage",
                    JSONObject()
                        .put("prompt_tokens", pTok)
                        .put("completion_tokens", cTok)
                        .put("total_tokens", pTok + cTok),
                )
            emit("data: $usageChunk\n\n")
        }

        emit("data: [DONE]\n\n")
    }
}
