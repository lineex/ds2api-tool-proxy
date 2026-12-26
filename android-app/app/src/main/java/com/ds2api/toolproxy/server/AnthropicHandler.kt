package com.ds2api.toolproxy.server

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.core.AgentLoop
import com.ds2api.toolproxy.core.ContextManager
import com.ds2api.toolproxy.core.MessageConverter
import com.ds2api.toolproxy.core.PromptInjector
import com.ds2api.toolproxy.core.ToolParser
import com.ds2api.toolproxy.core.ToolValidator
import com.ds2api.toolproxy.core.UpstreamHttpClient
import com.ds2api.toolproxy.core.WebSearchExecutor
import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.ChatMessage
import com.ds2api.toolproxy.model.DEEPSEEK_V4_FLASH_CONTEXT_LENGTH
import com.ds2api.toolproxy.model.DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.ToolFunction
import com.ds2api.toolproxy.model.optBoolOrNull
import com.ds2api.toolproxy.model.optDoubleOrNull
import com.ds2api.toolproxy.model.optIntOrNull
import com.ds2api.toolproxy.model.optStringOrNull
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

object AnthropicHandler {

    fun generateId(prefix: String = "msg"): String =
        "${prefix}_${UUID.randomUUID().toString().replace("-", "").take(20)}"

    fun convertAnthropicToolsToOpenAi(anthropicTools: JSONArray): List<Tool> {
        val out = ArrayList<Tool>()
        for (i in 0 until anthropicTools.length()) {
            val at = anthropicTools.optJSONObject(i) ?: continue
            val tType = (at.optStringOrNull("type") ?: "").lowercase()
            val name = at.optStringOrNull("name") ?: at.optStringOrNull("type") ?: "unknown_tool"
            var desc = at.optStringOrNull("description") ?: ""
            var schema = at.optJSONObject("input_schema") ?: at.optJSONObject("parameters")
            if (schema == null) {
                schema = when {
                    "web_search" in tType || name == "web_search" -> {
                        desc = desc.ifEmpty { "Search the web for information." }
                        JSONObject()
                            .put("type", "object")
                            .put("properties", JSONObject().put("query", JSONObject().put("type", "string")))
                            .put("required", JSONArray().put("query"))
                    }
                    "web_fetch" in tType || name == "web_fetch" -> {
                        desc = desc.ifEmpty { "Fetch webpage content by URL." }
                        JSONObject()
                            .put("type", "object")
                            .put("properties", JSONObject().put("url", JSONObject().put("type", "string")))
                            .put("required", JSONArray().put("url"))
                    }
                    "bash" in tType -> {
                        desc = desc.ifEmpty { "Execute a bash command." }
                        JSONObject()
                            .put("type", "object")
                            .put("properties", JSONObject().put("command", JSONObject().put("type", "string")))
                            .put("required", JSONArray().put("command"))
                    }
                    "text_editor" in tType || "str_replace" in name -> {
                        desc = desc.ifEmpty { "View, create, or edit files." }
                        JSONObject()
                            .put("type", "object")
                            .put(
                                "properties",
                                JSONObject()
                                    .put("command", JSONObject().put("type", "string"))
                                    .put("path", JSONObject().put("type", "string"))
                                    .put("file_text", JSONObject().put("type", "string"))
                                    .put("old_str", JSONObject().put("type", "string"))
                                    .put("new_str", JSONObject().put("type", "string")),
                            )
                            .put("required", JSONArray().put("command").put("path"))
                    }
                    else -> JSONObject().put("type", "object").put("properties", JSONObject())
                }
            }
            out.add(
                Tool(
                    type = "function",
                    function = ToolFunction(name = name, description = desc, parameters = schema),
                ),
            )
        }
        return out
    }

    fun convertAnthropicMessages(rawMessages: JSONArray, system: Any? = null): List<ChatMessage> {
        val converted = ArrayList<ChatMessage>()
        val toolIdToName = HashMap<String, String>()

        val systemText = when (system) {
            is String -> system
            is JSONArray -> {
                val parts = ArrayList<String>()
                for (i in 0 until system.length()) {
                    when (val item = system.get(i)) {
                        is String -> parts.add(item)
                        is JSONObject -> if (item.optStringOrNull("type") == "text") {
                            parts.add(item.optStringOrNull("text") ?: "")
                        }
                    }
                }
                parts.joinToString("\n")
            }
            else -> ""
        }
        if (systemText.isNotEmpty()) {
            converted.add(ChatMessage(role = "system", content = systemText))
        }

        for (i in 0 until rawMessages.length()) {
            val msg = rawMessages.optJSONObject(i) ?: continue
            val role = msg.optStringOrNull("role") ?: "user"
            val content = if (msg.has("content") && !msg.isNull("content")) msg.get("content") else ""

            when (content) {
                is String -> converted.add(ChatMessage(role = role, content = content))
                is JSONArray -> {
                    val textBlocks = ArrayList<String>()
                    val toolUseInvokes = ArrayList<String>()
                    for (j in 0 until content.length()) {
                        val block = content.get(j)
                        if (block is String) {
                            textBlocks.add(block)
                            continue
                        }
                        if (block !is JSONObject) continue
                        when (block.optStringOrNull("type")) {
                            "text" -> textBlocks.add(block.optStringOrNull("text") ?: "")
                            "thinking", "redacted_thinking" -> {}
                            "tool_use", "server_tool_use", "mcp_tool_use" -> {
                                val tId = block.optStringOrNull("id") ?: ""
                                val tName = block.optStringOrNull("name") ?: ""
                                if (tId.isNotEmpty() && tName.isNotEmpty()) toolIdToName[tId] = tName
                                val tInput = if (block.has("input") && !block.isNull("input")) block.get("input") else JSONObject()
                                val paramStrs = ArrayList<String>()
                                if (tInput is JSONObject) {
                                    val ks = tInput.keys()
                                    while (ks.hasNext()) {
                                        val k = ks.next()
                                        paramStrs.add("<parameter name=\"$k\">${PromptInjector.serializeParamValue(tInput.get(k))}</parameter>")
                                    }
                                } else {
                                    paramStrs.add("<parameter name=\"_input\">${PromptInjector.serializeParamValue(tInput)}</parameter>")
                                }
                                val body = paramStrs.joinToString("\n")
                                if (body.isNotEmpty()) {
                                    toolUseInvokes.add("<invoke name=\"$tName\">\n$body\n</invoke>")
                                } else {
                                    toolUseInvokes.add("<invoke name=\"$tName\"></invoke>")
                                }
                            }
                            "tool_result", "web_search_tool_result", "web_fetch_tool_result", "mcp_tool_result" -> {
                                val tId = block.optStringOrNull("tool_use_id") ?: ""
                                val tName = toolIdToName[tId] ?: "unknown_tool"
                                val rawRes = if (block.has("content") && !block.isNull("content")) block.get("content") else ""
                                val resContent = MessageConverter.escapeNestedToolResponseTags(MessageConverter.extractTextFromContent(rawRes))
                                val errAttr = if (block.optBoolOrNull("is_error") == true) " status=\"error\"" else ""
                                textBlocks.add("<tool_response name=\"$tName\" id=\"$tId\"$errAttr>\n$resContent\n</tool_response>")
                            }
                            "image", "document" -> {
                                val bType = block.optStringOrNull("type") ?: "media"
                                textBlocks.add("[${bType.replaceFirstChar { it.uppercase() }}]")
                            }
                        }
                    }
                    if (toolUseInvokes.isNotEmpty()) {
                        textBlocks.add("<tool_calls>\n${toolUseInvokes.joinToString("\n")}\n</tool_calls>")
                    }
                    converted.add(ChatMessage(role = role, content = textBlocks.joinToString("\n")))
                }
            }
        }
        return converted
    }

    fun handleCountTokens(body: JSONObject): JSONObject {
        val total = ContextManager.estimateTokens(body.opt("system")) +
            ContextManager.estimateTokens(body.opt("messages")) +
            ContextManager.estimateTokens(body.opt("tools"))
        return JSONObject().put("input_tokens", maxOf(1, total))
    }

    fun buildModelEntry(mid: String, displayName: String? = null, createdAt: String = "2026-01-01T00:00:00Z"): JSONObject {
        val cfg = ConfigManager.config
        val ctxLen = cfg.contextLength.takeIf { it > 0 } ?: DEEPSEEK_V4_FLASH_CONTEXT_LENGTH
        val maxOut = cfg.maxOutputTokens.takeIf { it > 0 } ?: DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS
        return JSONObject()
            .put("id", mid)
            .put("type", "model")
            .put("created_at", createdAt)
            .put("display_name", displayName ?: mid)
            .put("max_input_tokens", ctxLen)
            .put("context_length", ctxLen)
            .put("context_window", ctxLen)
            .put("max_tokens", maxOut)
            .put("max_output_tokens", maxOut)
    }

    fun listModelsPayload(): JSONObject {
        val arr = JSONArray()
            .put(buildModelEntry("claude-sonnet-4-6", "Claude Sonnet 4.6 (DeepSeek V4 Flash)"))
            .put(buildModelEntry("claude-sonnet-4-5", "Claude Sonnet 4.5 (DeepSeek V4 Flash)"))
            .put(buildModelEntry("claude-haiku-4-5", "Claude Haiku 4.5 (DeepSeek V4 Flash)"))
            .put(buildModelEntry("claude-3-5-sonnet-latest", "Claude 3.5 Sonnet", "2024-10-22T00:00:00Z"))
            .put(buildModelEntry("claude-opus-4-6", "Claude Opus 4.6"))
        return JSONObject().put("data", arr)
    }

    suspend fun handleMessages(body: JSONObject, authHeader: String? = null): ProxyHandlerOutput {
        val cfg = ConfigManager.config
        val model = body.optStringOrNull("model") ?: cfg.defaultModel
        val targetModel = OpenAiHandler.mapModelName(model)
        val rawMessages = body.optJSONArray("messages") ?: JSONArray()
        val rawSystem = if (body.has("system") && !body.isNull("system")) body.get("system") else null
        val rawTools = body.optJSONArray("tools")
        val rawToolChoice = if (body.has("tool_choice") && !body.isNull("tool_choice")) body.get("tool_choice") else null
        val stream = body.optBoolOrNull("stream") ?: false

        var parallelToolCalls: Boolean? = null
        if (rawToolChoice is JSONObject && rawToolChoice.optBoolOrNull("disable_parallel_tool_use") == true) {
            parallelToolCalls = false
        }

        val openaiTools = if (rawTools != null && rawTools.length() > 0) convertAnthropicToolsToOpenAi(rawTools) else emptyList()
        val hasClientTools = openaiTools.isNotEmpty()
        val builtinWebsearchActive = !hasClientTools && cfg.enableBuiltinWebsearch && !ToolValidator.isToolChoiceNone(rawToolChoice)
        val effectiveTools = if (hasClientTools) openaiTools else if (builtinWebsearchActive) WebSearchExecutor.BUILTIN_WEBSEARCH_TOOLS else emptyList()
        val thinkingCfg = PromptInjector.resolveThinkingConfig(
            model = model,
            thinking = body.optJSONObject("thinking"),
            outputConfig = body.optJSONObject("output_config"),
            configThinkingMode = cfg.thinkingMode,
            configDefaultEffort = cfg.defaultReasoningEffort,
        )

        val (upstreamUrl, fallbackUrl) = OpenAiHandler.buildUpstreamUrls(cfg.upstreamBaseUrl)
        val (softInputCap, _) = UpstreamHttpClient.getEffectiveInputCap(
            upstreamUrl,
            targetModel,
            maxOf(4096, cfg.contextLength.coerceAtLeast(8192) - 8192),
        )
        val chatMsgs = convertAnthropicMessages(rawMessages, rawSystem)
        val finalMsgs = MessageConverter.convertMessages(
            messages = chatMsgs,
            tools = effectiveTools.takeIf { it.isNotEmpty() },
            toolChoice = rawToolChoice,
            parallelToolCalls = parallelToolCalls,
            thinkingEnabled = thinkingCfg.enabled,
            thinkingEffort = thinkingCfg.effort,
            thinkingBudget = thinkingCfg.budgetTokens,
            enableContextCompression = cfg.enableContextCompression,
            maxInputTokens = softInputCap,
        )
        val headers = HashMap<String, String>()
        headers["Content-Type"] = "application/json"
        if (cfg.upstreamApiKey.isNotEmpty()) {
            headers["Authorization"] = "Bearer ${cfg.upstreamApiKey}"
        } else if (!authHeader.isNullOrEmpty()) {
            headers["Authorization"] = authHeader
        }

        val requestedMax = body.optIntOrNull("max_tokens")
        val msgArr = JSONArray().apply { finalMsgs.forEach { put(it) } }
        val payload = JSONObject()
            .put("model", targetModel)
            .put("messages", msgArr)
            .put("max_tokens", OpenAiHandler.computeEffectiveMaxTokens(finalMsgs, requestedMax))
            .put("stream", true)
        body.optDoubleOrNull("temperature")?.let { payload.put("temperature", it) }
        body.optDoubleOrNull("top_p")?.let { payload.put("top_p", it) }
        body.optJSONArray("stop_sequences")?.let { payload.put("stop", it) }

        val eventsFlow = AgentLoop.iterAgentEvents(
            upstreamUrl = upstreamUrl,
            fallbackUrl = fallbackUrl,
            payload = payload,
            headers = headers,
            extractChunkFn = OpenAiHandler::extractChunkFields,
            computeMaxTokensFn = OpenAiHandler::computeEffectiveMaxTokens,
            hasClientTools = hasClientTools,
            tools = openaiTools,
            toolChoice = rawToolChoice,
            requestedMaxTokens = requestedMax,
            builtinWebsearchActive = builtinWebsearchActive,
        )

        return if (!stream) {
            ProxyHandlerOutput.JsonResult(assembleNonStream(eventsFlow, model, effectiveTools.isNotEmpty()))
        } else {
            ProxyHandlerOutput.StreamResult(renderAnthropicStream(eventsFlow, model))
        }
    }

    private suspend fun assembleNonStream(eventsFlow: Flow<AgentEvent>, model: String, hasTools: Boolean): JSONObject {
        val contentParts = StringBuilder()
        val reasoningParts = StringBuilder()
        val parsedTcs = ArrayList<ToolCall>()
        var finalFinish = "stop"
        var usageData = JSONObject()

        eventsFlow.collect { evt ->
            when (evt) {
                is AgentEvent.Meta -> if (evt.usage != null) usageData = evt.usage
                is AgentEvent.Ping -> Unit
                is AgentEvent.Reasoning -> reasoningParts.append(evt.text)
                is AgentEvent.Text -> contentParts.append(evt.text)
                is AgentEvent.ToolCalls -> parsedTcs.addAll(evt.calls)
                is AgentEvent.Finish -> finalFinish = evt.reason
                is AgentEvent.Error -> throw evt.error
            }
        }

        val finalReasoning = reasoningParts.toString().trim()
        var cleanText = contentParts.toString()
        if (hasTools && cleanText.isNotEmpty()) {
            cleanText = ToolParser.stripAllToolTags(cleanText)
        }

        val contentArr = JSONArray()
        if (finalReasoning.isNotEmpty()) {
            contentArr.put(
                JSONObject()
                    .put("type", "thinking")
                    .put("thinking", finalReasoning)
                    .put("signature", "proxy_verified"),
            )
        }
        if (cleanText.isNotEmpty()) {
            contentArr.put(JSONObject().put("type", "text").put("text", cleanText))
        }

        var stopReason = "end_turn"
        if (parsedTcs.isNotEmpty()) {
            stopReason = "tool_use"
            for (tc in parsedTcs) {
                val inputObj = try {
                    val raw = tc.function.arguments.trim()
                    if (raw.isEmpty()) JSONObject() else JSONObject(raw)
                } catch (_: Exception) {
                    JSONObject()
                }
                contentArr.put(
                    JSONObject()
                        .put("type", "tool_use")
                        .put("id", tc.id)
                        .put("name", tc.function.name)
                        .put("input", inputObj),
                )
            }
        } else if (finalFinish == "length") {
            stopReason = "max_tokens"
        }

        if (contentArr.length() == 0) {
            contentArr.put(JSONObject().put("type", "text").put("text", ""))
        }

        val pTokens = usageData.optInt("prompt_tokens", 0).takeIf { it > 0 } ?: 20
        val cTokens = usageData.optInt("completion_tokens", 0).takeIf { it > 0 } ?: maxOf(
            1,
            (cleanText.length + finalReasoning.length + contentArr.toString().length) / 4,
        )

        return JSONObject()
            .put("id", generateId("msg"))
            .put("type", "message")
            .put("role", "assistant")
            .put("model", model)
            .put("content", contentArr)
            .put("stop_reason", stopReason)
            .put("stop_sequence", JSONObject.NULL)
            .put("usage", JSONObject().put("input_tokens", pTokens).put("output_tokens", cTokens))
    }

    private fun renderAnthropicStream(eventsFlow: Flow<AgentEvent>, model: String): Flow<String> = flow {
        val msgId = generateId("msg")
        val startEvt = JSONObject()
            .put("type", "message_start")
            .put(
                "message",
                JSONObject()
                    .put("id", msgId)
                    .put("type", "message")
                    .put("role", "assistant")
                    .put("model", model)
                    .put("content", JSONArray())
                    .put("stop_reason", JSONObject.NULL)
                    .put("stop_sequence", JSONObject.NULL)
                    .put("usage", JSONObject().put("input_tokens", 10).put("output_tokens", 0)),
            )
        emit("event: message_start\ndata: $startEvt\n\n")

        var blockIndex = 0
        var activeBlock: String? = null
        var totalChars = 0
        var finalFinish = "stop"
        var hasToolUse = false
        var usageData = JSONObject()

        suspend fun closeActiveBlock() {
            val active = activeBlock ?: return
            if (active == "thinking") {
                val sigEvt = JSONObject()
                    .put("type", "content_block_delta")
                    .put("index", blockIndex)
                    .put("delta", JSONObject().put("type", "signature_delta").put("signature", "proxy_verified"))
                emit("event: content_block_delta\ndata: $sigEvt\n\n")
            }
            val stopEvt = JSONObject().put("type", "content_block_stop").put("index", blockIndex)
            emit("event: content_block_stop\ndata: $stopEvt\n\n")
            blockIndex++
            activeBlock = null
        }

        eventsFlow.collect { evt ->
            when (evt) {
                is AgentEvent.Meta -> if (evt.usage != null) usageData = evt.usage
                is AgentEvent.Ping -> emit("event: ping\ndata: ${JSONObject().put("type", "ping")}\n\n")
                is AgentEvent.Reasoning -> {
                    totalChars += evt.text.length
                    if (activeBlock != "thinking") {
                        closeActiveBlock()
                        val bStart = JSONObject()
                            .put("type", "content_block_start")
                            .put("index", blockIndex)
                            .put("content_block", JSONObject().put("type", "thinking").put("thinking", ""))
                        emit("event: content_block_start\ndata: $bStart\n\n")
                        activeBlock = "thinking"
                    }
                    val delta = JSONObject()
                        .put("type", "content_block_delta")
                        .put("index", blockIndex)
                        .put("delta", JSONObject().put("type", "thinking_delta").put("thinking", evt.text))
                    emit("event: content_block_delta\ndata: $delta\n\n")
                }
                is AgentEvent.Text -> {
                    totalChars += evt.text.length
                    if (activeBlock != "text") {
                        closeActiveBlock()
                        val bStart = JSONObject()
                            .put("type", "content_block_start")
                            .put("index", blockIndex)
                            .put("content_block", JSONObject().put("type", "text").put("text", ""))
                        emit("event: content_block_start\ndata: $bStart\n\n")
                        activeBlock = "text"
                    }
                    val delta = JSONObject()
                        .put("type", "content_block_delta")
                        .put("index", blockIndex)
                        .put("delta", JSONObject().put("type", "text_delta").put("text", evt.text))
                    emit("event: content_block_delta\ndata: $delta\n\n")
                }
                is AgentEvent.ToolCalls -> {
                    hasToolUse = true
                    closeActiveBlock()
                    for (tc in evt.calls) {
                        val argsJson = try {
                            val raw = tc.function.arguments.trim()
                            if (raw.isEmpty()) "{}" else JSONObject(raw).toString()
                        } catch (_: Exception) {
                            "{}"
                        }
                        totalChars += argsJson.length
                        val bStart = JSONObject()
                            .put("type", "content_block_start")
                            .put("index", blockIndex)
                            .put(
                                "content_block",
                                JSONObject()
                                    .put("type", "tool_use")
                                    .put("id", tc.id)
                                    .put("name", tc.function.name)
                                    .put("input", JSONObject()),
                            )
                        val bDelta = JSONObject()
                            .put("type", "content_block_delta")
                            .put("index", blockIndex)
                            .put("delta", JSONObject().put("type", "input_json_delta").put("partial_json", argsJson))
                        val bStop = JSONObject().put("type", "content_block_stop").put("index", blockIndex)
                        emit("event: content_block_start\ndata: $bStart\n\n")
                        emit("event: content_block_delta\ndata: $bDelta\n\n")
                        emit("event: content_block_stop\ndata: $bStop\n\n")
                        blockIndex++
                    }
                }
                is AgentEvent.Finish -> finalFinish = evt.reason
                is AgentEvent.Error -> {
                    if (totalChars == 0 && !hasToolUse) {
                        val errTxt = "[代理服务提示: 上游处理异常: ${evt.error.message}]"
                        if (activeBlock != "text") {
                            closeActiveBlock()
                            val bStart = JSONObject()
                                .put("type", "content_block_start")
                                .put("index", blockIndex)
                                .put("content_block", JSONObject().put("type", "text").put("text", ""))
                            emit("event: content_block_start\ndata: $bStart\n\n")
                            activeBlock = "text"
                        }
                        val delta = JSONObject()
                            .put("type", "content_block_delta")
                            .put("index", blockIndex)
                            .put("delta", JSONObject().put("type", "text_delta").put("text", errTxt))
                        emit("event: content_block_delta\ndata: $delta\n\n")
                    }
                }
            }
        }

        closeActiveBlock()

        val stopReason = when {
            hasToolUse -> "tool_use"
            finalFinish == "length" -> "max_tokens"
            else -> "end_turn"
        }
        val outTok = usageData.optInt("completion_tokens", 0).takeIf { it > 0 } ?: maxOf(1, totalChars / 4)
        val msgDelta = JSONObject()
            .put("type", "message_delta")
            .put("delta", JSONObject().put("stop_reason", stopReason).put("stop_sequence", JSONObject.NULL))
            .put("usage", JSONObject().put("output_tokens", outTok))
        emit("event: message_delta\ndata: $msgDelta\n\n")
        emit("event: message_stop\ndata: ${JSONObject().put("type", "message_stop")}\n\n")
    }
}
