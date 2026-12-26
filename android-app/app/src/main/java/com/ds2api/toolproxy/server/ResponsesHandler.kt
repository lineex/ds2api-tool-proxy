package com.ds2api.toolproxy.server

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.core.AgentLoop
import com.ds2api.toolproxy.core.ContextManager
import com.ds2api.toolproxy.core.MessageConverter
import com.ds2api.toolproxy.core.PromptInjector
import com.ds2api.toolproxy.core.ToolValidator
import com.ds2api.toolproxy.core.UpstreamHttpClient
import com.ds2api.toolproxy.core.WebSearchExecutor
import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.ChatCompletionRequest
import com.ds2api.toolproxy.model.ChatMessage
import com.ds2api.toolproxy.model.FunctionCall
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.optBoolOrNull
import com.ds2api.toolproxy.model.optDoubleOrNull
import com.ds2api.toolproxy.model.optIntOrNull
import com.ds2api.toolproxy.model.optStringOrNull
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID

object ResponsesHandler {

    private const val MAX_STORE_SIZE = 500
    private val storeLock = Any()
    private val responseStore = LinkedHashMap<String, JSONObject>()
    private val responseHistory = LinkedHashMap<String, List<ChatMessage>>()

    fun generateResponseId(): String =
        "resp_${UUID.randomUUID().toString().replace("-", "").take(20)}"

    private fun saveStoredResponse(respId: String, respObj: JSONObject, messages: List<ChatMessage>) {
        synchronized(storeLock) {
            if (responseStore.size > MAX_STORE_SIZE) {
                val keysToDrop = responseStore.keys.take(100)
                for (k in keysToDrop) {
                    responseStore.remove(k)
                    responseHistory.remove(k)
                }
            }
            responseStore[respId] = respObj
            responseHistory[respId] = messages.toList()
        }
    }

    fun getStoredResponse(responseId: String): JSONObject? =
        synchronized(storeLock) { responseStore[responseId] }

    fun deleteStoredResponse(responseId: String): Boolean = synchronized(storeLock) {
        val existed = responseStore.containsKey(responseId)
        responseStore.remove(responseId)
        responseHistory.remove(responseId)
        existed
    }

    fun handleInputTokens(body: JSONObject): JSONObject {
        val total = ContextManager.estimateTokens(body.opt("instructions")) +
            ContextManager.estimateTokens(body.opt("input")) +
            ContextManager.estimateTokens(body.opt("tools"))
        return JSONObject()
            .put("object", "response.input_tokens")
            .put("input_tokens", maxOf(1, total))
    }

    fun parseResponsesInput(inputData: Any?, instructions: String = ""): List<ChatMessage> {
        val messages = ArrayList<ChatMessage>()
        if (instructions.isNotEmpty()) {
            messages.add(ChatMessage(role = "system", content = instructions))
        }

        if (inputData is String) {
            messages.add(ChatMessage(role = "user", content = inputData))
            return messages
        }
        if (inputData !is JSONArray) return messages

        val pendingToolCalls = ArrayList<ToolCall>()
        fun flushPendingCalls() {
            if (pendingToolCalls.isNotEmpty()) {
                messages.add(ChatMessage(role = "assistant", content = null, toolCalls = pendingToolCalls.toList()))
                pendingToolCalls.clear()
            }
        }

        for (i in 0 until inputData.length()) {
            val item = inputData.get(i)
            if (item is String) {
                flushPendingCalls()
                messages.add(ChatMessage(role = "user", content = item))
                continue
            }
            if (item !is JSONObject) continue

            val itemType = item.optStringOrNull("type")
            when {
                itemType == "function_call" -> {
                    val callId = item.optStringOrNull("call_id")
                        ?: item.optStringOrNull("id")
                        ?: "call_${UUID.randomUUID().toString().replace("-", "").take(12)}"
                    val fnName = item.optStringOrNull("name") ?: ""
                    val rawArgs = if (item.has("arguments") && !item.isNull("arguments")) item.get("arguments") else "{}"
                    val fnArgs = if (rawArgs is JSONObject || rawArgs is JSONArray) rawArgs.toString() else rawArgs.toString()
                    pendingToolCalls.add(ToolCall(id = callId, function = FunctionCall(fnName, fnArgs)))
                }
                itemType == "custom_tool_call" -> {
                    val callId = item.optStringOrNull("call_id")
                        ?: item.optStringOrNull("id")
                        ?: "call_${UUID.randomUUID().toString().replace("-", "").take(12)}"
                    val fnName = item.optStringOrNull("name") ?: "custom"
                    val rawIn = item.optStringOrNull("input") ?: ""
                    pendingToolCalls.add(ToolCall(id = callId, function = FunctionCall(fnName, JSONObject().put("input", rawIn).toString())))
                }
                itemType in setOf("function_call_output", "custom_tool_call_output", "local_shell_call_output") -> {
                    flushPendingCalls()
                    val callId = item.optStringOrNull("call_id") ?: ""
                    val rawOut = if (item.has("output") && !item.isNull("output")) item.get("output") else ""
                    val outStr = if (rawOut is JSONObject || rawOut is JSONArray) rawOut.toString() else rawOut.toString()
                    messages.add(ChatMessage(role = "tool", toolCallId = callId, content = outStr))
                }
                itemType == "reasoning" -> Unit
                itemType == "message" || item.has("role") -> {
                    flushPendingCalls()
                    var role = item.optStringOrNull("role") ?: "user"
                    if (role == "system" || role == "developer") role = "system"
                    val rawContent = if (item.has("content") && !item.isNull("content")) item.get("content") else ""
                    val contentStr = when (rawContent) {
                        is String -> rawContent
                        is JSONArray -> {
                            val parts = ArrayList<String>()
                            for (j in 0 until rawContent.length()) {
                                when (val c = rawContent.get(j)) {
                                    is String -> parts.add(c)
                                    is JSONObject -> {
                                        val txt = c.optStringOrNull("text")
                                            ?: c.optStringOrNull("input_text")
                                            ?: c.optStringOrNull("output_text")
                                        when {
                                            txt != null -> parts.add(txt)
                                            c.optStringOrNull("type") in setOf("input_image", "image_url", "image") -> parts.add("[Image]")
                                        }
                                    }
                                }
                            }
                            parts.joinToString("\n")
                        }
                        else -> ""
                    }
                    messages.add(ChatMessage(role = role, content = contentStr))
                }
            }
        }
        flushPendingCalls()
        return messages
    }

    private fun appendOutputToHistory(baseMessages: List<ChatMessage>, outputItems: List<JSONObject>): List<ChatMessage> {
        val updated = baseMessages.toMutableList()
        val textParts = ArrayList<String>()
        val tcs = ArrayList<ToolCall>()
        for (item in outputItems) {
            when (item.optStringOrNull("type")) {
                "message" -> {
                    val contentArr = item.optJSONArray("content")
                    if (contentArr != null) {
                        for (j in 0 until contentArr.length()) {
                            contentArr.optJSONObject(j)?.optStringOrNull("text")?.let { textParts.add(it) }
                        }
                    }
                }
                "function_call" -> {
                    val cid = item.optStringOrNull("call_id")
                        ?: item.optStringOrNull("id")
                        ?: "call_${UUID.randomUUID().toString().replace("-", "").take(12)}"
                    tcs.add(
                        ToolCall(
                            id = cid,
                            function = FunctionCall(
                                name = item.optStringOrNull("name") ?: "",
                                arguments = item.optStringOrNull("arguments") ?: "{}",
                            ),
                        ),
                    )
                }
            }
        }
        if (textParts.isNotEmpty() || tcs.isNotEmpty()) {
            updated.add(
                ChatMessage(
                    role = "assistant",
                    content = if (textParts.isNotEmpty()) textParts.joinToString("\n") else null,
                    toolCalls = if (tcs.isNotEmpty()) tcs else null,
                ),
            )
        }
        return updated
    }

    suspend fun handleResponsesCreate(body: JSONObject, authHeader: String? = null): ProxyHandlerOutput {
        val cfg = ConfigManager.config
        val requestedModel = body.optStringOrNull("model") ?: cfg.defaultModel
        val targetModel = OpenAiHandler.mapModelName(requestedModel)
        val inputData = if (body.has("input") && !body.isNull("input")) body.get("input") else JSONArray()
        val instructions = body.optStringOrNull("instructions") ?: ""
        val toolsArr = body.optJSONArray("tools")
        val toolChoice = if (body.has("tool_choice") && !body.isNull("tool_choice")) body.get("tool_choice") else null
        val parallelToolCalls = body.optBoolOrNull("parallel_tool_calls")
        val maxTokens = body.optIntOrNull("max_output_tokens") ?: body.optIntOrNull("max_tokens")
        val previousResponseId = body.optStringOrNull("previous_response_id")
        val stream = body.optBoolOrNull("stream") ?: false

        val prior = if (!previousResponseId.isNullOrEmpty()) synchronized(storeLock) { responseHistory[previousResponseId] } else null
        val messages = ArrayList<ChatMessage>()
        if (prior != null) {
            if (instructions.isNotEmpty()) {
                messages.add(ChatMessage(role = "system", content = instructions))
                messages.addAll(prior.filter { it.role != "system" })
            } else {
                messages.addAll(prior)
            }
            messages.addAll(parseResponsesInput(inputData, instructions = ""))
        } else {
            messages.addAll(parseResponsesInput(inputData, instructions = instructions))
        }

        val parsedTools: List<Tool>? = if (toolsArr != null && toolsArr.length() > 0) {
            (0 until toolsArr.length()).mapNotNull { i -> toolsArr.optJSONObject(i)?.let { Tool.fromJson(it) } }
                .takeIf { it.isNotEmpty() }
        } else null

        val chatReq = ChatCompletionRequest(
            model = requestedModel,
            messages = messages,
            tools = parsedTools,
            toolChoice = toolChoice,
            parallelToolCalls = parallelToolCalls,
            stream = stream,
            temperature = body.optDoubleOrNull("temperature"),
            topP = body.optDoubleOrNull("top_p"),
            maxTokens = maxTokens,
        )

        if (!stream) {
            val out = OpenAiHandler.handleChatCompletion(chatReq, authHeader = authHeader) as ProxyHandlerOutput.JsonResult
            val result = out.body
            val respId = generateResponseId()

            val outputItems = ArrayList<JSONObject>()
            var finishReason = "stop"
            val choices = result.optJSONArray("choices")
            if (choices != null && choices.length() > 0) {
                val c0 = choices.optJSONObject(0)
                if (c0 != null) {
                    finishReason = c0.optStringOrNull("finish_reason") ?: "stop"
                    val msg = c0.optJSONObject("message")
                    if (msg != null) {
                        val content = msg.optStringOrNull("content")
                        val reasoning = msg.optStringOrNull("reasoning_content")
                        val toolCalls = msg.optJSONArray("tool_calls")

                        if (!reasoning.isNullOrEmpty()) {
                            outputItems.add(
                                JSONObject()
                                    .put("id", "rs_${UUID.randomUUID().toString().replace("-", "").take(18)}")
                                    .put("type", "reasoning")
                                    .put("status", "completed")
                                    .put("content", JSONArray().put(JSONObject().put("type", "text").put("text", reasoning)))
                                    .put("summary", JSONArray()),
                            )
                        }
                        if (!content.isNullOrEmpty()) {
                            outputItems.add(
                                JSONObject()
                                    .put("id", "msg_${UUID.randomUUID().toString().replace("-", "").take(18)}")
                                    .put("type", "message")
                                    .put("status", "completed")
                                    .put("role", "assistant")
                                    .put(
                                        "content",
                                        JSONArray().put(
                                            JSONObject()
                                                .put("type", "output_text")
                                                .put("text", content)
                                                .put("annotations", JSONArray()),
                                        ),
                                    ),
                            )
                        }
                        if (toolCalls != null) {
                            for (k in 0 until toolCalls.length()) {
                                val tc = toolCalls.optJSONObject(k) ?: continue
                                val fn = tc.optJSONObject("function") ?: JSONObject()
                                val cid = tc.optStringOrNull("id") ?: "call_${UUID.randomUUID().toString().replace("-", "").take(12)}"
                                val itemId = if (cid.startsWith("fc_")) cid else "fc_$cid"
                                outputItems.add(
                                    JSONObject()
                                        .put("id", itemId)
                                        .put("type", "function_call")
                                        .put("status", "completed")
                                        .put("name", fn.optStringOrNull("name") ?: "")
                                        .put("call_id", cid)
                                        .put("arguments", fn.optStringOrNull("arguments") ?: "{}"),
                                )
                            }
                        }
                    }
                }
            }

            val hasFc = outputItems.any { it.optStringOrNull("type") == "function_call" }
            val statusVal = if (finishReason == "length" && !hasFc) "incomplete" else "completed"
            val usageObj = result.optJSONObject("usage") ?: JSONObject()
            val pTok = usageObj.optInt("prompt_tokens", 10)
            val oTok = usageObj.optInt("completion_tokens", 20)
            val totTok = usageObj.optInt("total_tokens", pTok + oTok)

            val outputArr = JSONArray().apply { outputItems.forEach { put(it) } }
            val respObj = JSONObject()
                .put("id", respId)
                .put("object", "response")
                .put("created_at", System.currentTimeMillis() / 1000)
                .put("model", requestedModel)
                .put("status", statusVal)
                .put("output", outputArr)
                .put(
                    "usage",
                    JSONObject()
                        .put("input_tokens", pTok)
                        .put("output_tokens", oTok)
                        .put("total_tokens", totTok),
                )
            if (statusVal == "incomplete") {
                respObj.put("incomplete_details", JSONObject().put("reason", "max_output_tokens"))
            }

            saveStoredResponse(respId, respObj, appendOutputToHistory(messages, outputItems))
            return ProxyHandlerOutput.JsonResult(respObj)
        }

        val (upstreamUrl, fallbackUrl) = OpenAiHandler.buildUpstreamUrls(cfg.upstreamBaseUrl)
        val headers = HashMap<String, String>()
        headers["Content-Type"] = "application/json"
        if (cfg.upstreamApiKey.isNotEmpty()) {
            headers["Authorization"] = "Bearer ${cfg.upstreamApiKey}"
        } else if (!authHeader.isNullOrEmpty()) {
            headers["Authorization"] = authHeader
        }

        val hasClientTools = !parsedTools.isNullOrEmpty()
        val builtinWebsearchActive = !hasClientTools && cfg.enableBuiltinWebsearch && !ToolValidator.isToolChoiceNone(toolChoice)
        val effectiveTools = parsedTools ?: if (builtinWebsearchActive) WebSearchExecutor.BUILTIN_WEBSEARCH_TOOLS else null
        val thinkingCfg = PromptInjector.resolveThinkingConfig(
            model = requestedModel,
            reasoning = body.optJSONObject("reasoning"),
            configThinkingMode = cfg.thinkingMode,
            configDefaultEffort = cfg.defaultReasoningEffort,
        )
        val (softInputCap, _) = UpstreamHttpClient.getEffectiveInputCap(
            upstreamUrl,
            targetModel,
            maxOf(4096, cfg.contextLength.coerceAtLeast(8192) - 8192),
        )

        val convertedMsgs = MessageConverter.convertMessages(
            messages = chatReq.messages,
            tools = effectiveTools,
            toolChoice = chatReq.toolChoice,
            parallelToolCalls = chatReq.parallelToolCalls,
            thinkingEnabled = thinkingCfg.enabled,
            thinkingEffort = thinkingCfg.effort,
            thinkingBudget = thinkingCfg.budgetTokens,
            enableContextCompression = cfg.enableContextCompression,
            maxInputTokens = softInputCap,
        )
        val payload = OpenAiHandler.buildCleanPayload(chatReq, convertedMsgs, thinkingCfg.enabled, thinkingCfg.effort)
        payload.put("model", targetModel)

        val eventsFlow = AgentLoop.iterAgentEvents(
            upstreamUrl = upstreamUrl,
            fallbackUrl = fallbackUrl,
            payload = payload,
            headers = headers,
            extractChunkFn = OpenAiHandler::extractChunkFields,
            computeMaxTokensFn = OpenAiHandler::computeEffectiveMaxTokens,
            hasClientTools = hasClientTools,
            tools = parsedTools,
            toolChoice = toolChoice,
            requestedMaxTokens = maxTokens,
            builtinWebsearchActive = builtinWebsearchActive,
        )
        return ProxyHandlerOutput.StreamResult(renderResponsesStream(eventsFlow, requestedModel, messages))
    }

    private fun renderResponsesStream(
        eventsFlow: Flow<AgentEvent>,
        model: String,
        historyMessages: List<ChatMessage>,
    ): Flow<String> = flow {
        val respId = generateResponseId()
        val createdAt = System.currentTimeMillis() / 1000
        var seqNum = 0

        fun emitPayload(p: JSONObject): String {
            p.put("sequence_number", seqNum)
            seqNum++
            return "data: $p\n\n"
        }

        val baseResp = JSONObject()
            .put("id", respId)
            .put("object", "response")
            .put("created_at", createdAt)
            .put("model", model)
            .put("status", "in_progress")
            .put("output", JSONArray())

        emit(emitPayload(JSONObject().put("type", "response.created").put("response", baseResp)))
        emit(emitPayload(JSONObject().put("type", "response.in_progress").put("response", baseResp)))

        var outputIndex = 0
        var reasoningItemId = "rs_${UUID.randomUUID().toString().replace("-", "").take(18)}"
        var msgItemId = "msg_${UUID.randomUUID().toString().replace("-", "").take(18)}"
        var reasoningOpen = false
        var messageOpen = false
        val accReasoning = StringBuilder()
        val accContent = StringBuilder()
        val finalOutputItems = ArrayList<JSONObject>()
        var finalFinish = "stop"
        var usageData = JSONObject()

        suspend fun closeReasoning() {
            if (!reasoningOpen) return
            val text = accReasoning.toString()
            val item = JSONObject()
                .put("id", reasoningItemId)
                .put("type", "reasoning")
                .put("status", "completed")
                .put("content", JSONArray().put(JSONObject().put("type", "text").put("text", text)))
                .put("summary", JSONArray())
            emit(
                emitPayload(
                    JSONObject()
                        .put("type", "response.reasoning_text.done")
                        .put("response_id", respId)
                        .put("item_id", reasoningItemId)
                        .put("output_index", outputIndex)
                        .put("text", text),
                ),
            )
            emit(
                emitPayload(
                    JSONObject()
                        .put("type", "response.output_item.done")
                        .put("response_id", respId)
                        .put("output_index", outputIndex)
                        .put("item", item),
                ),
            )
            finalOutputItems.add(item)
            outputIndex++
            reasoningOpen = false
            accReasoning.clear()
            reasoningItemId = "rs_${UUID.randomUUID().toString().replace("-", "").take(18)}"
        }

        suspend fun closeMessage() {
            if (!messageOpen) return
            val text = accContent.toString()
            val part = JSONObject()
                .put("type", "output_text")
                .put("text", text)
                .put("annotations", JSONArray())
            val item = JSONObject()
                .put("id", msgItemId)
                .put("type", "message")
                .put("status", "completed")
                .put("role", "assistant")
                .put("content", JSONArray().put(part))
            emit(
                emitPayload(
                    JSONObject()
                        .put("type", "response.output_text.done")
                        .put("response_id", respId)
                        .put("item_id", msgItemId)
                        .put("output_index", outputIndex)
                        .put("content_index", 0)
                        .put("text", text),
                ),
            )
            emit(
                emitPayload(
                    JSONObject()
                        .put("type", "response.content_part.done")
                        .put("response_id", respId)
                        .put("item_id", msgItemId)
                        .put("output_index", outputIndex)
                        .put("content_index", 0)
                        .put("part", part),
                ),
            )
            emit(
                emitPayload(
                    JSONObject()
                        .put("type", "response.output_item.done")
                        .put("response_id", respId)
                        .put("output_index", outputIndex)
                        .put("item", item),
                ),
            )
            finalOutputItems.add(item)
            outputIndex++
            messageOpen = false
            accContent.clear()
            msgItemId = "msg_${UUID.randomUUID().toString().replace("-", "").take(18)}"
        }

        var aborted = false
        eventsFlow.collect { evt ->
            if (aborted) return@collect
            when (evt) {
                is AgentEvent.Meta -> if (evt.usage != null) usageData = evt.usage
                is AgentEvent.Ping -> emit(": keep-alive\n\n")
                is AgentEvent.Reasoning -> {
                    closeMessage()
                    if (!reasoningOpen) {
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.output_item.added")
                                    .put("response_id", respId)
                                    .put("output_index", outputIndex)
                                    .put(
                                        "item",
                                        JSONObject()
                                            .put("id", reasoningItemId)
                                            .put("type", "reasoning")
                                            .put("status", "in_progress")
                                            .put("summary", JSONArray()),
                                    ),
                            ),
                        )
                        reasoningOpen = true
                    }
                    accReasoning.append(evt.text)
                    emit(
                        emitPayload(
                            JSONObject()
                                .put("type", "response.reasoning_text.delta")
                                .put("response_id", respId)
                                .put("item_id", reasoningItemId)
                                .put("output_index", outputIndex)
                                .put("delta", evt.text),
                        ),
                    )
                }
                is AgentEvent.Text -> {
                    closeReasoning()
                    if (!messageOpen) {
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.output_item.added")
                                    .put("response_id", respId)
                                    .put("output_index", outputIndex)
                                    .put(
                                        "item",
                                        JSONObject()
                                            .put("id", msgItemId)
                                            .put("type", "message")
                                            .put("status", "in_progress")
                                            .put("role", "assistant")
                                            .put("content", JSONArray()),
                                    ),
                            ),
                        )
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.content_part.added")
                                    .put("response_id", respId)
                                    .put("item_id", msgItemId)
                                    .put("output_index", outputIndex)
                                    .put("content_index", 0)
                                    .put(
                                        "part",
                                        JSONObject()
                                            .put("type", "output_text")
                                            .put("text", "")
                                            .put("annotations", JSONArray()),
                                    ),
                            ),
                        )
                        messageOpen = true
                    }
                    accContent.append(evt.text)
                    emit(
                        emitPayload(
                            JSONObject()
                                .put("type", "response.output_text.delta")
                                .put("response_id", respId)
                                .put("item_id", msgItemId)
                                .put("output_index", outputIndex)
                                .put("content_index", 0)
                                .put("delta", evt.text),
                        ),
                    )
                }
                is AgentEvent.ToolCalls -> {
                    closeReasoning()
                    closeMessage()
                    for (tc in evt.calls) {
                        val rawId = tc.id
                        val fcId = if (rawId.startsWith("fc_")) rawId else "fc_$rawId"
                        val fn = tc.function
                        val fcAdded = JSONObject()
                            .put("id", fcId)
                            .put("type", "function_call")
                            .put("status", "in_progress")
                            .put("name", fn.name)
                            .put("call_id", rawId)
                            .put("arguments", "")
                        val fcDone = JSONObject()
                            .put("id", fcId)
                            .put("type", "function_call")
                            .put("status", "completed")
                            .put("name", fn.name)
                            .put("call_id", rawId)
                            .put("arguments", fn.arguments)
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.output_item.added")
                                    .put("response_id", respId)
                                    .put("output_index", outputIndex)
                                    .put("item", fcAdded),
                            ),
                        )
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.function_call_arguments.delta")
                                    .put("response_id", respId)
                                    .put("item_id", fcId)
                                    .put("output_index", outputIndex)
                                    .put("delta", fn.arguments),
                            ),
                        )
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.function_call_arguments.done")
                                    .put("response_id", respId)
                                    .put("item_id", fcId)
                                    .put("output_index", outputIndex)
                                    .put("name", fn.name)
                                    .put("arguments", fn.arguments),
                            ),
                        )
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "response.output_item.done")
                                    .put("response_id", respId)
                                    .put("output_index", outputIndex)
                                    .put("item", fcDone),
                            ),
                        )
                        finalOutputItems.add(fcDone)
                        outputIndex++
                    }
                }
                is AgentEvent.Finish -> finalFinish = evt.reason
                is AgentEvent.Error -> {
                    if (finalOutputItems.isEmpty() && accContent.isEmpty()) {
                        emit(
                            emitPayload(
                                JSONObject()
                                    .put("type", "error")
                                    .put("error", JSONObject().put("message", evt.error.message ?: "Upstream error")),
                            ),
                        )
                        aborted = true
                    }
                }
            }
        }

        if (aborted) return@flow

        closeReasoning()
        closeMessage()

        val hasFc = finalOutputItems.any { it.optStringOrNull("type") == "function_call" }
        val isIncomplete = finalFinish == "length" && !hasFc
        val inTok = usageData.optInt("prompt_tokens", 0).takeIf { it > 0 } ?: 10
        val outArr = JSONArray().apply { finalOutputItems.forEach { put(it) } }
        val outTok = usageData.optInt("completion_tokens", 0).takeIf { it > 0 } ?: maxOf(1, outArr.toString().length / 4)

        val finalResp = JSONObject()
            .put("id", respId)
            .put("object", "response")
            .put("created_at", createdAt)
            .put("model", model)
            .put("status", if (isIncomplete) "incomplete" else "completed")
            .put("output", outArr)
            .put(
                "usage",
                JSONObject()
                    .put("input_tokens", inTok)
                    .put("output_tokens", outTok)
                    .put("total_tokens", inTok + outTok),
            )
        if (isIncomplete) {
            finalResp.put("incomplete_details", JSONObject().put("reason", "max_output_tokens"))
            emit(emitPayload(JSONObject().put("type", "response.incomplete").put("response", finalResp)))
        } else {
            emit(emitPayload(JSONObject().put("type", "response.completed").put("response", finalResp)))
        }

        saveStoredResponse(respId, finalResp, appendOutputToHistory(historyMessages, finalOutputItems))
    }
}
