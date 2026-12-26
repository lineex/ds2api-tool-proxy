package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.shallowCopy
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitAll
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.flow
import org.json.JSONArray
import org.json.JSONObject

data class ExtractedChunk(
    val chunkId: String?,
    val deltaContent: String,
    val deltaReasoning: String,
    val deltaToolCalls: JSONArray?,
    val finishReason: String?,
    val usage: JSONObject?,
)

typealias UpstreamStreamer = (url: String, payload: JSONObject, headers: Map<String, String>, fallbackUrl: String?) -> Flow<String>
typealias ChunkExtractor = (rawData: String) -> ExtractedChunk
typealias MaxTokensCalculator = (messages: List<JSONObject>, requestedMaxTokens: Int?) -> Int

private class StopStreamSignal : RuntimeException()

object AgentLoop {

    private fun formatToolCallsAsXml(toolCalls: List<ToolCall>): String {
        val invokes = ArrayList<String>(toolCalls.size)
        for (tc in toolCalls) {
            val argsObj = try {
                val raw = tc.function.arguments.trim()
                if (raw.isEmpty()) JSONObject() else JSONObject(raw)
            } catch (_: Exception) {
                JSONObject()
            }
            val paramStrs = ArrayList<String>()
            val keys = argsObj.keys()
            while (keys.hasNext()) {
                val k = keys.next()
                val v = argsObj.get(k)
                paramStrs.add("<parameter name=\"$k\">${PromptInjector.serializeParamValue(v)}</parameter>")
            }
            val body = paramStrs.joinToString("\n")
            if (body.isNotEmpty()) {
                invokes.add("<invoke name=\"${tc.function.name}\">\n$body\n</invoke>")
            } else {
                invokes.add("<invoke name=\"${tc.function.name}\"></invoke>")
            }
        }
        return "<tool_calls>\n${invokes.joinToString("\n")}\n</tool_calls>"
    }

    private fun buildContinuationMessages(
        baseMessages: List<JSONObject>,
        accumulatedText: String,
    ): List<JSONObject> {
        val msgs = baseMessages.map { JSONObject(it.toString()) }.toMutableList()
        val snapshot = if (accumulatedText.length > 24000) {
            accumulatedText.take(6000) + "\n\n...[earlier part already generated]...\n\n" + accumulatedText.takeLast(18000)
        } else {
            accumulatedText
        }
        val tailAnchor = accumulatedText.takeLast(160).replace("\n", "\\n")
        msgs.add(JSONObject().put("role", "assistant").put("content", snapshot))
        msgs.add(
            JSONObject().put("role", "user").put(
                "content",
                "[System Auto-Continue]\n" +
                    "Your previous response was cut off by an output length limit. " +
                    "The exact end of what was already emitted is: \"$tailAnchor\"\n" +
                    "Continue seamlessly from the VERY NEXT character. " +
                    "DO NOT repeat any previously written sentences, headings, or code; DO NOT add greetings like 'Sure' or 'Continuing'.",
            ),
        )
        return msgs
    }

    fun iterAgentEvents(
        upstreamUrl: String,
        fallbackUrl: String?,
        payload: JSONObject,
        headers: Map<String, String>,
        streamFn: UpstreamStreamer = UpstreamHttpClient::streamUpstreamLines,
        extractChunkFn: ChunkExtractor,
        computeMaxTokensFn: MaxTokensCalculator,
        hasClientTools: Boolean,
        tools: List<Tool>?,
        toolChoice: Any? = null,
        requestedMaxTokens: Int? = null,
        builtinWebsearchActive: Boolean = false,
    ): Flow<AgentEvent> = flow {
        val cfg = ConfigManager.config
        val effectiveTools = when {
            !tools.isNullOrEmpty() -> tools
            builtinWebsearchActive -> WebSearchExecutor.BUILTIN_WEBSEARCH_TOOLS
            else -> emptyList()
        }
        val effectiveHasTools = effectiveTools.isNotEmpty()
        val maxRepairAttempts = if (cfg.enableAutoRepair && effectiveHasTools) cfg.maxRepairAttempts.coerceIn(0, 5) else 0
        var maxContinueRounds = if (cfg.enableAutoContinue) cfg.maxContinueRounds.coerceIn(0, 10) else 0
        if (requestedMaxTokens != null && requestedMaxTokens in 1..511) {
            maxContinueRounds = 0
        }

        val initialArr = payload.optJSONArray("messages") ?: JSONArray()
        var currMessages: List<JSONObject> = (0 until initialArr.length()).mapNotNull { initialArr.optJSONObject(it) }
        var baseMessagesForContinue: List<JSONObject> = currMessages
        val maxSearchRounds = if (builtinWebsearchActive) 3 else 0
        var searchRound = 0
        var repairAttempts = 0
        var continueRound = 0
        val accumulatedEmitted = StringBuilder()
        var chunkId = "chatcmpl-${System.currentTimeMillis() / 1000}"
        var latestUsage: JSONObject? = null

        while (true) {
            val isFinalSearchSynthesis = builtinWebsearchActive && searchRound >= maxSearchRounds
            val isContinuationTurn = continueRound > 0
            val roundHasTools = effectiveHasTools && !isContinuationTurn

            if (cfg.enableContextCompression) {
                val (softCap, learnedBytes) = UpstreamHttpClient.getEffectiveInputCap(
                    upstreamUrl,
                    payload.optString("model", cfg.defaultModel),
                    maxOf(4096, cfg.contextLength.coerceAtLeast(8192) - 8192),
                )
                val (compacted, changed) = ContextManager.compactMessagesForContext(
                    messages = currMessages,
                    maxInputTokens = softCap,
                    maxPayloadBytes = learnedBytes,
                )
                if (changed) currMessages = compacted
            }

            val roundPayload = payload.shallowCopy()
            val msgsJsonArr = JSONArray()
            currMessages.forEach { msgsJsonArr.put(it) }
            roundPayload.put("messages", msgsJsonArr)
            roundPayload.put("max_tokens", computeMaxTokensFn(currMessages, requestedMaxTokens))

            val forceToolCall = roundHasTools && !isFinalSearchSynthesis && ToolValidator.isToolChoiceForcingTool(toolChoice)
            val holdText = forceToolCall && repairAttempts < maxRepairAttempts

            val parser = UnifiedStreamParser(
                hasTools = roundHasTools,
                tools = if (roundHasTools) effectiveTools else emptyList(),
                toolChoice = toolChoice,
            )

            val heldTexts = ArrayList<String>()
            val rawContentParts = ArrayList<String>()
            val parsedTcs = ArrayList<ToolCall>()
            var turnFinish = "stop"
            var streamErr: Throwable? = null

            val contLeadBuf = StringBuilder()
            var contFlushed = !isContinuationTurn

            suspend fun emitTextWithDedup(txt: String) {
                if (contFlushed) {
                    accumulatedEmitted.append(txt)
                    emit(AgentEvent.Text(txt))
                    return
                }
                contLeadBuf.append(txt)
                if (contLeadBuf.length >= 240) {
                    val deduped = ContextManager.dedupContinuationPrefix(accumulatedEmitted.toString(), contLeadBuf.toString())
                    contLeadBuf.clear()
                    contFlushed = true
                    if (deduped.isNotEmpty()) {
                        accumulatedEmitted.append(deduped)
                        emit(AgentEvent.Text(deduped))
                    }
                }
            }

            try {
                streamFn(upstreamUrl, roundPayload, headers, fallbackUrl).collect { line ->
                    val lineStr = line.trim()
                    if (lineStr.startsWith("data:")) {
                        val rawData = lineStr.substring(5).trim()
                        if (rawData == "[DONE]") throw StopStreamSignal()
                        if (rawData.isNotEmpty()) {
                            val chunk = try {
                                extractChunkFn(rawData)
                            } catch (_: Exception) {
                                null
                            }
                            if (chunk != null) {
                                if (!chunk.chunkId.isNullOrEmpty()) chunkId = chunk.chunkId
                                if (chunk.usage != null) latestUsage = chunk.usage
                                if (chunk.deltaContent.isNotEmpty()) rawContentParts.add(chunk.deltaContent)

                                for (evt in parser.feed(
                                    deltaContent = chunk.deltaContent,
                                    deltaReasoning = chunk.deltaReasoning,
                                    deltaToolCalls = chunk.deltaToolCalls,
                                    finishReason = chunk.finishReason,
                                    usage = chunk.usage,
                                )) {
                                    when (evt) {
                                        is AgentEvent.Reasoning -> emit(evt)
                                        is AgentEvent.Text -> if (holdText) heldTexts.add(evt.text) else emitTextWithDedup(evt.text)
                                        else -> {}
                                    }
                                }
                                if (parser.shouldStopUpstream) throw StopStreamSignal()
                            }
                        }
                    }
                }
            } catch (_: StopStreamSignal) {
                // Clean early stop on [DONE] or post-tool hallucination cutoff
            } catch (e: Throwable) {
                streamErr = e
                LogBus.log("[AgentLoop Stream Error] ${e.message}")
            }

            for (evt in parser.finalize()) {
                when (evt) {
                    is AgentEvent.Reasoning -> emit(evt)
                    is AgentEvent.Text -> if (holdText) heldTexts.add(evt.text) else emitTextWithDedup(evt.text)
                    is AgentEvent.ToolCalls -> parsedTcs.addAll(evt.calls)
                    is AgentEvent.Finish -> turnFinish = evt.reason
                    else -> {}
                }
            }

            if (!contFlushed && contLeadBuf.isNotEmpty()) {
                val deduped = ContextManager.dedupContinuationPrefix(accumulatedEmitted.toString(), contLeadBuf.toString())
                contLeadBuf.clear()
                contFlushed = true
                if (deduped.isNotEmpty()) {
                    accumulatedEmitted.append(deduped)
                    emit(AgentEvent.Text(deduped))
                }
            }

            if (parser.usage != null) latestUsage = parser.usage
            emit(AgentEvent.Meta(chunkId, latestUsage))

            val rawAssistant = rawContentParts.joinToString("")

            // 1. Schema Validation + Multi-Attempt Self-Correction Retry
            if (maxRepairAttempts > 0 && roundHasTools && !isFinalSearchSynthesis && repairAttempts < maxRepairAttempts) {
                val malformedAttempt = parsedTcs.isEmpty() && ToolValidator.looksLikeMalformedToolAttempt(rawAssistant)
                val shouldValidate = parsedTcs.isNotEmpty() || forceToolCall || malformedAttempt
                if (shouldValidate) {
                    val vRes = if (malformedAttempt) {
                        ToolValidator.ValidationResult(
                            false,
                            "Your previous output contained malformed or incomplete tool-call XML/JSON tags that could not be parsed.",
                        )
                    } else {
                        ToolValidator.validateToolCalls(parsedTcs, effectiveTools, toolChoice)
                    }
                    if (!vRes.isValid) {
                        repairAttempts++
                        LogBus.log("[AutoRepair $repairAttempts/$maxRepairAttempts] Schema validation failed (${vRes.errorSummary}); running self-correction turn...")
                        val failedNames = parsedTcs.map { it.function.name }.filter { it.isNotEmpty() }
                        currMessages = ToolValidator.buildRepairMessages(
                            baseMessages = currMessages,
                            rawAssistantOutput = rawAssistant,
                            errorSummary = vRes.errorSummary,
                            tools = effectiveTools,
                            failedToolNames = failedNames,
                        )
                        continue
                    }
                }
            }

            if (heldTexts.isNotEmpty() && parsedTcs.isEmpty()) {
                for (ht in heldTexts) {
                    accumulatedEmitted.append(ht)
                    emit(AgentEvent.Text(ht))
                }
            }

            // 2. Built-in WebSearch Execution Loop
            if (builtinWebsearchActive && parsedTcs.isNotEmpty() && searchRound < maxSearchRounds) {
                searchRound++
                val summary = parsedTcs.joinToString(", ") { "${it.function.name}(${it.function.arguments})" }
                LogBus.log("[BuiltinSearch Round $searchRound] Executing: ${summary.take(200)}")
                emit(AgentEvent.Reasoning("\n[正在联网检索第 $searchRound 轮: $summary]\n"))

                val results = coroutineScope {
                    parsedTcs.map { tc ->
                        async { WebSearchExecutor.executeBuiltinToolCall(tc) }
                    }.awaitAll()
                }

                val xmlCalls = formatToolCallsAsXml(parsedTcs)
                val nextMessages = currMessages.toMutableList()
                nextMessages.add(JSONObject().put("role", "assistant").put("content", xmlCalls))
                val respBlocks = parsedTcs.zip(results).map { (tc, res) ->
                    "<tool_response name=\"${tc.function.name}\" id=\"${tc.id}\">\n$res\n</tool_response>"
                }.toMutableList()
                if (searchRound >= maxSearchRounds) {
                    respBlocks.add("\nNow synthesize the search results above and provide a direct, accurate final answer with citations.")
                }
                nextMessages.add(JSONObject().put("role", "user").put("content", respBlocks.joinToString("\n")))
                currMessages = nextMessages
                baseMessagesForContinue = nextMessages
                accumulatedEmitted.clear()
                continue
            }

            // 3. Seamless Long-Text Auto-Continue on finish_reason == "length"
            if (turnFinish == "length" &&
                parsedTcs.isEmpty() &&
                !forceToolCall &&
                accumulatedEmitted.toString().isNotBlank() &&
                continueRound < maxContinueRounds
            ) {
                continueRound++
                LogBus.log("[AutoContinue Round $continueRound/$maxContinueRounds] Output truncated (${accumulatedEmitted.length} chars); requesting seamless continuation...")
                currMessages = buildContinuationMessages(baseMessagesForContinue, accumulatedEmitted.toString())
                continue
            }

            // 4. Emit final tool_calls or finish
            if (streamErr != null && parsedTcs.isEmpty() && rawContentParts.isEmpty() && accumulatedEmitted.isEmpty()) {
                emit(AgentEvent.Error(streamErr))
                return@flow
            }

            if (parsedTcs.isNotEmpty() && !builtinWebsearchActive) {
                if (heldTexts.isNotEmpty()) {
                    val cleanPre = ToolParser.stripAllToolTags(heldTexts.joinToString(""))
                    if (cleanPre.isNotEmpty()) emit(AgentEvent.Text(cleanPre))
                }
                emit(AgentEvent.ToolCalls(parsedTcs))
                emit(AgentEvent.Finish("tool_calls"))
            } else {
                emit(AgentEvent.Finish(turnFinish))
            }
            return@flow
        }
    }
}
