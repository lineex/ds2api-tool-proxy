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
import kotlinx.coroutines.flow.takeWhile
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
        val effectiveTools = when {
            !tools.isNullOrEmpty() -> tools
            builtinWebsearchActive -> WebSearchExecutor.BUILTIN_WEBSEARCH_TOOLS
            else -> emptyList()
        }
        val effectiveHasTools = effectiveTools.isNotEmpty()
        val enableRepair = ConfigManager.config.enableAutoRepair && effectiveHasTools

        val initialArr = payload.optJSONArray("messages") ?: JSONArray()
        var currMessages: List<JSONObject> = (0 until initialArr.length()).mapNotNull { initialArr.optJSONObject(it) }
        val maxSearchRounds = if (builtinWebsearchActive) 3 else 0
        var searchRound = 0
        var repairUsed = false
        var chunkId = "chatcmpl-${System.currentTimeMillis() / 1000}"
        var latestUsage: JSONObject? = null

        while (true) {
            val isFinalSearchSynthesis = builtinWebsearchActive && searchRound >= maxSearchRounds
            val roundPayload = payload.shallowCopy()
            val msgsJsonArr = JSONArray()
            currMessages.forEach { msgsJsonArr.put(it) }
            roundPayload.put("messages", msgsJsonArr)
            roundPayload.put("max_tokens", computeMaxTokensFn(currMessages, requestedMaxTokens))

            val forceToolCall = effectiveHasTools && !isFinalSearchSynthesis && ToolValidator.isToolChoiceForcingTool(toolChoice)
            val holdText = forceToolCall && !repairUsed && enableRepair

            val parser = UnifiedStreamParser(
                hasTools = effectiveHasTools,
                tools = effectiveTools,
                toolChoice = toolChoice,
            )

            val heldTexts = ArrayList<String>()
            val rawContentParts = ArrayList<String>()
            val parsedTcs = ArrayList<ToolCall>()
            var turnFinish = "stop"
            var streamErr: Throwable? = null

            try {
                streamFn(upstreamUrl, roundPayload, headers, fallbackUrl)
                    .takeWhile { line ->
                        val lineStr = line.trim()
                        if (lineStr.startsWith("data:")) {
                            val rawData = lineStr.substring(5).trim()
                            if (rawData == "[DONE]") return@takeWhile false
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
                                            is AgentEvent.Text -> if (holdText) heldTexts.add(evt.text) else emit(evt)
                                            else -> {}
                                        }
                                    }
                                    if (parser.shouldStopUpstream) return@takeWhile false
                                }
                            }
                        }
                        true
                    }
                    .collect { }
            } catch (e: Throwable) {
                streamErr = e
                LogBus.log("[AgentLoop Stream Error] ${e.message}")
            }

            for (evt in parser.finalize()) {
                when (evt) {
                    is AgentEvent.Reasoning -> emit(evt)
                    is AgentEvent.Text -> if (holdText) heldTexts.add(evt.text) else emit(evt)
                    is AgentEvent.ToolCalls -> parsedTcs.addAll(evt.calls)
                    is AgentEvent.Finish -> turnFinish = evt.reason
                    else -> {}
                }
            }

            if (parser.usage != null) latestUsage = parser.usage
            emit(AgentEvent.Meta(chunkId, latestUsage))

            // 1. Schema Validation + 1-shot Self-Correction Retry
            if (enableRepair && effectiveHasTools && !isFinalSearchSynthesis && !repairUsed) {
                val shouldValidate = parsedTcs.isNotEmpty() || forceToolCall
                if (shouldValidate) {
                    val vRes = ToolValidator.validateToolCalls(parsedTcs, effectiveTools, toolChoice)
                    if (!vRes.isValid) {
                        repairUsed = true
                        LogBus.log("[AutoRepair] Schema validation failed (${vRes.errorSummary}); running self-correction turn...")
                        val rawAssistant = rawContentParts.joinToString("")
                        currMessages = ToolValidator.buildRepairMessages(currMessages, rawAssistant, vRes.errorSummary)
                        continue
                    }
                }
            }

            if (heldTexts.isNotEmpty() && parsedTcs.isEmpty()) {
                for (ht in heldTexts) emit(AgentEvent.Text(ht))
            }

            // 2. Built-in WebSearch Execution Loop (only when client sent NO tools & builtin search active)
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
                continue
            }

            // 3. Emit final tool_calls or finish
            if (streamErr != null && parsedTcs.isEmpty() && rawContentParts.isEmpty()) {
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
