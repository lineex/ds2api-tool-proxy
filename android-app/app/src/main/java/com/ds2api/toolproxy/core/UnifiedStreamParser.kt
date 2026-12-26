package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.FunctionCall
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.optIntOrNull
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.max
import kotlin.math.min

class UnifiedStreamParser(
    hasTools: Boolean = false,
    private val tools: List<Tool> = emptyList(),
    private val toolChoice: Any? = null,
) {
    val hasTools: Boolean = hasTools && !ToolValidator.isToolChoiceNone(toolChoice)

    private var textBuf = ""
    private var inThink = false
    private var thinkCloseTag = "</think>"

    private var inToolBuffer = false
    private var toolBuf = ""
    private var toolEnvelope: String? = null

    private var hasEmittedText = false
    private val collectedToolCalls = ArrayList<ToolCall>()
    private var postToolBuf = ""

    private data class NativeEntry(
        var id: String? = null,
        var type: String = "function",
        var name: String = "",
        var arguments: String = "",
    )

    private val nativeCalls = LinkedHashMap<Int, NativeEntry>()

    var upstreamFinishReason: String? = null
        private set
    var usage: JSONObject? = null
        private set
    var shouldStopUpstream: Boolean = false
        private set
    private var finalized = false

    companion object {
        private val LT_PREFIXES = listOf(
            "<tool_calls>",
            "<tool_call>",
            "<invoke",
            "<function_calls>",
            "<function_call>",
            "<function=",
            "<minimax:tool_call>",
            "<antml:function_calls>",
            "<antml:invoke",
            "<|dsml|",
            "<｜dsml｜",
            "<|tool",
            "<｜tool",
            "<think>",
            "<reasoning>",
            "<thought>",
            "<|thought|>",
            "<｜thought｜>",
        )

        private val THINK_TAG_PAIRS = listOf(
            "<think>" to "</think>",
            "<reasoning>" to "</reasoning>",
            "<thought>" to "</thought>",
            "<|thought|>" to "<|/thought|>",
            "<｜thought｜>" to "<｜/thought｜>",
        )

        private val IN_THINK_TOOL_ESCAPE_RE = Regex(
            "<(?:[|｜]dsml[|｜])?(?:tool_calls?|function_calls?)\\s*>" +
                "|<[|｜]\\s*tool[\\s_▁]*calls?[\\s_▁]*begin\\s*[|｜]>" +
                "|<(?:minimax:tool_call|antml:function_calls)\\s*>" +
                "|<invoke\\s+[^>]*name=",
            RegexOption.IGNORE_CASE,
        )

        private val HALLUCINATION_MARKERS = listOf(
            "<tool_response",
            "<function_response",
            "</tool_response",
            "<|tool_response",
            "<｜tool_response",
            "<｜tool▁response",
            "\nobservation:",
            "\ntool output:",
            "\ntool result:",
            "\nexecution result:",
        )

        private val CONSECUTIVE_TOOL_PREFIXES = listOf(
            "<tool_calls",
            "<tool_call",
            "<invoke",
            "<function",
            "<|dsml|",
            "<｜dsml｜",
            "<|tool",
            "<｜tool",
            "[tool_calls]",
        )
    }

    fun feed(
        deltaContent: String = "",
        deltaReasoning: String = "",
        deltaToolCalls: JSONArray? = null,
        finishReason: String? = null,
        usage: JSONObject? = null,
    ): List<AgentEvent> {
        val events = ArrayList<AgentEvent>()

        if (usage != null) this.usage = usage
        if (finishReason != null) this.upstreamFinishReason = finishReason
        if (deltaReasoning.isNotEmpty()) events.add(AgentEvent.Reasoning(deltaReasoning))

        if (deltaToolCalls != null) {
            for (i in 0 until deltaToolCalls.length()) {
                val item = deltaToolCalls.optJSONObject(i) ?: continue
                val idx = item.optIntOrNull("index") ?: nativeCalls.size
                val entry = nativeCalls.getOrPut(idx) { NativeEntry() }
                item.optStringOrNull("id")?.let { if (it.isNotEmpty()) entry.id = it }
                item.optStringOrNull("type")?.let { if (it.isNotEmpty()) entry.type = it }
                val fn = item.optJSONObject("function")
                if (fn != null) {
                    fn.optStringOrNull("name")?.let { entry.name += it }
                    if (fn.has("arguments") && !fn.isNull("arguments")) {
                        entry.arguments += fn.get("arguments").toString()
                    }
                }
            }
        }

        if (deltaContent.isEmpty()) return events

        if (collectedToolCalls.isNotEmpty() && !inToolBuffer) {
            postToolBuf += deltaContent
            if (inspectPostToolBuf()) return events
        }

        textBuf += deltaContent

        while (textBuf.isNotEmpty() || inToolBuffer) {
            if (inToolBuffer) {
                val prevLen = toolBuf.length
                if (textBuf.isNotEmpty()) {
                    toolBuf += textBuf
                    textBuf = ""
                }
                val (done, completePart, remainder) = checkToolBlockComplete(checkFrom = max(0, prevLen - 32))
                if (!done) break

                inToolBuffer = false
                toolBuf = ""
                val prevEnv = toolEnvelope
                toolEnvelope = null

                val parsed = ToolParser.parseXmlToolCalls(
                    text = completePart,
                    tools = tools,
                    allowIncomplete = false,
                    toolChoice = toolChoice,
                )
                if (parsed.toolCalls.isNotEmpty()) {
                    if (parsed.cleanText.isNotEmpty()) emitText(parsed.cleanText, events)
                    collectedToolCalls.addAll(parsed.toolCalls)
                    if (remainder.isNotEmpty()) {
                        postToolBuf += remainder
                        inspectPostToolBuf()
                    }
                    if (shouldStopUpstream || textBuf.isEmpty()) break
                    continue
                } else {
                    if (prevEnv == "fenced_json" || prevEnv == "raw_json") {
                        emitText(completePart, events)
                    } else {
                        val stripped = ToolParser.stripAllToolTags(completePart)
                        if (stripped.isNotEmpty()) emitText(stripped, events)
                    }
                    if (remainder.isNotEmpty()) {
                        textBuf = remainder
                        continue
                    }
                    break
                }
            }

            if (textBuf.isEmpty()) break

            if (inThink) {
                val low = textBuf.lowercase()
                val closePos = low.indexOf(thinkCloseTag)

                val escapePos = if (hasTools) {
                    IN_THINK_TOOL_ESCAPE_RE.find(textBuf)?.range?.first ?: -1
                } else -1

                if (escapePos != -1 && (closePos == -1 || escapePos < closePos)) {
                    val thinkChunk = textBuf.substring(0, escapePos)
                    textBuf = textBuf.substring(escapePos)
                    inThink = false
                    if (thinkChunk.isNotEmpty()) events.add(AgentEvent.Reasoning(thinkChunk))
                    continue
                }

                if (closePos != -1) {
                    val thinkChunk = textBuf.substring(0, closePos)
                    textBuf = textBuf.substring(closePos + thinkCloseTag.length)
                    inThink = false
                    if (thinkChunk.isNotEmpty()) events.add(AgentEvent.Reasoning(thinkChunk))
                    continue
                } else {
                    val holdLen = max(thinkCloseTag.length, if (hasTools) 28 else 0)
                    if (textBuf.length > holdLen) {
                        val emitPart = textBuf.substring(0, textBuf.length - holdLen)
                        textBuf = textBuf.substring(textBuf.length - holdLen)
                        if (emitPart.isNotEmpty()) events.add(AgentEvent.Reasoning(emitPart))
                    }
                    break
                }
            }

            val low = textBuf.lowercase()
            var thinkPos = -1
            var foundThinkOpenLen = 7
            var foundThinkClose = "</think>"
            for ((tOpen, tClose) in THINK_TAG_PAIRS) {
                val idx = low.indexOf(tOpen)
                if (idx != -1 && (thinkPos == -1 || idx < thinkPos)) {
                    thinkPos = idx
                    foundThinkOpenLen = tOpen.length
                    foundThinkClose = tClose
                }
            }

            val toolTrigger = if (hasTools) findToolTrigger() else null
            val toolPos = toolTrigger?.first ?: -1

            if (thinkPos != -1 && (toolPos == -1 || thinkPos < toolPos)) {
                val pre = textBuf.substring(0, thinkPos)
                if (pre.isNotEmpty()) emitText(pre, events)
                textBuf = textBuf.substring(thinkPos + foundThinkOpenLen)
                inThink = true
                thinkCloseTag = foundThinkClose
                continue
            }

            if (toolTrigger != null) {
                val (tPos, tEnv) = toolTrigger
                val pre = textBuf.substring(0, tPos)
                if (pre.isNotEmpty()) emitText(pre, events)
                toolBuf = textBuf.substring(tPos)
                textBuf = ""
                inToolBuffer = true
                toolEnvelope = tEnv
                continue
            }

            val safeCut = computeSafeHoldback()
            if (safeCut > 0) {
                val emitPart = textBuf.substring(0, safeCut)
                textBuf = textBuf.substring(safeCut)
                if (emitPart.isNotEmpty()) emitText(emitPart, events)
            }
            break
        }

        return events
    }

    private fun inspectPostToolBuf(): Boolean {
        val postLow = postToolBuf.lowercase()
        val trimmedStartLow = postLow.trimStart()
        if (HALLUCINATION_MARKERS.any { it in postLow } ||
            trimmedStartLow.startsWith("observation:") ||
            trimmedStartLow.startsWith("tool output:") ||
            trimmedStartLow.startsWith("tool result:")
        ) {
            shouldStopUpstream = true
            postToolBuf = ""
            return true
        }

        val stripped = postToolBuf.trimStart()
        if (stripped.isEmpty()) return true

        if (stripped.startsWith("```")) {
            val afterFence = stripped.substring(3).trimStart()
            if (afterFence.isEmpty()) return true
            val afLow = afterFence.lowercase()
            if (CONSECUTIVE_TOOL_PREFIXES.any { afLow.startsWith(it) }) {
                textBuf += afterFence
                postToolBuf = ""
                return false
            }
            if (afterFence.length > 40 || HALLUCINATION_MARKERS.any { it in afLow }) {
                shouldStopUpstream = true
                postToolBuf = ""
            }
            return true
        }

        val sLow = stripped.lowercase()
        if (CONSECUTIVE_TOOL_PREFIXES.any { sLow.startsWith(it) || it.startsWith(sLow) }) {
            if (CONSECUTIVE_TOOL_PREFIXES.any { sLow.startsWith(it) } || stripped.length >= 15) {
                textBuf += postToolBuf
                postToolBuf = ""
                return false
            }
            return true
        }

        if (stripped.length > 40) {
            shouldStopUpstream = true
            postToolBuf = ""
        }
        return true
    }

    private fun emitText(text: String, events: MutableList<AgentEvent>) {
        if (text.isEmpty()) return
        hasEmittedText = true
        events.add(AgentEvent.Text(text))
    }

    private fun findToolTrigger(): Pair<Int, String>? {
        val buf = textBuf
        val low = buf.lowercase()
        var best: Pair<Int, String>? = null

        fun consider(pos: Int, env: String) {
            if (pos != -1 && (best == null || pos < best!!.first)) {
                best = pos to env
            }
        }

        Regex("<[|｜]\\s*tool[\\s_▁]*calls[\\s_▁]*begin\\s*[|｜]>").find(low)?.let {
            consider(it.range.first, "ds_native_calls")
        }
        Regex("<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*begin\\s*[|｜]>").find(low)?.let {
            consider(it.range.first, "ds_native_single")
        }

        val xmlPat = Regex("<(?:[|｜]dsml[|｜])?(?:function_calls?|tool_calls?)|<(?:minimax:tool_call|antml:function_calls)")
        for (m in xmlPat.findAll(low)) {
            val tagTxt = m.value
            if ("tool_call" in tagTxt && "tool_calls" !in tagTxt && "minimax" !in tagTxt) {
                consider(m.range.first, "xml_tool_call")
            } else {
                consider(m.range.first, "xml_tool_calls")
            }
        }

        Regex("<function\\s*=").find(low)?.let { consider(it.range.first, "qwen_function") }
        Regex("<(?:[|｜]dsml[|｜]|antml:)?invoke\\s+").find(low)?.let { consider(it.range.first, "bare_invoke") }

        val misIdx = low.indexOf("[tool_calls]")
        if (misIdx != -1) consider(misIdx, "mistral")

        val fenceRegex = Regex("```(?:xml|json|tool_call|tool_calls|text)?\\s*")
        val jsonKeyStart = Regex("""^[\[{]\s*"(?:name|function|tool)"\s*:""")
        for (fm in fenceRegex.findAll(low)) {
            val after = low.substring(fm.range.last + 1)
            if (after.isEmpty()) continue
            if (after.startsWith("<tool") || after.startsWith("<invoke") || after.startsWith("<function") ||
                after.startsWith("<|dsml|") || after.startsWith("<｜dsml｜") ||
                after.startsWith("<|tool") || after.startsWith("<｜tool") ||
                after.startsWith("<minimax:tool_call") || after.startsWith("<antml:") ||
                after.startsWith("[tool_calls]")
            ) {
                when {
                    after.startsWith("<tool_calls") || after.startsWith("<function_calls") ||
                        after.startsWith("<|dsml|function_calls") || after.startsWith("<｜dsml｜function_calls") ->
                        consider(fm.range.first, "xml_tool_calls")
                    after.startsWith("<tool_call") -> consider(fm.range.first, "xml_tool_call")
                    after.startsWith("<function=") -> consider(fm.range.first, "qwen_function")
                    after.startsWith("<invoke") -> consider(fm.range.first, "bare_invoke")
                    else -> consider(fm.range.first, "xml_tool_calls")
                }
            } else if (jsonKeyStart.containsMatchIn(after)) {
                consider(fm.range.first, "fenced_json")
            }
        }

        if (!hasEmittedText) {
            val lstripped = buf.trimStart()
            val leadingWs = buf.length - lstripped.length
            if (Regex("""^[\[{]\s*"(?:name|function|tool)"\s*:""", RegexOption.IGNORE_CASE).containsMatchIn(lstripped)) {
                consider(leadingWs, "raw_json")
            }
        }

        return best
    }

    private fun computeSafeHoldback(): Int {
        val buf = textBuf
        val n = buf.length
        var holdFrom = n

        val ltPos = buf.lastIndexOf('<')
        if (ltPos != -1) {
            val tail = buf.substring(ltPos).lowercase()
            val prefixes = if (hasTools) LT_PREFIXES else listOf("<think>", "<reasoning>", "<thought>", "<|thought|>", "<｜thought｜>")
            if (prefixes.any { it.startsWith(tail) }) {
                holdFrom = min(holdFrom, ltPos)
            }
        }

        if (hasTools) {
            val brPos = buf.lastIndexOf('[')
            if (brPos != -1) {
                val tail = buf.substring(brPos).lowercase()
                if ("[tool_calls]".startsWith(tail)) {
                    holdFrom = min(holdFrom, brPos)
                }
            }

            val tickPos = buf.lastIndexOf("```")
            if (tickPos != -1) {
                val after = buf.substring(tickPos + 3)
                if (after.length < 35) {
                    val mLang = Regex("^([a-zA-Z0-9_\\-]*)\\s*([\\s\\S]*)$").matchEntire(after)
                    if (mLang != null) {
                        val lang = mLang.groupValues[1].lowercase()
                        val body = mLang.groupValues[2].lowercase()
                        val possibleLangs = listOf("", "xml", "json", "tool_call", "tool_calls", "text")
                        val bodyPrefixes = listOf(
                            "<tool_calls", "<tool_call", "<invoke", "<function", "<|dsml|", "<｜dsml｜", "<|tool", "<｜tool",
                            "{\"name\"", "{\"function\"", "{\"tool\"", "[{\"name\"", "[tool_calls]",
                        )
                        if (possibleLangs.any { it.startsWith(lang) }) {
                            if (body.isEmpty() ||
                                bodyPrefixes.any { it.startsWith(body) } ||
                                Regex("^[\\[{]\\s*\"?(?:name|function|tool)?").containsMatchIn(body)
                            ) {
                                holdFrom = min(holdFrom, tickPos)
                            }
                        }
                    }
                }
            } else if (buf.endsWith("`")) {
                val stripTicks = buf.length - buf.trimEnd('`').length
                holdFrom = min(holdFrom, n - stripTicks)
            }

            if (!hasEmittedText) {
                val lstripped = buf.trimStart()
                if ((lstripped.startsWith("{") || lstripped.startsWith("[")) && lstripped.length < 25) {
                    val partialJsonRegex = Regex("^[\\[{]\\s*(?:\"(?:n|na|nam|name|f|fu|fun|func|funct|functi|functio|function|t|to|too|tool)?\"?)?\$", RegexOption.IGNORE_CASE)
                    if (partialJsonRegex.matches(lstripped)) {
                        holdFrom = 0
                    }
                }
            }
        }

        return max(0, holdFrom)
    }

    private fun checkToolBlockComplete(checkFrom: Int = 0): Triple<Boolean, String, String> {
        val buf = toolBuf
        val env = toolEnvelope
        val safeFrom = checkFrom.coerceIn(0, buf.length)
        val tail = buf.substring(safeFrom).lowercase()

        when (env) {
            "xml_tool_calls", "xml_tool_call" -> {
                if ("</" !in tail && "/>" !in tail && "```" !in tail) return Triple(false, "", "")
                val tagName = if (env == "xml_tool_calls") "tool_calls" else "tool_call"
                val norm = ToolParser.normalizeToolTags(buf)
                val spans = ToolParser.scanXmlEnvelopeSpans(norm, listOf(tagName))
                if (spans.isNotEmpty() && spans[0].isClosed) {
                    var fe = spans[0].fullEnd
                    if (norm.trimStart().startsWith("```")) {
                        val rem = norm.substring(fe)
                        val mCloseFence = Regex("^\\s*```").find(rem)
                        if (mCloseFence != null) {
                            fe += mCloseFence.range.last + 1
                        } else if (rem.trim().isEmpty() || rem.trim() == "`" || rem.trim() == "``") {
                            return Triple(false, "", "")
                        }
                    }
                    return Triple(true, norm.substring(0, fe), norm.substring(fe))
                }
                return Triple(false, "", "")
            }
            "ds_native_calls" -> {
                if ("end" !in tail) return Triple(false, "", "")
                val m = Regex("<[|｜]\\s*tool[\\s_▁]*calls[\\s_▁]*end\\s*[|｜]>").find(buf.lowercase())
                return if (m != null) Triple(true, buf.substring(0, m.range.last + 1), buf.substring(m.range.last + 1))
                else Triple(false, "", "")
            }
            "ds_native_single" -> {
                if ("end" !in tail) return Triple(false, "", "")
                val m = Regex("<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*end\\s*[|｜]>").find(buf.lowercase())
                return if (m != null) Triple(true, buf.substring(0, m.range.last + 1), buf.substring(m.range.last + 1))
                else Triple(false, "", "")
            }
            "qwen_function" -> {
                if ("</" !in tail) return Triple(false, "", "")
                val m = Regex("</function\\s*>").find(buf.lowercase())
                return if (m != null) Triple(true, buf.substring(0, m.range.last + 1), buf.substring(m.range.last + 1))
                else Triple(false, "", "")
            }
            "bare_invoke" -> {
                if ("</" !in tail && "/>" !in tail) return Triple(false, "", "")
                val norm = ToolParser.normalizeToolTags(buf)
                val mSelf = Regex("^(?:```[a-zA-Z]*\\s*)?<invoke\\s+[^>]*/>", RegexOption.IGNORE_CASE).find(norm)
                if (mSelf != null) {
                    return Triple(true, norm.substring(0, mSelf.range.last + 1), norm.substring(mSelf.range.last + 1))
                }
                val spans = ToolParser.scanXmlEnvelopeSpans(norm, listOf("invoke"))
                if (spans.isNotEmpty() && spans[0].isClosed) {
                    val fe = spans[0].fullEnd
                    return Triple(true, norm.substring(0, fe), norm.substring(fe))
                }
                return Triple(false, "", "")
            }
            "fenced_json" -> {
                if ("```" !in tail) return Triple(false, "", "")
                val mOpen = Regex("^```[a-zA-Z0-9_\\-]*\\s*").find(buf)
                val startSearch = mOpen?.let { it.range.last + 1 } ?: 3
                val sub = buf.substring(startSearch)
                val bracePos = listOf(sub.indexOf('{'), sub.indexOf('[')).filter { it != -1 }.minOrNull() ?: -1
                if (bracePos != -1) {
                    val absStart = startSearch + bracePos
                    val endIdxJson = ToolParser.findBalancedJsonSpan(buf, absStart)
                    if (endIdxJson != -1) {
                        val parsedOk = try {
                            val slice = buf.substring(absStart, endIdxJson)
                            if (slice.startsWith("{")) JSONObject(slice) else JSONArray(slice)
                            true
                        } catch (_: Exception) {
                            false
                        }
                        if (parsedOk) {
                            val mClose = Regex("^\\s*```").find(buf.substring(endIdxJson))
                            if (mClose != null) {
                                val finalEnd = endIdxJson + mClose.range.last + 1
                                return Triple(true, buf.substring(0, finalEnd), buf.substring(finalEnd))
                            }
                            return Triple(false, "", "")
                        }
                    }
                    val mLineClose = Regex("(?:\\r?\\n|^)```(?:\\s|$)").find(sub.substring(bracePos))
                    if (mLineClose != null) {
                        val candidate = sub.substring(bracePos, bracePos + mLineClose.range.first)
                        if (ToolParser.repairAndParseJson(candidate, allowIncomplete = false) != null) {
                            val finalEnd = startSearch + bracePos + mLineClose.range.last + 1
                            return Triple(true, buf.substring(0, finalEnd), buf.substring(finalEnd))
                        }
                    }
                }
                return Triple(false, "", "")
            }
            "raw_json", "mistral" -> {
                if ("}" !in tail && "]" !in tail) return Triple(false, "", "")
                val objs = ToolParser.findJsonObjects(buf, allowIncomplete = false)
                if (objs.isNotEmpty()) {
                    val firstBrace = listOf(buf.indexOf('{'), buf.indexOf('[')).filter { it != -1 }.minOrNull() ?: -1
                    if (firstBrace != -1) {
                        val endIdx = ToolParser.findBalancedJsonSpan(buf, firstBrace)
                        if (endIdx != -1) {
                            return Triple(true, buf.substring(0, endIdx), buf.substring(endIdx))
                        }
                    }
                }
                return Triple(false, "", "")
            }
        }
        return Triple(false, "", "")
    }

    fun finalize(upstreamFinishReason: String? = null): List<AgentEvent> {
        if (finalized) return emptyList()
        finalized = true
        if (upstreamFinishReason != null) this.upstreamFinishReason = upstreamFinishReason

        val events = ArrayList<AgentEvent>()
        val truncatedByLength = this.upstreamFinishReason.orEmpty().lowercase() == "length"

        if (inThink) {
            val remBuf = textBuf
            textBuf = ""
            inThink = false
            val escMatch = if (hasTools) IN_THINK_TOOL_ESCAPE_RE.find(remBuf) else null
            if (escMatch != null) {
                val thinkPart = remBuf.substring(0, escMatch.range.first).trim()
                if (thinkPart.isNotEmpty()) events.add(AgentEvent.Reasoning(thinkPart))
                textBuf = remBuf.substring(escMatch.range.first)
            } else {
                val remThink = Regex("</(?:think|reasoning|thought|[|｜]thought[|｜])>", RegexOption.IGNORE_CASE).replace(remBuf, "").trim()
                if (remThink.isNotEmpty()) events.add(AgentEvent.Reasoning(remThink))
            }
        }

        val leftover = when {
            inToolBuffer -> (toolBuf + textBuf).also {
                toolBuf = ""
                textBuf = ""
                inToolBuffer = false
            }
            textBuf.isNotEmpty() -> textBuf.also { textBuf = "" }
            else -> ""
        }

        if (leftover.isNotEmpty()) {
            if (hasTools) {
                val parsed = ToolParser.parseXmlToolCalls(
                    text = leftover,
                    tools = tools,
                    allowIncomplete = true,
                    truncatedByLength = truncatedByLength,
                    toolChoice = toolChoice,
                )
                if (parsed.toolCalls.isNotEmpty()) {
                    if (parsed.cleanText.isNotEmpty()) emitText(parsed.cleanText, events)
                    collectedToolCalls.addAll(parsed.toolCalls)
                } else {
                    val cleaned = if (toolEnvelope != "fenced_json" && toolEnvelope != "raw_json") {
                        ToolParser.stripAllToolTags(leftover)
                    } else leftover
                    if (cleaned.isNotEmpty() && !(truncatedByLength && "<invoke" in leftover.lowercase())) {
                        emitText(cleaned, events)
                    }
                }
            } else {
                emitText(leftover, events)
            }
        }

        if (postToolBuf.isNotEmpty()) {
            if (hasTools && collectedToolCalls.isNotEmpty()) {
                val extra = ToolParser.parseXmlToolCalls(
                    text = postToolBuf,
                    tools = tools,
                    allowIncomplete = true,
                    truncatedByLength = truncatedByLength,
                    toolChoice = toolChoice,
                )
                if (extra.toolCalls.isNotEmpty()) {
                    collectedToolCalls.addAll(extra.toolCalls)
                }
            } else if (collectedToolCalls.isEmpty()) {
                emitText(ToolParser.stripAllToolTags(postToolBuf), events)
            }
            postToolBuf = ""
        }

        if (nativeCalls.isNotEmpty()) {
            val nativeList = ArrayList<ToolCall>()
            for (idx in nativeCalls.keys.sorted()) {
                val entry = nativeCalls[idx]!!
                if (entry.name.isNotEmpty() || entry.arguments.isNotEmpty()) {
                    nativeList.add(
                        ToolCall(
                            id = entry.id ?: ToolParser.generateCallId(),
                            type = entry.type.ifEmpty { "function" },
                            function = FunctionCall(
                                name = entry.name,
                                arguments = entry.arguments.ifEmpty { "{}" },
                            ),
                        ),
                    )
                }
            }
            if (nativeList.isNotEmpty()) {
                collectedToolCalls.addAll(ToolParser.normalizeToolCallsWithSchema(nativeList, tools))
            }
        }

        when {
            collectedToolCalls.isNotEmpty() -> {
                events.add(AgentEvent.ToolCalls(collectedToolCalls.toList()))
                events.add(AgentEvent.Finish("tool_calls"))
            }
            this.upstreamFinishReason in setOf("length", "content_filter") -> {
                events.add(AgentEvent.Finish(this.upstreamFinishReason!!))
            }
            else -> events.add(AgentEvent.Finish("stop"))
        }

        return events
    }
}
