package com.ds2api.toolproxy.core

import org.json.JSONArray
import org.json.JSONObject

object ContextManager {

    private val RE_CJK = Regex("[\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff\\u3040-\\u30ff\\uac00-\\ud7af]")
    private val RE_TOOL_RESPONSE = Regex("(<tool_response\\b[^>]*>)([\\s\\S]*?)(</tool_response>)", RegexOption.IGNORE_CASE)
    private val RE_TOOLS_BLOCK = Regex("(<tools>\\s*)([\\s\\S]*?)(\\s*</tools>)", RegexOption.IGNORE_CASE)
    private val RE_DATA_URI_B64 = Regex("data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=\\s]{1024,}", RegexOption.IGNORE_CASE)
    private val RE_INVOKE_NAME = Regex("<invoke\\s+name=\"([^\"]+)\"")
    private val RE_RESP_NAME = Regex("<tool_response\\s+name=\"([^\"]+)\"")
    private val RE_CONT_LEADIN = Regex(
        "^(?:(?:好的|当然|继续|接着上文|Sure|Certainly|Continuing|Here is the continuation)[，,：:\\s]*\\n*)",
        RegexOption.IGNORE_CASE,
    )

    fun stripOversizedBase64(text: String): String {
        if (text.isEmpty() || ";base64," !in text.lowercase()) return text
        return RE_DATA_URI_B64.replace(text) { m ->
            "[Base64 payload omitted (${m.value.length} chars)]"
        }
    }

    fun estimateTokens(text: Any?): Int {
        if (text == null || text === JSONObject.NULL) return 0
        val s = text as? String ?: text.toString()
        if (s.isEmpty()) return 0
        val totalLen = s.length
        val cjkCount = if (totalLen > 200_000) {
            val sample = s.take(50_000) + s.takeLast(50_000)
            val ratio = RE_CJK.findAll(sample).count().toDouble() / maxOf(1, sample.length)
            (totalLen * ratio).toInt()
        } else {
            RE_CJK.findAll(s).count()
        }
        val otherCount = totalLen - cjkCount
        return maxOf(1, (cjkCount * 0.85 + otherCount * 0.31).toInt() + 1)
    }

    fun estimateMessagesTokens(messages: List<JSONObject>): Int {
        var total = 16
        for (m in messages) {
            total += 8 + estimateTokens(m.optString("content", ""))
            if (m.has("reasoning_content") && !m.isNull("reasoning_content")) {
                total += estimateTokens(m.optString("reasoning_content", ""))
            }
        }
        return total
    }

    fun estimatePayloadBytes(messages: List<JSONObject>): Int {
        val arr = JSONArray()
        messages.forEach { arr.put(it) }
        return arr.toString().toByteArray(Charsets.UTF_8).size
    }

    private fun truncateHeadTail(text: String, maxChars: Int, label: String = "内容"): String {
        if (text.length <= maxChars) return text
        if (maxChars < 320) {
            val keep = maxOf(48, maxChars - 20)
            return text.take(keep) + "...[truncated]"
        }
        var headLen = (maxChars * 0.62).toInt()
        var tailLen = maxChars - headLen - 80
        if (tailLen < 100) {
            tailLen = 100
            headLen = maxOf(100, maxChars - tailLen - 80)
        }
        val omitted = maxOf(0, text.length - headLen - tailLen)
        return buildString {
            append(text.take(headLen))
            append("\n\n... [代理长上下文保护：已折叠中间 ")
            append(omitted)
            append(" 字符")
            append(label)
            append("，保留首尾关键片段] ...\n\n")
            append(text.takeLast(tailLen))
        }
    }

    private fun compactToolResponsesInContent(content: String, maxBlockChars: Int): String {
        if ("<tool_response" !in content.lowercase() || content.length <= maxBlockChars) return content
        return RE_TOOL_RESPONSE.replace(content) { m ->
            val openTag = m.groupValues[1]
            val body = m.groupValues[2]
            val closeTag = m.groupValues[3]
            if (body.length <= maxBlockChars) {
                m.value
            } else {
                val compacted = truncateHeadTail(body.trim(), maxBlockChars, label = "工具输出")
                "$openTag\n$compacted\n$closeTag"
            }
        }
    }

    private fun summarizeDroppedMessages(dropped: List<JSONObject>, maxSummaryChars: Int = 3200): String {
        val lines = ArrayList<String>()
        val header = "[Earlier Conversation Summary (auto-compacted by proxy to fit upstream context window)]"
        lines.add(header)
        var budget = maxSummaryChars - header.length - 64

        for ((idx, msg) in dropped.withIndex()) {
            val role = msg.optString("role", "unknown")
            val raw = msg.optString("content", "").trim()
            if (raw.isEmpty()) continue
            val toolNames = RE_INVOKE_NAME.findAll(raw).map { it.groupValues[1] }.take(8).toList()
            val respNames = RE_RESP_NAME.findAll(raw).map { it.groupValues[1] }.take(6).toList()
            val snippet = when {
                toolNames.isNotEmpty() -> "Called tools: ${toolNames.joinToString(", ")}"
                respNames.isNotEmpty() -> {
                    val preview = raw.lines().drop(1).take(3).map { it.trim() }.filter { it.isNotEmpty() }.joinToString(" ").take(140)
                    "Tool outputs (${respNames.joinToString(", ")}): $preview"
                }
                else -> Regex("\\s+").replace(raw, " ").take(180)
            }
            val entry = "- Turn ${idx + 1} ($role): $snippet"
            if (budget - entry.length - 1 < 0) {
                lines.add("- ... (${dropped.size - idx} more earlier turns omitted)")
                break
            }
            lines.add(entry)
            budget -= entry.length + 1
        }
        return lines.joinToString("\n")
    }

    private fun slimSchemaJson(value: Any?, aggressive: Boolean, depth: Int = 0): Any? {
        return when (value) {
            is JSONObject -> {
                val out = JSONObject()
                val dropKeys = if (aggressive) {
                    setOf("\$schema", "\$id", "\$comment", "title", "examples", "default", "additionalProperties")
                } else {
                    setOf("\$schema", "\$id", "\$comment", "title", "examples")
                }
                val keys = value.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    if (k in dropKeys) continue
                    val v = value.get(k)
                    if (k == "description" && v is String) {
                        if (aggressive && depth >= 2) continue
                        val lim = if (aggressive) 60 else 140
                        out.put(k, if (v.length > lim) v.take(lim) + "..." else v)
                    } else {
                        out.put(k, slimSchemaJson(v, aggressive, depth + 1) ?: JSONObject.NULL)
                    }
                }
                out
            }
            is JSONArray -> {
                val arr = JSONArray()
                for (i in 0 until value.length()) {
                    arr.put(slimSchemaJson(value.get(i), aggressive, depth + 1) ?: JSONObject.NULL)
                }
                arr
            }
            else -> value
        }
    }

    private fun parseToolJsonObjects(toolsInner: String): List<JSONObject> {
        val objs = ArrayList<JSONObject>()
        var idx = 0
        val n = toolsInner.length
        while (idx < n) {
            val start = toolsInner.indexOf('{', idx)
            if (start == -1) break
            val end = ToolParser.findBalancedJsonSpan(toolsInner, start)
            if (end == -1) break
            try {
                objs.add(JSONObject(toolsInner.substring(start, end)))
            } catch (_: Exception) {
            }
            idx = end
        }
        return objs
    }

    private fun compactToolsBlockInSystem(sysContent: String, aggressive: Boolean): String {
        val m = RE_TOOLS_BLOCK.find(sysContent) ?: return sysContent
        val inner = m.groupValues[2]
        val objs = parseToolJsonObjects(inner)
        if (objs.isEmpty()) return sysContent

        val slimLines = ArrayList<String>(objs.size)
        for (obj in objs) {
            val slimmed = JSONObject(obj.toString())
            if (slimmed.has("description") && !slimmed.isNull("description")) {
                val desc = Regex("\\s+").replace(slimmed.optString("description", ""), " ").trim()
                val lim = if (aggressive) 70 else 160
                slimmed.put("description", if (desc.length > lim) desc.take(lim) + "..." else desc)
            }
            val params = slimmed.optJSONObject("parameters")
            if (params != null) {
                slimmed.put("parameters", slimSchemaJson(params, aggressive, depth = 1))
            }
            slimLines.add(slimmed.toString())
        }
        val newInner = slimLines.joinToString("\n")
        if (newInner.length >= inner.length) return sysContent
        val innerGroup = m.groups[2] ?: return sysContent
        return sysContent.substring(0, innerGroup.range.first) + newInner + sysContent.substring(innerGroup.range.last + 1)
    }

    private fun compactSystemPrompt(sysContent: String, maxSysTokens: Int, aggressive: Boolean): String {
        if (estimateTokens(sysContent) <= maxSysTokens) return sysContent

        var cur = compactToolsBlockInSystem(sysContent, aggressive = false)
        if (estimateTokens(cur) <= maxSysTokens) return cur

        if (aggressive) {
            cur = compactToolsBlockInSystem(cur, aggressive = true)
            if (estimateTokens(cur) <= maxSysTokens) return cur
        }

        var markerIdx = cur.indexOf("You have access to the following tools:")
        if (markerIdx == -1) markerIdx = cur.indexOf("<tools>")

        if (markerIdx > 400) {
            val prosePart = cur.substring(0, markerIdx)
            val toolsAndRules = cur.substring(markerIdx)
            val toolsTokens = estimateTokens(toolsAndRules)
            val proseBudgetTokens = maxOf(256, maxSysTokens - toolsTokens - 64)
            val proseBudgetChars = maxOf(500, (proseBudgetTokens * 2.1).toInt())
            if (prosePart.length > proseBudgetChars) {
                cur = truncateHeadTail(prosePart.trim(), proseBudgetChars, label = "系统提示词") + "\n\n" + toolsAndRules
                if (estimateTokens(cur) <= maxSysTokens) return cur
            }
        } else if (markerIdx == -1) {
            val targetChars = maxOf(600, (maxSysTokens * 2.1).toInt())
            if (cur.length > targetChars) {
                return truncateHeadTail(cur, targetChars, label = "系统提示词")
            }
        }
        return cur
    }

    private fun foldMiddleTurns(
        compacted: List<JSONObject>,
        bodyStart: Int,
        keepRecent: Int,
    ): Pair<MutableList<JSONObject>, Boolean> {
        val n = compacted.size
        val recentStart = maxOf(bodyStart, n - maxOf(1, keepRecent))
        if (recentStart <= bodyStart) return compacted.toMutableList() to false
        val keepFirstGoal = if (keepRecent >= 2 && bodyStart < recentStart - 1 && compacted[bodyStart].optString("role") == "user") {
            bodyStart + 1
        } else {
            bodyStart
        }
        if (recentStart <= keepFirstGoal) return compacted.toMutableList() to false

        val middle = compacted.subList(keepFirstGoal, recentStart)
        val summaryText = summarizeDroppedMessages(middle)
        val merged = ArrayList<JSONObject>()
        merged.addAll(compacted.subList(0, keepFirstGoal))
        if (merged.isNotEmpty() && merged.last().optString("role") == "user") {
            val prev = merged.last().optString("content", "")
            merged[merged.lastIndex] = JSONObject().put("role", "user").put("content", "$prev\n\n$summaryText")
        } else {
            merged.add(JSONObject().put("role", "user").put("content", summaryText))
        }
        for (tm in compacted.subList(recentStart, compacted.size)) {
            if (merged.isNotEmpty() && merged.last().optString("role") == tm.optString("role")) {
                val prev = merged.last().optString("content", "")
                val curr = tm.optString("content", "")
                merged[merged.lastIndex] = JSONObject().put("role", tm.optString("role")).put("content", "$prev\n\n$curr")
            } else {
                merged.add(tm)
            }
        }
        return merged to true
    }

    fun compactMessagesForContext(
        messages: List<JSONObject>,
        maxInputTokens: Int,
        preserveRecent: Int = 6,
        maxPayloadBytes: Int? = null,
        forceShrink: Boolean = false,
    ): Pair<List<JSONObject>, Boolean> {
        if (messages.isEmpty() || (maxInputTokens <= 0 && (maxPayloadBytes == null || maxPayloadBytes <= 0))) {
            return messages to false
        }

        fun fits(msgs: List<JSONObject>): Boolean {
            if (maxInputTokens > 0 && estimateMessagesTokens(msgs) > maxInputTokens) return false
            if (maxPayloadBytes != null && maxPayloadBytes > 0 && estimatePayloadBytes(msgs) > maxPayloadBytes) return false
            return true
        }

        if (!forceShrink && fits(messages)) return messages to false

        var compacted = messages.map { JSONObject(it.toString()) }.toMutableList()
        var changed = false

        // Stage 0: Strip oversized inline base64 data URIs
        for (m in compacted) {
            val c = m.optString("content", "")
            if (c.isNotEmpty()) {
                val cleaned = stripOversizedBase64(c)
                if (cleaned != c) {
                    m.put("content", cleaned)
                    changed = true
                }
            }
        }
        if (!forceShrink && fits(compacted)) return compacted to changed

        val hasSys = compacted.isNotEmpty() && compacted[0].optString("role") == "system"
        val bodyStart = if (hasSys) 1 else 0
        val recentStart = maxOf(bodyStart, compacted.size - maxOf(2, preserveRecent))

        // Stage 1: Compact verbose <tool_response> blocks in older messages
        for (maxChars in listOf(4000, 1600, 700)) {
            if (fits(compacted)) return compacted to changed
            for (i in bodyStart until recentStart) {
                val c = compacted[i].optString("content", "")
                val newC = compactToolResponsesInContent(c, maxChars)
                if (newC != c) {
                    compacted[i].put("content", newC)
                    changed = true
                }
            }
        }

        // Stage 2: Compact very long plain older messages
        if (!fits(compacted)) {
            for (i in bodyStart until recentStart) {
                val c = compacted[i].optString("content", "")
                val limit = if (i == bodyStart) 4000 else 1800
                if (c.length > limit) {
                    compacted[i].put("content", truncateHeadTail(c, limit, label = "历史消息"))
                    changed = true
                }
            }
        }

        // Stage 3: Fold oldest middle turns
        if (!fits(compacted)) {
            val (folded, didFold) = foldMiddleTurns(compacted, bodyStart, maxOf(2, preserveRecent))
            if (didFold) {
                compacted = folded
                changed = true
            }
        }

        // Stage 3.5: Compact huge <tool_response> blocks inside RECENT turns too
        if (!fits(compacted)) {
            for (maxChars in listOf(6000, 2400, 1000)) {
                if (fits(compacted)) break
                for (i in bodyStart until maxOf(bodyStart, compacted.size - 1)) {
                    val c = compacted[i].optString("content", "")
                    val newC = compactToolResponsesInContent(c, maxChars)
                    if (newC != c) {
                        compacted[i].put("content", newC)
                        changed = true
                    }
                }
            }
            for (maxChars in listOf(12000, 4000, 1500, 600)) {
                if (fits(compacted)) break
                if (compacted.size > bodyStart) {
                    val lastIdx = compacted.lastIndex
                    val c = compacted[lastIdx].optString("content", "")
                    val newC = compactToolResponsesInContent(c, maxChars)
                    if (newC != c) {
                        compacted[lastIdx].put("content", newC)
                        changed = true
                    }
                }
            }
        }

        // Stage 4A: Narrow recent window progressively (4 -> 2)
        for (keepR in listOf(4, 2)) {
            if (fits(compacted)) break
            if (compacted.size - bodyStart > keepR + 1) {
                val (folded, didFold) = foldMiddleTurns(compacted, bodyStart, keepR)
                if (didFold) {
                    compacted = folded
                    changed = true
                }
            }
        }

        // Stage 4B: Slim <tools> schema and trim verbose non-tool system prose
        if (!fits(compacted) && hasSys) {
            val effTokCap = if (maxInputTokens > 0) maxInputTokens else maxOf(2048, (maxPayloadBytes ?: 200_000) / 3)
            val oldSys = compacted[0].optString("content", "")
            val newSys = compactSystemPrompt(oldSys, maxOf(800, (effTokCap * 0.40).toInt()), aggressive = false)
            if (newSys != oldSys) {
                compacted[0].put("content", newSys)
                changed = true
            }
            if (!fits(compacted)) {
                val curSys = compacted[0].optString("content", "")
                val newSys2 = compactSystemPrompt(curSys, maxOf(600, (effTokCap * 0.30).toInt()), aggressive = true)
                if (newSys2 != curSys) {
                    compacted[0].put("content", newSys2)
                    changed = true
                }
            }
        }

        // Stage 4C: Guaranteed hard-budget proportional trim across non-system messages
        for (pass in 0 until 3) {
            if (fits(compacted)) break
            if (compacted.size <= bodyStart) break

            val sysTokens = if (hasSys) estimateTokens(compacted[0].optString("content", "")) else 0
            val sysBytes = if (hasSys) compacted[0].optString("content", "").toByteArray(Charsets.UTF_8).size else 0

            var tokenRatio = 1.0
            if (maxInputTokens > 0) {
                val currTok = estimateMessagesTokens(compacted)
                if (currTok > maxInputTokens) {
                    val availTok = maxOf(256, maxInputTokens - sysTokens - 96)
                    val nonSysTok = maxOf(1, currTok - sysTokens)
                    tokenRatio = minOf(tokenRatio, maxOf(0.08, (availTok.toDouble() / nonSysTok) * 0.88))
                }
            }

            var byteRatio = 1.0
            if (maxPayloadBytes != null && maxPayloadBytes > 0) {
                val currBytes = estimatePayloadBytes(compacted)
                if (currBytes > maxPayloadBytes) {
                    val availBytes = maxOf(512, maxPayloadBytes - sysBytes - 512)
                    val nonSysBytes = maxOf(1, currBytes - sysBytes)
                    byteRatio = minOf(byteRatio, maxOf(0.08, (availBytes.toDouble() / nonSysBytes) * 0.88))
                }
            }

            var shrinkRatio = minOf(tokenRatio, byteRatio)
            if (shrinkRatio >= 0.99) shrinkRatio = 0.75

            var anyTrimmed = false
            for (idx in bodyStart until compacted.size) {
                val c = compacted[idx].optString("content", "")
                if (c.length <= 200) continue
                val weight = if (idx == compacted.lastIndex) 1.15 else 0.85
                val targetLen = maxOf(200, (c.length * shrinkRatio * weight).toInt())
                if (targetLen < c.length) {
                    compacted[idx].put("content", truncateHeadTail(c, targetLen, label = "超长文本"))
                    changed = true
                    anyTrimmed = true
                }
            }

            if (!anyTrimmed && hasSys && !fits(compacted)) {
                val sc = compacted[0].optString("content", "")
                if (sc.length > 1200) {
                    compacted[0].put("content", truncateHeadTail(sc, maxOf(800, (sc.length * 0.65).toInt()), label = "系统提示词"))
                    changed = true
                    anyTrimmed = true
                }
            }

            if (!anyTrimmed) break
        }

        // Stage 4D: Guaranteed monotonic progress when forceShrink=true
        if (forceShrink && !changed) {
            var bestIdx = -1
            var bestLen = 0
            for (i in bodyStart until compacted.size) {
                val cLen = compacted[i].optString("content", "").length
                if (cLen > bestLen) {
                    bestLen = cLen
                    bestIdx = i
                }
            }
            if (bestIdx != -1 && bestLen > 240) {
                val c = compacted[bestIdx].optString("content", "")
                compacted[bestIdx].put("content", truncateHeadTail(c, maxOf(200, (bestLen * 0.55).toInt()), label = "上下文"))
                changed = true
            } else if (hasSys) {
                val sc = compacted[0].optString("content", "")
                if (sc.length > 800) {
                    compacted[0].put("content", truncateHeadTail(sc, maxOf(600, (sc.length * 0.60).toInt()), label = "系统提示词"))
                    changed = true
                }
            }
        }

        return compacted to changed
    }

    fun dedupContinuationPrefix(accumulated: String, continuation: String, maxCheck: Int = 300): String {
        if (accumulated.isEmpty() || continuation.isEmpty()) return continuation
        val cleaned = RE_CONT_LEADIN.replaceFirst(continuation, "").ifEmpty { continuation }
        val tail = accumulated.takeLast(maxCheck)
        val headLimit = minOf(tail.length, cleaned.length, maxCheck)
        for (overlap in headLimit downTo 6) {
            if (tail.endsWith(cleaned.substring(0, overlap))) {
                return cleaned.substring(overlap)
            }
        }
        val stripped = cleaned.trimStart()
        if (stripped != cleaned) {
            val headLimit2 = minOf(tail.length, stripped.length, maxCheck)
            for (overlap in headLimit2 downTo 6) {
                if (tail.endsWith(stripped.substring(0, overlap))) {
                    return stripped.substring(overlap)
                }
            }
        }
        return cleaned
    }
}
