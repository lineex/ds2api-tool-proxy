package com.ds2api.toolproxy.core

import org.json.JSONObject

object ContextManager {

    private val RE_CJK = Regex("[\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff\\u3040-\\u30ff\\uac00-\\ud7af]")
    private val RE_TOOL_RESPONSE = Regex("(<tool_response\\b[^>]*>)([\\s\\S]*?)(</tool_response>)", RegexOption.IGNORE_CASE)
    private val RE_INVOKE_NAME = Regex("<invoke\\s+name=\"([^\"]+)\"")
    private val RE_RESP_NAME = Regex("<tool_response\\s+name=\"([^\"]+)\"")
    private val RE_CONT_LEADIN = Regex(
        "^(?:(?:好的|当然|继续|接着上文|Sure|Certainly|Continuing|Here is the continuation)[，,：:\\s]*\\n*)",
        RegexOption.IGNORE_CASE,
    )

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

    private fun truncateHeadTail(text: String, maxChars: Int, label: String = "内容"): String {
        if (text.length <= maxChars) return text
        if (maxChars < 400) return text.take(maxChars) + "...[truncated]"
        var headLen = (maxChars * 0.62).toInt()
        var tailLen = maxChars - headLen - 80
        if (tailLen < 120) {
            tailLen = 120
            headLen = maxOf(120, maxChars - tailLen - 80)
        }
        val omitted = text.length - headLen - tailLen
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

    private fun summarizeDroppedMessages(dropped: List<JSONObject>, maxSummaryChars: Int = 4000): String {
        val lines = ArrayList<String>()
        val header = "[Earlier Conversation Summary (auto-compacted by proxy to fit long-context window)]"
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
                    val preview = raw.lines().drop(1).take(3).map { it.trim() }.filter { it.isNotEmpty() }.joinToString(" ").take(160)
                    "Tool outputs (${respNames.joinToString(", ")}): $preview"
                }
                else -> Regex("\\s+").replace(raw, " ").take(220)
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

    fun compactMessagesForContext(
        messages: List<JSONObject>,
        maxInputTokens: Int,
        preserveRecent: Int = 6,
    ): Pair<List<JSONObject>, Boolean> {
        if (messages.isEmpty() || maxInputTokens <= 0) return messages to false
        if (estimateMessagesTokens(messages) <= maxInputTokens) return messages to false

        var compacted = messages.map { JSONObject(it.toString()) }.toMutableList()
        var changed = false

        val hasSys = compacted.isNotEmpty() && compacted[0].optString("role") == "system"
        val bodyStart = if (hasSys) 1 else 0
        val recentStart = maxOf(bodyStart, compacted.size - maxOf(2, preserveRecent))

        // Stage 1: Compact verbose <tool_response> blocks in older messages
        for (maxChars in listOf(4000, 1600, 700)) {
            if (estimateMessagesTokens(compacted) <= maxInputTokens) return compacted to changed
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
        if (estimateMessagesTokens(compacted) > maxInputTokens) {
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
        if (estimateMessagesTokens(compacted) > maxInputTokens && recentStart > bodyStart + 1) {
            val keepFirstGoal = if (compacted[bodyStart].optString("role") == "user") bodyStart + 1 else bodyStart
            if (recentStart > keepFirstGoal) {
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
                compacted = merged
                changed = true
            }
        }

        // Stage 4: Emergency trim on huge messages
        if (estimateMessagesTokens(compacted) > maxInputTokens) {
            val sysToks = if (hasSys) estimateTokens(compacted[0].optString("content", "")) else 0
            val avail = maxOf(1024, maxInputTokens - sysToks - 256)
            val nonSysCount = maxOf(1, compacted.size - bodyStart)
            val perMsgChars = maxOf(1200, ((avail.toDouble() / nonSysCount) * 2.2).toInt())
            for (i in bodyStart until compacted.size) {
                val c = compacted[i].optString("content", "")
                if (c.length > perMsgChars) {
                    compacted[i].put("content", truncateHeadTail(c, perMsgChars, label = "超长文本"))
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
