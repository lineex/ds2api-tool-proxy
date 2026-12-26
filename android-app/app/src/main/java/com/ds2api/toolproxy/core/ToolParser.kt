package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.FunctionCall
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID
import kotlin.math.max
import kotlin.math.min

data class EnvelopeSpan(
    val fullStart: Int,
    val innerStart: Int,
    val innerEnd: Int,
    val fullEnd: Int,
    val isClosed: Boolean,
)

data class ParsedToolResult(
    val cleanText: String,
    val toolCalls: List<ToolCall>,
)

object ToolParser {

    fun generateCallId(): String =
        "call_${UUID.randomUUID().toString().replace("-", "").take(12)}"

    fun extractReasoningAndContent(text: String): Pair<String?, String> {
        if (text.isEmpty()) return null to ""
        val pattern = Regex("<(?:think|reasoning|thought|[|｜]thought[|｜])>([\\s\\S]*?)(?:</(?:think|reasoning|thought|[|｜]thought[|｜])>|$)", RegexOption.IGNORE_CASE)
        val reasoningParts = ArrayList<String>()
        for (m in pattern.findAll(text)) {
            val part = m.groupValues[1].trim()
            if (part.isNotEmpty()) reasoningParts.add(part)
        }
        val cleanText = pattern.replace(text, "").trim()
        val reasoning = if (reasoningParts.isNotEmpty()) reasoningParts.joinToString("\n\n") else null
        return reasoning to cleanText
    }

    fun sanitizeXmlEntities(xmlStr: String): String {
        val re = Regex("&(?!amp;|lt;|gt;|quot;|apos;|#\\d+;|#x[0-9a-fA-F]+;)")
        return re.replace(xmlStr, "&amp;")
    }

    private fun escapeControlCharsInJsonStrings(s: String): String {
        val out = StringBuilder(s.length + 16)
        var inStr = false
        var escaped = false
        for (ch in s) {
            if (escaped) {
                out.append(ch)
                escaped = false
                continue
            }
            if (ch == '\\' && inStr) {
                out.append(ch)
                escaped = true
                continue
            }
            if (ch == '"') {
                inStr = !inStr
                out.append(ch)
                continue
            }
            if (inStr) {
                when (ch) {
                    '\n' -> out.append("\\n")
                    '\r' -> out.append("\\r")
                    '\t' -> out.append("\\t")
                    else -> out.append(ch)
                }
            } else {
                out.append(ch)
            }
        }
        return out.toString()
    }

    private fun stripTrailingCommasJson(s: String): String {
        val out = StringBuilder(s.length)
        var inStr = false
        var escaped = false
        var i = 0
        val n = s.length
        while (i < n) {
            val ch = s[i]
            if (escaped) {
                out.append(ch)
                escaped = false
                i++
                continue
            }
            if (ch == '\\' && inStr) {
                out.append(ch)
                escaped = true
                i++
                continue
            }
            if (ch == '"') {
                inStr = !inStr
                out.append(ch)
                i++
                continue
            }
            if (!inStr && ch == ',') {
                var j = i + 1
                while (j < n && s[j] in " \t\r\n") j++
                if (j < n && (s[j] == '}' || s[j] == ']')) {
                    i++
                    continue
                }
            }
            out.append(ch)
            i++
        }
        return out.toString()
    }

    private fun closeTruncatedJson(sInput: String): String {
        val s = sInput.trimEnd()
        if (s.isEmpty()) return s

        val stack = ArrayDeque<Char>()
        var inStr = false
        var escaped = false
        for (ch in s) {
            if (escaped) {
                escaped = false
                continue
            }
            if (ch == '\\' && inStr) {
                escaped = true
                continue
            }
            if (ch == '"') {
                inStr = !inStr
                continue
            }
            if (!inStr) {
                when (ch) {
                    '{' -> stack.addLast('}')
                    '[' -> stack.addLast(']')
                    '}', ']' -> if (stack.isNotEmpty() && stack.last() == ch) stack.removeLast()
                }
            }
        }

        var repaired = s
        if (escaped && repaired.isNotEmpty()) {
            repaired = repaired.dropLast(1)
        }
        if (inStr) {
            repaired += "\""
        }
        repaired = repaired.trimEnd()
        if (repaired.endsWith(":")) {
            repaired += " null"
        } else if (repaired.endsWith(",")) {
            repaired = repaired.dropLast(1)
        } else {
            val truncKeyRegex = Regex("(?:,|\\{)\\s*\"[^\"]*\"\\s*$")
            val m = truncKeyRegex.find(repaired)
            if (m != null && stack.isNotEmpty() && stack.last() == '}') {
                val prefix = m.value
                repaired = if (prefix.trimStart().startsWith(",")) {
                    repaired.substring(0, m.range.first)
                } else {
                    repaired.substring(0, m.range.first + 1)
                }
            }
        }

        repaired = stripTrailingCommasJson(repaired)
        val sb = StringBuilder(repaired)
        while (stack.isNotEmpty()) {
            sb.append(stack.removeLast())
        }
        return sb.toString()
    }

    private fun tryParseJsonValue(candidate: String): Any? {
        val trimmed = candidate.trim()
        if (trimmed.isEmpty()) return null
        return try {
            when {
                trimmed.startsWith("{") -> JSONObject(trimmed)
                trimmed.startsWith("[") -> JSONArray(trimmed)
                else -> org.json.JSONTokener(trimmed).nextValue()
            }
        } catch (_: Exception) {
            null
        }
    }

    private fun singleQuotePythonDictToJson(s: String): String {
        val out = StringBuilder(s.length)
        var inDouble = false
        var inSingle = false
        var escaped = false
        var i = 0
        while (i < s.length) {
            val ch = s[i]
            if (escaped) {
                out.append(ch)
                escaped = false
                i++
                continue
            }
            if (ch == '\\' && (inDouble || inSingle)) {
                out.append(ch)
                escaped = true
                i++
                continue
            }
            if (ch == '"' && !inSingle) {
                inDouble = !inDouble
                out.append(ch)
                i++
                continue
            }
            if (ch == '\'' && !inDouble) {
                inSingle = !inSingle
                out.append('"')
                i++
                continue
            }
            if (inSingle && ch == '"') {
                out.append("\\\"")
                i++
                continue
            }
            out.append(ch)
            i++
        }
        var res = out.toString()
        res = Regex("\\bTrue\\b").replace(res, "true")
        res = Regex("\\bFalse\\b").replace(res, "false")
        res = Regex("\\bNone\\b").replace(res, "null")
        return res
    }

    fun repairAndParseJson(rawStr: String?, allowIncomplete: Boolean = true): Any? {
        if (rawStr.isNullOrBlank()) return null
        var s = rawStr.trim()

        if (s.startsWith("```")) {
            val fenceRegex = Regex("^```(?:json)?\\s*([\\s\\S]*?)(?:\\s*```)?$", RegexOption.IGNORE_CASE)
            val m = fenceRegex.find(s)
            if (m != null) {
                s = m.groupValues[1].trim()
            }
        }

        tryParseJsonValue(s)?.let { if (it is JSONObject || it is JSONArray) return it }

        val sEscaped = stripTrailingCommasJson(escapeControlCharsInJsonStrings(s))
        tryParseJsonValue(sEscaped)?.let { if (it is JSONObject || it is JSONArray) return it }

        if (s.startsWith("{") || s.startsWith("[")) {
            val pyConverted = stripTrailingCommasJson(singleQuotePythonDictToJson(escapeControlCharsInJsonStrings(s)))
            tryParseJsonValue(pyConverted)?.let { if (it is JSONObject || it is JSONArray) return it }
        }

        if (allowIncomplete && (s.startsWith("{") || s.startsWith("["))) {
            val closed = closeTruncatedJson(sEscaped)
            tryParseJsonValue(closed)?.let { if (it is JSONObject || it is JSONArray) return it }
        }
        return null
    }

    fun parseParameterValue(rawVal: String): Any? {
        val valTrimmed = rawVal.trim()
        if (valTrimmed.isEmpty()) return ""
        when (valTrimmed.lowercase()) {
            "true" -> return true
            "false" -> return false
            "null", "none" -> return JSONObject.NULL
        }
        val first = valTrimmed[0]
        if (first in "\"{[0123456789-") {
            when (first) {
                '{', '[' -> {
                    val parsed = repairAndParseJson(valTrimmed, allowIncomplete = false)
                    if (parsed != null) return parsed
                }
                '"' -> {
                    try {
                        val arr = JSONArray("[$valTrimmed]")
                        if (arr.length() == 1) return arr.get(0)
                    } catch (_: Exception) {
                    }
                }
                else -> {
                    val intVal = valTrimmed.toLongOrNull()
                    if (intVal != null) {
                        return if (intVal in Int.MIN_VALUE..Int.MAX_VALUE) intVal.toInt() else intVal
                    }
                    val dblVal = valTrimmed.toDoubleOrNull()
                    if (dblVal != null && !dblVal.isNaN() && !dblVal.isInfinite()) {
                        return dblVal
                    }
                }
            }
        }
        return rawVal
    }

    fun findBalancedJsonSpan(text: String, startPos: Int): Int {
        if (startPos < 0 || startPos >= text.length) return -1
        val openCh = text[startPos]
        if (openCh != '{' && openCh != '[') return -1
        val stack = ArrayDeque<Char>()
        stack.addLast(if (openCh == '{') '}' else ']')
        var inStr = false
        var escaped = false
        var i = startPos + 1
        while (i < text.length) {
            val ch = text[i]
            if (escaped) {
                escaped = false
                i++
                continue
            }
            if (ch == '\\' && inStr) {
                escaped = true
                i++
                continue
            }
            if (ch == '"') {
                inStr = !inStr
                i++
                continue
            }
            if (!inStr) {
                when (ch) {
                    '{' -> stack.addLast('}')
                    '[' -> stack.addLast(']')
                    '}', ']' -> {
                        if (stack.isNotEmpty() && stack.last() == ch) {
                            stack.removeLast()
                            if (stack.isEmpty()) return i + 1
                        } else {
                            return -1
                        }
                    }
                }
            }
            i++
        }
        return -1
    }

    fun findJsonObjects(text: String, allowIncomplete: Boolean = false): List<Any> {
        val results = ArrayList<Any>()
        var idx = 0
        val length = text.length
        while (idx < length) {
            val nextObj = text.indexOf('{', idx)
            val nextArr = text.indexOf('[', idx)
            val pos = when {
                nextObj == -1 && nextArr == -1 -> break
                nextObj == -1 -> nextArr
                nextArr == -1 -> nextObj
                else -> min(nextObj, nextArr)
            }
            val endPos = findBalancedJsonSpan(text, pos)
            if (endPos != -1) {
                val slice = text.substring(pos, endPos)
                val parsed = tryParseJsonValue(slice) ?: repairAndParseJson(slice, allowIncomplete = false)
                if (parsed is JSONObject || parsed is JSONArray) {
                    results.add(parsed)
                    idx = endPos
                    continue
                }
            }
            idx = pos + 1
        }

        if (results.isEmpty() && allowIncomplete) {
            val nextObj = text.indexOf('{')
            val nextArr = text.indexOf('[')
            val starts = listOf(nextObj, nextArr).filter { it != -1 }
            if (starts.isNotEmpty()) {
                val pos = starts.min()
                val repaired = repairAndParseJson(text.substring(pos), allowIncomplete = true)
                if (repaired != null) results.add(repaired)
            }
        }
        return results
    }

    // ==================== Normalization & Tag Stripping ====================

    fun normalizeToolTags(text: String): String {
        var n = text
        n = Regex("<[|｜]DSML[|｜](?:function_calls?|tool_calls?)>", RegexOption.IGNORE_CASE).replace(n, "<tool_calls>")
        n = Regex("</[|｜]DSML[|｜](?:function_calls?|tool_calls?)>", RegexOption.IGNORE_CASE).replace(n, "</tool_calls>")
        n = Regex("<[|｜]DSML[|｜]invoke", RegexOption.IGNORE_CASE).replace(n, "<invoke")
        n = Regex("</[|｜]DSML[|｜]invoke>", RegexOption.IGNORE_CASE).replace(n, "</invoke>")
        n = Regex("<[|｜]DSML[|｜](?:parameter|param|arg)", RegexOption.IGNORE_CASE).replace(n, "<parameter")
        n = Regex("</[|｜]DSML[|｜](?:parameter|param|arg)>", RegexOption.IGNORE_CASE).replace(n, "</parameter>")

        n = Regex("<(?:antml:)?function_calls?>", RegexOption.IGNORE_CASE).replace(n, "<tool_calls>")
        n = Regex("</(?:antml:)?function_calls?>", RegexOption.IGNORE_CASE).replace(n, "</tool_calls>")
        n = Regex("<minimax:tool_call>", RegexOption.IGNORE_CASE).replace(n, "<tool_calls>")
        n = Regex("</minimax:tool_call>", RegexOption.IGNORE_CASE).replace(n, "</tool_calls>")
        n = Regex("<antml:invoke", RegexOption.IGNORE_CASE).replace(n, "<invoke")
        n = Regex("</antml:invoke>", RegexOption.IGNORE_CASE).replace(n, "</invoke>")
        n = Regex("<antml:parameter", RegexOption.IGNORE_CASE).replace(n, "<parameter")
        n = Regex("</antml:parameter>", RegexOption.IGNORE_CASE).replace(n, "</parameter>")
        return n
    }

    fun scanXmlEnvelopeSpans(text: String, tagNames: List<String>): List<EnvelopeSpan> {
        val spans = ArrayList<EnvelopeSpan>()
        val joined = tagNames.joinToString("|")
        val openPat = Regex("<($joined)\\b[^>]*>", RegexOption.IGNORE_CASE)
        val tagPat = Regex("<(/?)($joined|invoke|parameter|param|arg)\\b([^>]*)>", RegexOption.IGNORE_CASE)

        var pos = 0
        val length = text.length
        while (pos < length) {
            val mOpen = openPat.find(text, pos) ?: break
            val tagUsed = mOpen.groupValues[1].lowercase()
            val fullStart = mOpen.range.first
            val innerStart = mOpen.range.last + 1

            if (mOpen.value.trimEnd().endsWith("/>")) {
                spans.add(EnvelopeSpan(fullStart, innerStart, innerStart, innerStart, true))
                pos = innerStart
                continue
            }

            var depth = 1
            var inParam = false
            var foundClose = false
            val afterParamRegex = Regex("^<(?:parameter|param|arg|/invoke|/${Regex.escape(tagUsed)}|invoke)\\b", RegexOption.IGNORE_CASE)

            for (tm in tagPat.findAll(text, innerStart)) {
                val isClose = tm.groupValues[1] == "/"
                val tName = tm.groupValues[2].lowercase()
                val tAttrs = tm.groupValues[3]
                val isSelfClose = tAttrs.trimEnd().endsWith("/")

                if (tName in setOf("parameter", "param", "arg")) {
                    if (!isClose && !isSelfClose) {
                        inParam = true
                    } else if (isClose && inParam) {
                        val after = text.substring(tm.range.last + 1).trimStart()
                        if (after.isEmpty() || afterParamRegex.containsMatchIn(after) || after.startsWith("</")) {
                            inParam = false
                        }
                    }
                    continue
                }

                if (tName == tagUsed) {
                    if (!isClose && !isSelfClose && !inParam) {
                        depth++
                    } else if (isClose) {
                        if (!inParam) {
                            depth--
                            if (depth <= 0) {
                                spans.add(EnvelopeSpan(fullStart, innerStart, tm.range.first, tm.range.last + 1, true))
                                pos = tm.range.last + 1
                                foundClose = true
                                break
                            }
                        } else {
                            val before = text.substring(innerStart, tm.range.first).trimEnd()
                            val after = text.substring(tm.range.last + 1).trimStart()
                            val afterLow = after.lowercase()
                            if (before.lowercase().endsWith("</invoke>") &&
                                (after.isEmpty() || after.startsWith("```") ||
                                    afterLow.startsWith("<tool_response") ||
                                    afterLow.startsWith("<function_response") ||
                                    afterLow.startsWith("<$tagUsed"))
                            ) {
                                spans.add(EnvelopeSpan(fullStart, innerStart, tm.range.first, tm.range.last + 1, true))
                                pos = tm.range.last + 1
                                foundClose = true
                                break
                            }
                        }
                    }
                }
            }

            if (!foundClose) {
                spans.add(EnvelopeSpan(fullStart, innerStart, length, length, false))
                break
            }
        }
        return spans
    }

    fun stripAllToolTags(text: String): String {
        if (text.isEmpty()) return ""
        var clean = normalizeToolTags(text)

        val dsCallsPat = Regex("<[|｜]\\s*tool[\\s_▁]*calls?[\\s_▁]*begin\\s*[|｜]>[\\s\\S]*?(?:<[|｜]\\s*tool[\\s_▁]*calls?[\\s_▁]*end\\s*[|｜]>|$)", RegexOption.IGNORE_CASE)
        val dsCallPat = Regex("<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*begin\\s*[|｜]>[\\s\\S]*?(?:<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*end\\s*[|｜]>|$)", RegexOption.IGNORE_CASE)
        clean = dsCallsPat.replace(clean, "")
        clean = dsCallPat.replace(clean, "")
        clean = Regex("<[|｜]\\s*tool[\\s_▁\\w]*?[|｜]>", RegexOption.IGNORE_CASE).replace(clean, "")

        val preFenceRegex = Regex("```(?:xml|json|tool_call|tool_calls|text)?\\s*$", RegexOption.IGNORE_CASE)
        val sufFenceRegex = Regex("^\\s*```")
        for (tag in listOf("tool_calls", "tool_call")) {
            val spans = scanXmlEnvelopeSpans(clean, listOf(tag))
            if (spans.isNotEmpty()) {
                val pieces = StringBuilder()
                var last = 0
                for (sp in spans) {
                    var prefixSlice = clean.substring(last, sp.fullStart)
                    var suffixStart = sp.fullEnd
                    val mPre = preFenceRegex.find(prefixSlice)
                    if (mPre != null) {
                        prefixSlice = prefixSlice.substring(0, mPre.range.first)
                        if (clean.substring(sp.fullEnd).trimStart().startsWith("```")) {
                            val mSuf = sufFenceRegex.find(clean.substring(sp.fullEnd))
                            if (mSuf != null) {
                                suffixStart = sp.fullEnd + mSuf.range.last + 1
                            }
                        }
                    }
                    pieces.append(prefixSlice)
                    last = suffixStart
                }
                pieces.append(clean.substring(last))
                clean = pieces.toString()
            }
        }

        clean = Regex("```(?:xml|json|text)?\\s*<invoke\\s+[\\s\\S]*?(?:</invoke>|/>)\\s*```", RegexOption.IGNORE_CASE).replace(clean, "")
        clean = Regex("<invoke\\s+[^>]*/>", RegexOption.IGNORE_CASE).replace(clean, "")
        clean = Regex("<invoke\\s+[^>]*name=[\\s\\S]*?(?:</invoke>|$)", RegexOption.IGNORE_CASE).replace(clean, "")

        clean = Regex("<function=[^>]+>[\\s\\S]*?(?:</function>|$)", RegexOption.IGNORE_CASE).replace(clean, "")
        clean = Regex("\\[TOOL_CALLS\\][\\s\\S]*$", RegexOption.IGNORE_CASE).replace(clean, "")

        clean = Regex("<tool_response[^>]*>[\\s\\S]*?(?:</tool_response>|$)", RegexOption.IGNORE_CASE).replace(clean, "")

        clean = Regex("</?(?:tool_calls?|function_calls?|invoke|parameter|param|arg)\\b[^>]*>", RegexOption.IGNORE_CASE).replace(clean, "")
        clean = Regex("</?[|｜]DSML[|｜][^>]*>", RegexOption.IGNORE_CASE).replace(clean, "")
        clean = Regex("^/?tool_calls?>", RegexOption.IGNORE_CASE).replace(clean, "")
        clean = Regex("</?$").replace(clean, "")

        clean = Regex("```(?:xml|json|tool_call|tool_calls|text)?\\s*```", RegexOption.IGNORE_CASE).replace(clean, "")
        return clean.trim()
    }

    // ==================== Schema-Guided Fuzzy Resolution ====================

    private fun buildToolLookup(
        tools: List<Tool>?,
    ): Pair<Map<String, Pair<String, JSONObject>>, Map<String, MutableList<Pair<String, JSONObject>>>> {
        val exactMap = LinkedHashMap<String, Pair<String, JSONObject>>()
        val normMap = LinkedHashMap<String, MutableList<Pair<String, JSONObject>>>()
        if (tools.isNullOrEmpty()) return exactMap to normMap

        for (t in tools) {
            val fn = t.resolvedFunction()
            if (fn.name.isEmpty()) continue
            val params = fn.parameters ?: JSONObject()
            val entry = fn.name to params
            exactMap[fn.name] = entry
            val normKey = Regex("[-_\\s]+").replace(fn.name.lowercase(), "")
            normMap.getOrPut(normKey) { ArrayList() }.add(entry)
        }
        return exactMap to normMap
    }

    fun splitIdentifierTokens(name: String): List<String> {
        val s = Regex("([a-z0-9])([A-Z])").replace(name, "\$1_\$2")
        return Regex("[-_.\\s:]+").split(s).filter { it.isNotEmpty() }.map { it.lowercase() }
    }

    /**
     * Ratcliff/Obershelp sequence similarity matching Python difflib.SequenceMatcher.ratio().
     */
    fun sequenceSimilarity(a: String, b: String): Double {
        if (a == b) return 1.0
        val lenSum = a.length + b.length
        if (lenSum == 0) return 1.0
        val matches = countMatchingChars(a, 0, a.length, b, 0, b.length)
        return (2.0 * matches) / lenSum.toDouble()
    }

    private fun countMatchingChars(a: String, aLow: Int, aHigh: Int, b: String, bLow: Int, bHigh: Int): Int {
        if (aLow >= aHigh || bLow >= bHigh) return 0
        var bestI = aLow
        var bestJ = bLow
        var bestSize = 0
        val j2len = IntArray(bHigh - bLow + 1)
        for (i in aLow until aHigh) {
            val newJ2len = IntArray(bHigh - bLow + 1)
            for (j in bLow until bHigh) {
                if (a[i] == b[j]) {
                    val relJ = j - bLow
                    val k = (if (relJ > 0) j2len[relJ - 1] else 0) + 1
                    newJ2len[relJ] = k
                    if (k > bestSize) {
                        bestSize = k
                        bestI = i - k + 1
                        bestJ = j - k + 1
                    }
                }
            }
            System.arraycopy(newJ2len, 0, j2len, 0, newJ2len.size)
        }
        if (bestSize == 0) return 0
        return bestSize +
            countMatchingChars(a, aLow, bestI, b, bLow, bestJ) +
            countMatchingChars(a, bestI + bestSize, aHigh, b, bestJ + bestSize, bHigh)
    }

    private fun getBestCloseMatch(word: String, candidates: Collection<String>, cutoff: Double): String? {
        var bestKey: String? = null
        var bestScore = cutoff
        for (c in candidates) {
            val score = sequenceSimilarity(word, c)
            if (score >= bestScore) {
                bestScore = score
                bestKey = c
            }
        }
        return bestKey
    }

    private fun resolveToolSchema(
        rawName: String,
        exactMap: Map<String, Pair<String, JSONObject>>,
        normMap: Map<String, List<Pair<String, JSONObject>>>,
    ): Pair<String, JSONObject> {
        var name = rawName.trim()
        if (name.endsWith("()")) name = name.dropLast(2).trim()

        exactMap[name]?.let { return it }

        val stripped = Regex("^(?:functions?|tools?|default_api|call)[.:/]+", RegexOption.IGNORE_CASE).replace(name, "")
        exactMap[stripped]?.let { return it }

        for (entry in exactMap.values) {
            if (entry.first.equals(stripped, ignoreCase = true)) return entry
        }

        val normKey = Regex("[-_\\s]+").replace(stripped.lowercase(), "")
        val normMatches = normMap[normKey].orEmpty()
        if (normMatches.size == 1) return normMatches[0]

        val tokens = splitIdentifierTokens(stripped)
        if (tokens.size >= 2) {
            val revKey = tokens.reversed().joinToString("")
            val revMatches = normMap[revKey].orEmpty()
            if (revMatches.size == 1) return revMatches[0]

            val sortedTokens = tokens.sorted()
            val tokenCandidates = ArrayList<Pair<String, JSONObject>>()
            for (entry in exactMap.values) {
                if (splitIdentifierTokens(entry.first).sorted() == sortedTokens) {
                    tokenCandidates.add(entry)
                }
            }
            if (tokenCandidates.size == 1) return tokenCandidates[0]
        }

        if (exactMap.isNotEmpty()) {
            val lowerToKey = HashMap<String, String>()
            for (k in exactMap.keys) lowerToKey[k.lowercase()] = k
            val close = getBestCloseMatch(stripped.lowercase(), lowerToKey.keys, cutoff = 0.80)
            if (close != null) {
                lowerToKey[close]?.let { exactMap[it] }?.let { return it }
            }
        }

        return (stripped.ifEmpty { name }) to JSONObject()
    }

    private fun extractSchemaType(propSchema: JSONObject?): String? {
        if (propSchema == null) return null
        val tRaw = if (propSchema.has("type") && !propSchema.isNull("type")) propSchema.get("type") else null
        when (tRaw) {
            is String -> return tRaw.lowercase()
            is JSONArray -> {
                val nonNull = (0 until tRaw.length())
                    .map { tRaw.optString(it).lowercase() }
                    .filter { it.isNotEmpty() && it != "null" }
                if (nonNull.size == 1) return nonNull[0]
            }
        }
        for (uk in listOf("anyOf", "oneOf")) {
            val arr = propSchema.optJSONArray(uk) ?: continue
            val types = ArrayList<String>()
            for (i in 0 until arr.length()) {
                val br = arr.optJSONObject(i) ?: continue
                val bt = br.optStringOrNull("type")?.lowercase()
                if (!bt.isNullOrEmpty() && bt != "null") types.add(bt)
            }
            if (types.size == 1) return types[0]
        }
        return null
    }

    private fun snapToEnum(valAny: Any?, propSchema: JSONObject?): Any? {
        if (propSchema == null) return valAny
        val enumArr = propSchema.optJSONArray("enum") ?: return valAny
        if (enumArr.length() == 0) return valAny

        val enumVals = (0 until enumArr.length()).map { enumArr.get(it) }
        for (ev in enumVals) {
            if (ev == valAny) return valAny
        }

        if (valAny is String) {
            val vStrip = valAny.trim()
            val strEnums = enumVals.filterIsInstance<String>()
            for (ev in strEnums) {
                if (ev.equals(vStrip, ignoreCase = true)) return ev
            }
            val vNorm = Regex("[-_\\s]+").replace(vStrip.lowercase(), "")
            val normMatches = strEnums.filter { Regex("[-_\\s]+").replace(it.lowercase(), "") == vNorm }
            if (normMatches.size == 1) return normMatches[0]

            val lowerMap = strEnums.associateBy { it.lowercase() }
            val close = getBestCloseMatch(vStrip.lowercase(), lowerMap.keys, cutoff = 0.82)
            if (close != null) return lowerMap[close] ?: valAny
        }
        return valAny
    }

    private fun coerceValueWithSchema(rawVal: Any?, propSchema: JSONObject?): Any? {
        if (rawVal !is String) return snapToEnum(rawVal, propSchema)

        val targetType = extractSchemaType(propSchema)
        if (targetType == null) return snapToEnum(parseParameterValue(rawVal), propSchema)

        val trimmed = rawVal.trim()
        when (targetType) {
            "string" -> return snapToEnum(rawVal, propSchema)
            "integer" -> {
                if (trimmed.isEmpty()) return 0
                trimmed.toLongOrNull()?.let { l ->
                    val num: Any = if (l in Int.MIN_VALUE..Int.MAX_VALUE) l.toInt() else l
                    return snapToEnum(num, propSchema)
                }
                trimmed.toDoubleOrNull()?.let { d ->
                    return snapToEnum(d.toInt(), propSchema)
                }
                return snapToEnum(rawVal, propSchema)
            }
            "number" -> {
                if (trimmed.isEmpty()) return 0.0
                trimmed.toDoubleOrNull()?.let { d ->
                    val coerced: Any = if (d % 1.0 == 0.0 && "." !in trimmed) d.toLong().let { if (it in Int.MIN_VALUE..Int.MAX_VALUE) it.toInt() else it } else d
                    return snapToEnum(coerced, propSchema)
                }
                return snapToEnum(rawVal, propSchema)
            }
            "boolean" -> {
                return when (trimmed.lowercase()) {
                    "true", "yes", "1", "on" -> true
                    "false", "no", "0", "off" -> false
                    else -> rawVal
                }
            }
            "object", "array" -> {
                val parsed = repairAndParseJson(trimmed, allowIncomplete = true)
                if (parsed != null) return parsed
                if (targetType == "array" && trimmed.isNotEmpty()) {
                    val arr = JSONArray()
                    if ("," in trimmed) {
                        trimmed.split(",").map { it.trim() }.filter { it.isNotEmpty() }.forEach { arr.put(it) }
                    } else {
                        arr.put(trimmed)
                    }
                    return arr
                }
                return rawVal
            }
            else -> return snapToEnum(parseParameterValue(rawVal), propSchema)
        }
    }

    private fun normalizeArgsWithSchema(rawArgs: Map<String, Any?>, schema: JSONObject): JSONObject {
        val props = schema.optJSONObject("properties")
        val out = JSONObject()
        if (props == null || props.length() == 0) {
            for ((k, v) in rawArgs) {
                val coerced = if (v is String) parseParameterValue(v) else v
                out.put(k, coerced ?: JSONObject.NULL)
            }
            return out
        }

        val propNames = ArrayList<String>()
        val normPropMap = LinkedHashMap<String, String>()
        val lowerPropMap = LinkedHashMap<String, String>()
        val pKeys = props.keys()
        while (pKeys.hasNext()) {
            val pk = pKeys.next()
            propNames.add(pk)
            normPropMap.putIfAbsent(Regex("[-_\\s]+").replace(pk.lowercase(), ""), pk)
            lowerPropMap.putIfAbsent(pk.lowercase(), pk)
        }

        val usedTargets = HashSet<String>()
        for ((k, v) in rawArgs) {
            var targetKey = k
            if (!props.has(targetKey)) {
                val nk = Regex("[-_\\s]+").replace(k.lowercase(), "")
                if (normPropMap.containsKey(nk)) {
                    targetKey = normPropMap[nk]!!
                } else {
                    val unusedLowers = lowerPropMap.filterValues { it !in usedTargets && !rawArgs.containsKey(it) }.keys
                    val close = getBestCloseMatch(k.lowercase(), unusedLowers, cutoff = 0.82)
                    if (close != null) {
                        targetKey = lowerPropMap[close]!!
                    }
                }
            }
            usedTargets.add(targetKey)
            val propSchema = props.optJSONObject(targetKey)
            val coerced = coerceValueWithSchema(v, propSchema)
            out.put(targetKey, coerced ?: JSONObject.NULL)
        }
        return out
    }

    private fun jsonObjectToMap(obj: JSONObject): Map<String, Any?> {
        val map = LinkedHashMap<String, Any?>()
        val keys = obj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            map[k] = obj.get(k)
        }
        return map
    }

    // ==================== XML Invoke & Parameter Extraction ====================

    private val XML_ENTITY_MAP = mapOf(
        "lt" to "<",
        "gt" to ">",
        "quot" to "\"",
        "apos" to "'",
        "amp" to "&",
    )
    private val RE_XML_ENTITIES = Regex("&(lt|gt|quot|apos|amp);")

    private fun unwrapParamText(rawVal: String): String {
        val cdataM = Regex("^\\s*<!\\[CDATA\\[([\\s\\S]*?)\\]\\]>\\s*$").find(rawVal)
        if (cdataM != null) return cdataM.groupValues[1]

        if (rawVal == "\n" || rawVal == "\r\n") return rawVal

        var v = rawVal
        if (v.startsWith("\r\n")) v = v.substring(2)
        else if (v.startsWith("\n")) v = v.substring(1)

        if (v.endsWith("\r\n")) v = v.dropLast(2)
        else if (v.endsWith("\n")) v = v.dropLast(1)

        if ('&' in v) {
            v = RE_XML_ENTITIES.replace(v) { m -> XML_ENTITY_MAP[m.groupValues[1]] ?: m.value }
        }
        return v
    }

    private fun extractAttrs(attrStr: String): Map<String, String> {
        val attrs = LinkedHashMap<String, String>()
        val attrPat = Regex("""([a-zA-Z_][\w\-:]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+))""")
        for (m in attrPat.findAll(attrStr)) {
            val key = m.groupValues[1]
            val valStr = m.groups[2]?.value ?: m.groups[3]?.value ?: m.groups[4]?.value ?: ""
            attrs[key] = valStr
        }
        return attrs
    }

    private data class InvokeParamsResult(val rawArgs: Map<String, Any?>?, val hadUnclosedParam: Boolean)

    private fun extractParametersFromInvokeBody(
        invBody: String,
        invAttrs: Map<String, String>,
        schema: JSONObject,
        allowIncomplete: Boolean,
        truncatedByLength: Boolean,
    ): InvokeParamsResult {
        val rawArgs = LinkedHashMap<String, Any?>()
        var hadUnclosed = false

        val paramOpenPat = Regex("<(?:parameter|param|arg)(?:\\s+([^>]*?)|=([a-zA-Z0-9_\\-.]+))(/?)>", RegexOption.IGNORE_CASE)
        val paramClosePat = Regex("</(?:parameter|param|arg)\\s*>", RegexOption.IGNORE_CASE)

        val openMatches = paramOpenPat.findAll(invBody).toList()
        if (openMatches.isNotEmpty()) {
            var pos = 0
            while (pos < invBody.length) {
                val mOpen = paramOpenPat.find(invBody, pos) ?: break
                val attrStr = mOpen.groupValues[1]
                val eqName = mOpen.groupValues[2]
                val isSelfClose = mOpen.groupValues[3] == "/"
                val pAttrs = extractAttrs(attrStr)
                val pName = eqName.ifEmpty { pAttrs["name"] ?: pAttrs["key"] ?: "" }

                if (isSelfClose) {
                    if (pName.isNotEmpty()) {
                        rawArgs[pName] = pAttrs["value"] ?: ""
                    }
                    pos = mOpen.range.last + 1
                    continue
                }

                val valStart = mOpen.range.last + 1
                var closePos = -1
                var nextPos = -1

                for (cm in paramClosePat.findAll(invBody, valStart)) {
                    val after = invBody.substring(cm.range.last + 1).trimStart()
                    val afterLow = after.lowercase()
                    if (after.isEmpty() ||
                        paramOpenPat.matchAt(after, 0) != null ||
                        afterLow.startsWith("</invoke") ||
                        afterLow.startsWith("</tool_call") ||
                        afterLow.startsWith("<invoke")
                    ) {
                        closePos = cm.range.first
                        nextPos = cm.range.last + 1
                        break
                    }
                }

                if (closePos != -1) {
                    if (pName.isNotEmpty()) {
                        rawArgs[pName] = unwrapParamText(invBody.substring(valStart, closePos))
                    }
                    pos = nextPos
                } else {
                    hadUnclosed = true
                    val nextOpen = paramOpenPat.find(invBody, valStart)
                    val endPos = nextOpen?.range?.first ?: invBody.length
                    if (!allowIncomplete || (truncatedByLength && nextOpen == null)) {
                        return InvokeParamsResult(null, true)
                    }
                    if (pName.isNotEmpty()) {
                        rawArgs[pName] = unwrapParamText(invBody.substring(valStart, endPos))
                    }
                    pos = endPos
                }
            }
            return InvokeParamsResult(rawArgs, hadUnclosed)
        }

        val bodyStripped = invBody.trim()
        if (bodyStripped.startsWith("{") || bodyStripped.startsWith("[") || "```" in bodyStripped) {
            val jsonObjs = findJsonObjects(bodyStripped, allowIncomplete = allowIncomplete && !truncatedByLength)
            val firstObj = jsonObjs.firstOrNull()
            if (firstObj is JSONObject) {
                return InvokeParamsResult(jsonObjectToMap(firstObj), false)
            }
        }

        val props = schema.optJSONObject("properties")
        val propLowerKeys = HashSet<String>()
        if (props != null) {
            val ks = props.keys()
            while (ks.hasNext()) propLowerKeys.add(ks.next().lowercase())
        }
        val tagParamPat = Regex("<([a-zA-Z_][\\w\\-]*)\\b[^>]*>([\\s\\S]*?)</\\1>")
        for (tp in tagParamPat.findAll(invBody)) {
            val tName = tp.groupValues[1]
            val tLow = tName.lowercase()
            if (tLow in setOf("invoke", "tool_calls", "tool_call", "parameter", "param", "arg")) continue
            if (props == null || props.has(tName) || tLow in propLowerKeys) {
                rawArgs[tName] = unwrapParamText(tp.groupValues[2])
            }
        }
        if (rawArgs.isNotEmpty()) return InvokeParamsResult(rawArgs, false)

        val extraAttrs = invAttrs.filterKeys { it.lowercase() !in setOf("name", "id", "type", "string") }
        if (extraAttrs.isNotEmpty()) return InvokeParamsResult(extraAttrs, false)

        return InvokeParamsResult(rawArgs, hadUnclosed)
    }

    private fun extractInvokesFromBlock(
        blockContent: String,
        exactMap: Map<String, Pair<String, JSONObject>>,
        normMap: Map<String, List<Pair<String, JSONObject>>>,
        allowIncomplete: Boolean,
        truncatedByLength: Boolean,
    ): List<ToolCall> {
        val calls = ArrayList<ToolCall>()
        val invokeOpenPat = Regex("<invoke\\s+([^>]*?)(/?)>", RegexOption.IGNORE_CASE)
        val tagPat = Regex("<(/?)(invoke|parameter|param|arg)\\b([^>]*)>", RegexOption.IGNORE_CASE)
        val afterParamPat = Regex("^<(?:parameter|param|arg|/invoke|<invoke)\\b", RegexOption.IGNORE_CASE)
        val afterInvPat = Regex("^(?:<invoke|</tool_calls?|$)", RegexOption.IGNORE_CASE)

        var pos = 0
        val length = blockContent.length
        while (pos < length) {
            val mInv = invokeOpenPat.find(blockContent, pos) ?: break
            val invAttrs = extractAttrs(mInv.groupValues[1])
            val rawFnName = (invAttrs["name"] ?: "").trim()
            val isSelfClose = mInv.groupValues[2] == "/"

            if (rawFnName.isEmpty()) {
                pos = mInv.range.last + 1
                continue
            }

            val (resolvedName, schema) = resolveToolSchema(rawFnName, exactMap, normMap)

            if (isSelfClose) {
                val extra = invAttrs.filterKeys { it.lowercase() !in setOf("name", "id", "type", "string") }
                val normArgs = normalizeArgsWithSchema(extra, schema)
                calls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
                pos = mInv.range.last + 1
                continue
            }

            val bodyStart = mInv.range.last + 1
            var inParam = false
            var closeStart = -1
            var closeEnd = -1

            for (tm in tagPat.findAll(blockContent, bodyStart)) {
                val isClose = tm.groupValues[1] == "/"
                val tName = tm.groupValues[2].lowercase()
                val tAttrs = tm.groupValues[3]
                val tSelfClose = tAttrs.trimEnd().endsWith("/")

                if (tName in setOf("parameter", "param", "arg")) {
                    if (!isClose && !tSelfClose) {
                        inParam = true
                    } else if (isClose && inParam) {
                        val after = blockContent.substring(tm.range.last + 1).trimStart()
                        if (after.isEmpty() || afterParamPat.containsMatchIn(after)) {
                            inParam = false
                        }
                    }
                    continue
                }

                if (tName == "invoke") {
                    if (isClose) {
                        if (!inParam) {
                            closeStart = tm.range.first
                            closeEnd = tm.range.last + 1
                            break
                        } else {
                            val after = blockContent.substring(tm.range.last + 1).trimStart()
                            if (after.isEmpty() || afterInvPat.containsMatchIn(after)) {
                                closeStart = tm.range.first
                                closeEnd = tm.range.last + 1
                                break
                            }
                        }
                    } else if (!isClose && !inParam) {
                        closeStart = tm.range.first
                        closeEnd = tm.range.first
                        break
                    }
                }
            }

            val isClosedInvoke = closeStart != -1
            val invBody: String
            if (closeStart == -1) {
                if (!allowIncomplete) break
                invBody = blockContent.substring(bodyStart)
                pos = length
            } else {
                invBody = blockContent.substring(bodyStart, closeStart)
                pos = closeEnd
            }

            val (rawArgs, hadUnclosedParam) = extractParametersFromInvokeBody(
                invBody = invBody,
                invAttrs = invAttrs,
                schema = schema,
                allowIncomplete = allowIncomplete,
                truncatedByLength = truncatedByLength,
            )
            if (rawArgs == null) continue
            if (truncatedByLength && !isClosedInvoke && (hadUnclosedParam || rawArgs.isEmpty())) continue

            val normArgs = normalizeArgsWithSchema(rawArgs, schema)
            calls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
        }
        return calls
    }

    private fun resolveForcedToolName(toolChoice: Any?, tools: List<Tool>?): String? {
        if (toolChoice is JSONObject) {
            val tcType = (toolChoice.optStringOrNull("type") ?: "").trim().lowercase()
            if (tcType == "function") {
                val fn = toolChoice.optJSONObject("function")
                val n = fn?.optStringOrNull("name") ?: toolChoice.optStringOrNull("name")
                if (!n.isNullOrEmpty()) return n
            } else if (tcType == "tool") {
                val n = toolChoice.optStringOrNull("name")
                if (!n.isNullOrEmpty()) return n
            }
        }
        if (tools != null && tools.size == 1) {
            val fn = tools[0].resolvedFunction()
            if (fn.name.isNotEmpty()) return fn.name
        }
        return null
    }

    private fun appendJsonToolCalls(
        obj: Any,
        toolCalls: MutableList<ToolCall>,
        exactMap: Map<String, Pair<String, JSONObject>>,
        normMap: Map<String, List<Pair<String, JSONObject>>>,
        requireKnownTool: Boolean = false,
        fallbackToolName: String? = null,
    ) {
        val items = when (obj) {
            is JSONArray -> (0 until obj.length()).mapNotNull { obj.optJSONObject(it) }
            is JSONObject -> listOf(obj)
            else -> emptyList()
        }

        for (item in items) {
            var rawFnAny: Any? = null
            for (k in listOf("name", "function", "tool")) {
                if (item.has(k) && !item.isNull(k)) {
                    rawFnAny = item.get(k)
                    break
                }
            }
            if (rawFnAny is JSONObject) {
                rawFnAny = rawFnAny.optStringOrNull("name")
            }
            val rawFn = rawFnAny as? String
            if (rawFn.isNullOrEmpty()) {
                if (fallbackToolName != null && exactMap.containsKey(fallbackToolName)) {
                    val schema = exactMap[fallbackToolName]!!.second
                    val props = schema.optJSONObject("properties")
                    val itemMap = jsonObjectToMap(item)
                    val matchesProp = props == null || props.length() == 0 || itemMap.keys.any { props.has(it) }
                    if (matchesProp) {
                        val normArgs = normalizeArgsWithSchema(itemMap, schema)
                        toolCalls.add(ToolCall(id = generateCallId(), function = FunctionCall(fallbackToolName, normArgs.toString())))
                    }
                }
                continue
            }

            val (resolvedName, schema) = resolveToolSchema(rawFn, exactMap, normMap)
            if (requireKnownTool && exactMap.isNotEmpty() && !exactMap.containsKey(resolvedName)) continue

            val hasArgsKey = listOf("arguments", "parameters", "args", "input").any { item.has(it) }
            if (requireKnownTool && !hasArgsKey) continue

            var rawArgsAny: Any? = null
            for (k in listOf("arguments", "parameters", "args", "input")) {
                if (item.has(k) && !item.isNull(k)) {
                    rawArgsAny = item.get(k)
                    break
                }
            }

            var argsMap: Map<String, Any?> = emptyMap()
            when (rawArgsAny) {
                is JSONObject -> argsMap = jsonObjectToMap(rawArgsAny)
                is String -> {
                    val parsed = repairAndParseJson(rawArgsAny, allowIncomplete = true)
                    argsMap = if (parsed is JSONObject) {
                        jsonObjectToMap(parsed)
                    } else if (rawArgsAny.trim().isNotEmpty()) {
                        mapOf("_raw" to rawArgsAny)
                    } else emptyMap()
                }
                null, JSONObject.NULL -> argsMap = emptyMap()
                else -> argsMap = mapOf("value" to rawArgsAny)
            }

            val normArgs = normalizeArgsWithSchema(argsMap, schema)
            toolCalls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
        }
    }

    // ==================== Main Parser Entry Point ====================

    fun parseXmlToolCalls(
        text: String,
        tools: List<Tool>? = null,
        allowIncomplete: Boolean = true,
        truncatedByLength: Boolean = false,
        toolChoice: Any? = null,
    ): ParsedToolResult {
        if (text.isEmpty()) return ParsedToolResult(text, emptyList())

        val (exactMap, normMap) = buildToolLookup(tools)
        val fallbackToolName = resolveForcedToolName(toolChoice, tools)
        val toolCalls = ArrayList<ToolCall>()

        // 1. DeepSeek Native Tool Call Format
        val dsBeginCheck = Regex("<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*begin\\s*[|｜]>", RegexOption.IGNORE_CASE)
        if (dsBeginCheck.containsMatchIn(text)) {
            val dsPat = Regex(
                "<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*begin\\s*[|｜]>?" +
                    "(?:function)?(?:<[|｜]\\s*tool[\\s_▁]*sep\\s*[|｜]>|\\s+)?" +
                    "([a-zA-Z0-9_\\-.]+)\\s*([\\s\\S]*?)" +
                    "(?:<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*end\\s*[|｜]>|(?=<[|｜]\\s*tool[\\s_▁]*call[\\s_▁]*begin)|<[|｜]\\s*tool[\\s_▁]*calls[\\s_▁]*end\\s*[|｜]>|$)",
                RegexOption.IGNORE_CASE,
            )
            for (m in dsPat.findAll(text)) {
                val rawFn = m.groupValues[1].trim()
                val body = m.groupValues[2].trim()
                val (resolvedName, schema) = resolveToolSchema(rawFn, exactMap, normMap)
                val objs = findJsonObjects(body, allowIncomplete = allowIncomplete && !truncatedByLength)
                val firstObj = objs.firstOrNull() as? JSONObject
                val argsMap = if (firstObj != null) jsonObjectToMap(firstObj) else emptyMap()
                val normArgs = normalizeArgsWithSchema(argsMap, schema)
                toolCalls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
            }
        }

        val normalized = normalizeToolTags(text)

        // 2. Qwen XML Format: <function=name><parameter=key>val</parameter></function>
        if (toolCalls.isEmpty() && Regex("<function\\s*=", RegexOption.IGNORE_CASE).containsMatchIn(normalized)) {
            val qwenFnPat = Regex("<function\\s*=\\s*([^>\\s]+)\\s*>([\\s\\S]*?)(?:</function>|(?=<function\\s*=)|$)", RegexOption.IGNORE_CASE)
            val qwenParamPat = Regex("<parameter\\s*=\\s*([^>\\s]+)\\s*>([\\s\\S]*?)(?:</parameter>|(?=<parameter\\s*=)|$)", RegexOption.IGNORE_CASE)
            for (fm in qwenFnPat.findAll(normalized)) {
                val rawFn = fm.groupValues[1].trim().trim('"', '\'')
                val body = fm.groupValues[2]
                if (Regex("<parameter\\s*=", RegexOption.IGNORE_CASE).containsMatchIn(body)) {
                    val (resolvedName, schema) = resolveToolSchema(rawFn, exactMap, normMap)
                    val rawArgs = LinkedHashMap<String, Any?>()
                    for (pm in qwenParamPat.findAll(body)) {
                        val pk = pm.groupValues[1].trim().trim('"', '\'')
                        val pv = unwrapParamText(pm.groupValues[2])
                        rawArgs[pk] = pv
                    }
                    val normArgs = normalizeArgsWithSchema(rawArgs, schema)
                    toolCalls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
                } else {
                    val objs = findJsonObjects(body, allowIncomplete = allowIncomplete && !truncatedByLength)
                    val firstObj = objs.firstOrNull() as? JSONObject
                    if (firstObj != null) {
                        val (resolvedName, schema) = resolveToolSchema(rawFn, exactMap, normMap)
                        val normArgs = normalizeArgsWithSchema(jsonObjectToMap(firstObj), schema)
                        toolCalls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
                    }
                }
            }
        }

        // 3. Parameter-aware XML <tool_calls> / <tool_call>
        if (toolCalls.isEmpty()) {
            val tcSpans = scanXmlEnvelopeSpans(normalized, listOf("tool_calls", "tool_call"))
            for (sp in tcSpans) {
                if (!sp.isClosed && !allowIncomplete) continue
                val blockStr = normalized.substring(sp.innerStart, sp.innerEnd).trim()
                if (blockStr.isEmpty()) continue
                if ("<invoke" in blockStr.lowercase()) {
                    toolCalls.addAll(
                        extractInvokesFromBlock(
                            blockContent = blockStr,
                            exactMap = exactMap,
                            normMap = normMap,
                            allowIncomplete = allowIncomplete,
                            truncatedByLength = truncatedByLength,
                        ),
                    )
                } else {
                    val objs = findJsonObjects(blockStr, allowIncomplete = allowIncomplete && !truncatedByLength)
                    for (obj in objs) {
                        appendJsonToolCalls(
                            obj = obj,
                            toolCalls = toolCalls,
                            exactMap = exactMap,
                            normMap = normMap,
                            requireKnownTool = false,
                            fallbackToolName = fallbackToolName,
                        )
                    }
                }
            }
        }

        // 4. Bare <invoke ...>
        if (toolCalls.isEmpty() && Regex("<invoke\\s+[^>]*name=", RegexOption.IGNORE_CASE).containsMatchIn(normalized)) {
            toolCalls.addAll(
                extractInvokesFromBlock(
                    blockContent = normalized,
                    exactMap = exactMap,
                    normMap = normMap,
                    allowIncomplete = allowIncomplete,
                    truncatedByLength = truncatedByLength,
                ),
            )
        }

        // 5. Mistral [TOOL_CALLS]
        val upperNorm = normalized.uppercase()
        if (toolCalls.isEmpty() && "[TOOL_CALLS]" in upperNorm) {
            val idx = upperNorm.indexOf("[TOOL_CALLS]")
            val tail = normalized.substring(idx + "[TOOL_CALLS]".length).trim()
            val mArgs = Regex("^([a-zA-Z0-9_\\-.]+)\\s*\\[ARGS\\]\\s*([\\s\\S]*)$", RegexOption.IGNORE_CASE).matchEntire(tail)
            if (mArgs != null) {
                val (resolvedName, schema) = resolveToolSchema(mArgs.groupValues[1], exactMap, normMap)
                val objs = findJsonObjects(mArgs.groupValues[2], allowIncomplete = allowIncomplete && !truncatedByLength)
                val firstObj = objs.firstOrNull() as? JSONObject
                val argsMap = if (firstObj != null) jsonObjectToMap(firstObj) else emptyMap()
                val normArgs = normalizeArgsWithSchema(argsMap, schema)
                toolCalls.add(ToolCall(id = generateCallId(), function = FunctionCall(resolvedName, normArgs.toString())))
            } else {
                val objs = findJsonObjects(tail, allowIncomplete = allowIncomplete && !truncatedByLength)
                for (obj in objs) {
                    appendJsonToolCalls(obj, toolCalls, exactMap, normMap, requireKnownTool = false)
                }
            }
        }

        // 6. Fallback ```json / ```tool_call fences or standalone JSON tool calls
        val parsedCodeBlockSpans = ArrayList<Pair<Int, Int>>()
        if (toolCalls.isEmpty()) {
            val fencePat = Regex("```(?:json|tool_call|tool_calls)?\\s*([\\s\\S]*?)(?:\\s*```|$)", RegexOption.IGNORE_CASE)
            for (cm in fencePat.findAll(text)) {
                val fullMatch = cm.value
                val isClosedFence = fullMatch.trimEnd().endsWith("```")
                if (!isClosedFence && !(allowIncomplete && !truncatedByLength)) continue
                val cb = cm.groupValues[1]
                val beforeCount = toolCalls.size
                val objs = findJsonObjects(cb, allowIncomplete = allowIncomplete && !truncatedByLength)
                val isToolCallFence = fullMatch.trimStart().lowercase().startsWith("```tool_call")
                for (obj in objs) {
                    appendJsonToolCalls(
                        obj = obj,
                        toolCalls = toolCalls,
                        exactMap = exactMap,
                        normMap = normMap,
                        requireKnownTool = exactMap.isNotEmpty(),
                        fallbackToolName = if (isToolCallFence) fallbackToolName else null,
                    )
                }
                if (toolCalls.size > beforeCount) {
                    parsedCodeBlockSpans.add(cm.range.first to (cm.range.last + 1))
                }
            }

            val trimmedStart = text.trimStart()
            if (toolCalls.isEmpty() && (trimmedStart.startsWith("{") || trimmedStart.startsWith("["))) {
                val objs = findJsonObjects(trimmedStart, allowIncomplete = allowIncomplete && !truncatedByLength)
                for (obj in objs) {
                    appendJsonToolCalls(obj, toolCalls, exactMap, normMap, requireKnownTool = true)
                }
            }
        }

        // 7. Clean text
        var textForClean = text
        if (parsedCodeBlockSpans.isNotEmpty()) {
            val sb = StringBuilder()
            var last = 0
            for ((sPos, ePos) in parsedCodeBlockSpans) {
                sb.append(textForClean, last, sPos)
                last = ePos
            }
            sb.append(textForClean.substring(last))
            textForClean = sb.toString()
        }

        var cleanText = stripAllToolTags(textForClean)
        val cleanTrim = cleanText.trim()
        if (toolCalls.isNotEmpty() && (cleanTrim.startsWith("{") || cleanTrim.startsWith("["))) {
            if (repairAndParseJson(cleanTrim, allowIncomplete = true) != null) {
                cleanText = ""
            }
        }

        return ParsedToolResult(cleanText, toolCalls)
    }

    fun normalizeToolCallsWithSchema(toolCalls: List<ToolCall>, tools: List<Tool>?): List<ToolCall> {
        if (toolCalls.isEmpty()) return emptyList()
        val (exactMap, normMap) = buildToolLookup(tools)
        val out = ArrayList<ToolCall>(toolCalls.size)
        for (tc in toolCalls) {
            val rawName = tc.function.name
            val (resolvedName, schema) = resolveToolSchema(rawName, exactMap, normMap)
            val rawArgs = tc.function.arguments
            val parsed = repairAndParseJson(rawArgs, allowIncomplete = true)
            val argsMap = when {
                parsed is JSONObject -> jsonObjectToMap(parsed)
                rawArgs.trim().isNotEmpty() -> mapOf("_raw" to rawArgs)
                else -> emptyMap()
            }
            val normArgs = normalizeArgsWithSchema(argsMap, schema)
            out.add(
                ToolCall(
                    id = tc.id.ifEmpty { generateCallId() },
                    type = tc.type.ifEmpty { "function" },
                    function = FunctionCall(name = resolvedName, arguments = normArgs.toString()),
                ),
            )
        }
        return out
    }
}
