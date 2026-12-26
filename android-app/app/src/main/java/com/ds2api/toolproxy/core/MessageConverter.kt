package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.config.LogBus
import com.ds2api.toolproxy.model.ChatMessage
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject

object MessageConverter {

    fun extractTextFromContent(content: Any?): String {
        if (content == null || content === JSONObject.NULL || content == "") return ""
        if (content is String) return ContextManager.stripOversizedBase64(content)
        if (content is JSONArray) {
            val parts = ArrayList<String>(content.length())
            for (i in 0 until content.length()) {
                val p = content.get(i)
                when (p) {
                    is String -> parts.add(ContextManager.stripOversizedBase64(p))
                    is JSONObject -> {
                        val pType = p.optStringOrNull("type") ?: ""
                        val text = p.optStringOrNull("text")
                        when {
                            text != null -> parts.add(ContextManager.stripOversizedBase64(text))
                            pType == "tool_reference" && !p.optStringOrNull("tool_name").isNullOrEmpty() ->
                                parts.add("[Tool Reference: ${p.optStringOrNull("tool_name")}]")
                            pType in setOf("image", "image_url", "input_image", "audio", "input_audio", "video") ->
                                parts.add("[${pType.replace('_', ' ')}]")
                            pType in setOf("document", "file", "input_file") -> {
                                val src = p.optJSONObject("source")
                                val mt = src?.optStringOrNull("media_type") ?: ""
                                val data = src?.optStringOrNull("data")
                                if (data != null && mt.startsWith("text/")) {
                                    parts.add(ContextManager.stripOversizedBase64(data))
                                } else {
                                    parts.add("[Document: ${p.optStringOrNull("title") ?: p.optStringOrNull("filename") ?: "Document"}]")
                                }
                            }
                            else -> {
                                val dumped = ContextManager.stripOversizedBase64(p.toString())
                                if (dumped.length > 8000 && ("base64" in dumped.lowercase() || "file_data" in dumped.lowercase())) {
                                    parts.add("[${pType.ifEmpty { "Media" }} payload omitted]")
                                } else {
                                    parts.add(dumped)
                                }
                            }
                        }
                    }
                    else -> parts.add(ContextManager.stripOversizedBase64(p.toString()))
                }
            }
            return parts.joinToString("\n")
        }
        if (content is JSONObject) {
            val t = content.optStringOrNull("text")
            if (t != null) return ContextManager.stripOversizedBase64(t)
            return ContextManager.stripOversizedBase64(content.toString())
        }
        return ContextManager.stripOversizedBase64(content.toString())
    }

    fun escapeNestedToolResponseTags(text: String): String {
        if (text.isEmpty()) return ""
        return Regex("</\\s*tool_response\\s*>", RegexOption.IGNORE_CASE).replace(text, "&lt;/tool_response&gt;")
    }

    fun convertMessages(
        messages: List<ChatMessage>,
        tools: List<Tool>? = null,
        toolChoice: Any? = null,
        parallelToolCalls: Boolean? = null,
        thinkingEnabled: Boolean = false,
        thinkingEffort: String? = null,
        thinkingBudget: Int? = null,
        responseFormat: Any? = null,
        enableContextCompression: Boolean = false,
        maxInputTokens: Int? = null,
    ): List<JSONObject> {
        val converted = ArrayList<JSONObject>()

        val toolIdToName = HashMap<String, String>()
        for (msg in messages) {
            msg.toolCalls?.forEach { tc ->
                if (tc.id.isNotEmpty()) {
                    toolIdToName[tc.id] = tc.function.name
                }
            }
        }

        var i = 0
        while (i < messages.size) {
            val msg = messages[i]
            var role = msg.role
            if (role == "developer") role = "system"
            val content = extractTextFromContent(msg.content)

            if (role == "assistant" && !msg.toolCalls.isNullOrEmpty()) {
                val xmlInvokes = ArrayList<String>()
                for (tc in msg.toolCalls) {
                    val fnName = tc.function.name
                    val rawArgs = tc.function.arguments.trim()
                    val argsObj: JSONObject = if (rawArgs.isEmpty()) {
                        JSONObject()
                    } else {
                        try {
                            JSONObject(rawArgs)
                        } catch (_: Exception) {
                            JSONObject().put("_raw", rawArgs)
                        }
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
                        xmlInvokes.add("<invoke name=\"$fnName\">\n$body\n</invoke>")
                    } else {
                        xmlInvokes.add("<invoke name=\"$fnName\"></invoke>")
                    }
                }
                val xmlBlock = "<tool_calls>\n${xmlInvokes.joinToString("\n")}\n</tool_calls>"
                val finalContent = if (content.isNotEmpty()) "$content\n$xmlBlock".trim() else xmlBlock
                converted.add(JSONObject().put("role", "assistant").put("content", finalContent))
                i++
            } else if (role == "tool") {
                val toolResponses = ArrayList<String>()
                while (i < messages.size && messages[i].role == "tool") {
                    val curr = messages[i]
                    val cText = escapeNestedToolResponseTags(extractTextFromContent(curr.content))
                    val tName = toolIdToName[curr.toolCallId ?: ""] ?: curr.name ?: "unknown_tool"
                    val callIdAttr = if (!curr.toolCallId.isNullOrEmpty()) " id=\"${curr.toolCallId}\"" else ""
                    toolResponses.add("<tool_response name=\"$tName\"$callIdAttr>\n$cText\n</tool_response>")
                    i++
                }
                converted.add(JSONObject().put("role", "user").put("content", toolResponses.joinToString("\n")))
            } else {
                converted.add(JSONObject().put("role", role).put("content", content))
                i++
            }
        }

        val systemParts = ArrayList<String>()
        val nonSystem = ArrayList<JSONObject>()
        for (m in converted) {
            val r = m.optString("role")
            val c = m.optString("content", "")
            if (r == "system") {
                if (c.isNotEmpty()) systemParts.add(c)
            } else {
                if (nonSystem.isNotEmpty() && nonSystem.last().optString("role") == r) {
                    val prev = nonSystem.last().optString("content", "")
                    if (prev.isNotEmpty() && c.isNotEmpty()) {
                        nonSystem.last().put("content", "$prev\n\n$c")
                    } else if (c.isNotEmpty()) {
                        nonSystem.last().put("content", c)
                    }
                } else {
                    nonSystem.add(m)
                }
            }
        }

        val finalMsgs = ArrayList<JSONObject>()
        if (systemParts.isNotEmpty()) {
            finalMsgs.add(JSONObject().put("role", "system").put("content", systemParts.joinToString("\n\n")))
        }
        finalMsgs.addAll(nonSystem)

        val extraSections = ArrayList<String>()
        val sysContent = if (finalMsgs.isNotEmpty() && finalMsgs[0].optString("role") == "system") {
            finalMsgs[0].optString("content", "")
        } else ""

        if (!tools.isNullOrEmpty()) {
            val hasInjectedTools = "<tools>" in sysContent && "</tools>" in sysContent
            if (!hasInjectedTools) {
                extraSections.add(
                    PromptInjector.formatToolsAsXmlPrompt(
                        tools = tools,
                        toolChoice = toolChoice,
                        parallelToolCalls = parallelToolCalls,
                    ),
                )
            }
        }

        if (thinkingEnabled && !thinkingEffort.isNullOrEmpty() && "[Enhanced Reasoning Mode:" !in sysContent) {
            extraSections.add(
                PromptInjector.buildThinkingPrompt(
                    effort = thinkingEffort,
                    hasTools = !tools.isNullOrEmpty(),
                    budgetTokens = thinkingBudget,
                ),
            )
        }

        val rfPrompt = PromptInjector.buildResponseFormatPrompt(responseFormat)
        if (rfPrompt.isNotEmpty()) extraSections.add(rfPrompt)

        if (extraSections.isNotEmpty()) {
            val addon = extraSections.joinToString("\n\n")
            if (finalMsgs.isNotEmpty() && finalMsgs[0].optString("role") == "system") {
                finalMsgs[0].put("content", "$sysContent\n\n$addon".trim())
            } else {
                finalMsgs.add(0, JSONObject().put("role", "system").put("content", addon))
            }
        }

        if (enableContextCompression && maxInputTokens != null && maxInputTokens > 0) {
            val (compacted, changed) = ContextManager.compactMessagesForContext(finalMsgs, maxInputTokens)
            if (changed) {
                LogBus.log("[ContextManager] Proactively compacted long conversation to <= $maxInputTokens tokens.")
                return compacted
            }
        }

        return finalMsgs
    }
}
