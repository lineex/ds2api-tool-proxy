package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.ChatMessage
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject

object MessageConverter {

    fun extractTextFromContent(content: Any?): String {
        if (content == null || content === JSONObject.NULL || content == "") return ""
        if (content is String) return content
        if (content is JSONArray) {
            val parts = ArrayList<String>(content.length())
            for (i in 0 until content.length()) {
                val p = content.get(i)
                when (p) {
                    is String -> parts.add(p)
                    is JSONObject -> {
                        val pType = p.optStringOrNull("type") ?: ""
                        val text = p.optStringOrNull("text")
                        when {
                            text != null -> parts.add(text)
                            pType == "tool_reference" && !p.optStringOrNull("tool_name").isNullOrEmpty() ->
                                parts.add("[Tool Reference: ${p.optStringOrNull("tool_name")}]")
                            pType == "image" || pType == "image_url" -> parts.add("[Image]")
                            else -> parts.add(p.toString())
                        }
                    }
                    else -> parts.add(p.toString())
                }
            }
            return parts.joinToString("\n")
        }
        if (content is JSONObject) {
            val t = content.optStringOrNull("text")
            if (t != null) return t
            return content.toString()
        }
        return content.toString()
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
                    val argsObj: JSONObject? = if (rawArgs.isEmpty()) {
                        JSONObject()
                    } else {
                        try {
                            JSONObject(rawArgs)
                        } catch (_: Exception) {
                            JSONObject().put("_raw", rawArgs)
                        }
                    }
                    val paramStrs = ArrayList<String>()
                    if (argsObj != null) {
                        val keys = argsObj.keys()
                        while (keys.hasNext()) {
                            val k = keys.next()
                            val v = argsObj.get(k)
                            paramStrs.add("<parameter name=\"$k\">${PromptInjector.serializeParamValue(v)}</parameter>")
                        }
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

        if (!tools.isNullOrEmpty()) {
            val sysContent = if (finalMsgs.isNotEmpty() && finalMsgs[0].optString("role") == "system") {
                finalMsgs[0].optString("content", "")
            } else ""
            val hasInjectedTools = "<tools>" in sysContent && "</tools>" in sysContent
            if (!hasInjectedTools) {
                val toolPrompt = PromptInjector.formatToolsAsXmlPrompt(
                    tools = tools,
                    toolChoice = toolChoice,
                    parallelToolCalls = parallelToolCalls,
                )
                if (finalMsgs.isNotEmpty() && finalMsgs[0].optString("role") == "system") {
                    finalMsgs[0].put("content", "$sysContent\n\n$toolPrompt".trim())
                } else {
                    finalMsgs.add(0, JSONObject().put("role", "system").put("content", toolPrompt))
                }
            }
        }

        return finalMsgs
    }
}
