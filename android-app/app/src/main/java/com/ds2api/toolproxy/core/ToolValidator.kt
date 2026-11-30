package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject

object ToolValidator {

    fun isToolChoiceNone(toolChoice: Any?): Boolean {
        return when (toolChoice) {
            is String -> toolChoice.trim().lowercase() == "none"
            is JSONObject -> (toolChoice.optStringOrNull("type") ?: "").trim().lowercase() == "none"
            else -> false
        }
    }

    fun isToolChoiceForcingTool(toolChoice: Any?): Boolean {
        return when (toolChoice) {
            is String -> toolChoice.trim().lowercase() in setOf("required", "any")
            is JSONObject -> (toolChoice.optStringOrNull("type") ?: "").trim().lowercase() in setOf("required", "any", "function", "tool")
            else -> false
        }
    }

    fun getForcedToolName(toolChoice: Any?): String? {
        if (toolChoice !is JSONObject) return null
        val t = (toolChoice.optStringOrNull("type") ?: "").trim().lowercase()
        if (t == "function") {
            val fn = toolChoice.optJSONObject("function")
            val n = fn?.optStringOrNull("name") ?: toolChoice.optStringOrNull("name")
            if (!n.isNullOrEmpty()) return n
        } else if (t == "tool") {
            val n = toolChoice.optStringOrNull("name")
            if (!n.isNullOrEmpty()) return n
        }
        return null
    }

    data class ValidationResult(val isValid: Boolean, val errorSummary: String)

    fun validateToolCalls(
        toolCalls: List<ToolCall>,
        tools: List<Tool>?,
        toolChoice: Any? = null,
    ): ValidationResult {
        if (tools.isNullOrEmpty()) return ValidationResult(true, "")

        val toolMap = LinkedHashMap<String, JSONObject>()
        for (t in tools) {
            val fn = t.getFunction()
            if (fn.name.isNotEmpty()) {
                toolMap[fn.name] = fn.parameters ?: JSONObject()
            }
        }
        if (toolMap.isEmpty()) return ValidationResult(true, "")

        val errors = ArrayList<String>()

        if (isToolChoiceNone(toolChoice)) {
            if (toolCalls.isNotEmpty()) {
                errors.add("tool_choice is 'none': you must NOT call any tools.")
            }
            return ValidationResult(errors.isEmpty(), errors.joinToString("\n"))
        }

        val forcedName = getForcedToolName(toolChoice)
        if (forcedName != null) {
            if (toolCalls.none { it.function.name == forcedName }) {
                errors.add("tool_choice requires calling the tool '$forcedName'.")
            }
        } else if (isToolChoiceForcingTool(toolChoice)) {
            if (toolCalls.isEmpty()) {
                val avail = toolMap.keys.take(25).joinToString(", ")
                errors.add("tool_choice is required: you MUST invoke at least one tool from [$avail].")
            }
        }

        for (tc in toolCalls) {
            val fnName = tc.function.name
            val schema = toolMap[fnName]
            if (schema == null) {
                val avail = toolMap.keys.take(25).joinToString(", ")
                errors.add("Unknown tool name '$fnName'. Available tools: [$avail].")
                continue
            }

            val rawArgs = tc.function.arguments.trim()
            val argsObj: JSONObject = try {
                if (rawArgs.isEmpty()) JSONObject() else JSONObject(rawArgs)
            } catch (_: Exception) {
                errors.add("Tool '$fnName' has invalid JSON arguments.")
                continue
            }

            val props = schema.optJSONObject("properties")
            if (argsObj.has("_raw") && props != null && props.length() > 0) {
                errors.add("Tool '$fnName' arguments failed parameter parsing; output valid <parameter name=\"...\"> XML tags.")
                continue
            }

            val reqArr = schema.optJSONArray("required")
            if (reqArr != null) {
                for (i in 0 until reqArr.length()) {
                    val reqKey = reqArr.optString(i)
                    if (reqKey.isNotEmpty() && (!argsObj.has(reqKey) || argsObj.isNull(reqKey))) {
                        errors.add("Tool '$fnName' is missing required parameter '$reqKey'.")
                    }
                }
            }

            if (props != null) {
                val keys = argsObj.keys()
                while (keys.hasNext()) {
                    val k = keys.next()
                    val v = argsObj.get(k)
                    val propSchema = props.optJSONObject(k) ?: continue
                    val enumArr = propSchema.optJSONArray("enum") ?: continue
                    if (enumArr.length() == 0) continue

                    val allowedList = ArrayList<Any?>()
                    var matched = false
                    for (j in 0 until enumArr.length()) {
                        val ev = enumArr.get(j)
                        allowedList.add(ev)
                        if (valuesEqual(v, ev)) {
                            matched = true
                            break
                        }
                    }
                    if (!matched) {
                        errors.add("Parameter '$k' in tool '$fnName' has invalid value '$v'; allowed enum values: $allowedList.")
                    }
                }
            }
        }

        return ValidationResult(errors.isEmpty(), errors.joinToString("\n"))
    }

    private fun valuesEqual(a: Any?, b: Any?): Boolean {
        if (a == b) return true
        if (a is Number && b is Number) {
            return a.toDouble() == b.toDouble()
        }
        return false
    }

    fun buildRepairMessages(
        baseMessages: List<JSONObject>,
        rawAssistantOutput: String,
        errorSummary: String,
    ): List<JSONObject> {
        val repaired = baseMessages.map { JSONObject(it.toString()) }.toMutableList()
        var preview = rawAssistantOutput.trim()
        if (preview.length > 4000) {
            preview = preview.take(4000) + "\n...[truncated]"
        }
        if (preview.isNotEmpty()) {
            repaired.add(JSONObject().put("role", "assistant").put("content", preview))
        }

        val correctionPrompt = buildString {
            append("[System Tool-Call Validation Error]\n")
            append(errorSummary)
            append("\n\nFix ALL errors above immediately. Output ONLY a valid <tool_calls>...</tool_calls> XML block ")
            append("with an exact tool name from <tools> and all required parameters properly formatted inside <parameter name=\"...\">...</parameter> tags.")
        }

        if (repaired.isNotEmpty() && repaired.last().optString("role") == "user") {
            val prevContent = repaired.last().optString("content", "")
            repaired[repaired.lastIndex] = JSONObject()
                .put("role", "user")
                .put("content", "$prevContent\n\n$correctionPrompt")
        } else {
            repaired.add(JSONObject().put("role", "user").put("content", correctionPrompt))
        }

        return repaired
    }
}
