package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.optDoubleOrNull
import com.ds2api.toolproxy.model.optIntOrNull
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject

object ToolValidator {

    private val MALFORMED_TOOL_ATTEMPT_RE = Regex(
        "(?:<\\s*(?:[|｜]DSML[|｜])?(?:tool_calls?|function_calls?|invoke)\\b|<\\s*function\\s*=|<[|｜]\\s*tool[\\s_▁]*call|\\[TOOL_CALLS\\])",
        RegexOption.IGNORE_CASE,
    )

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

    fun looksLikeMalformedToolAttempt(rawText: String): Boolean {
        if (rawText.isEmpty()) return false
        return MALFORMED_TOOL_ATTEMPT_RE.containsMatchIn(rawText)
    }

    private fun matchesJsonType(value: Any?, expected: String): Boolean {
        return when (expected.lowercase()) {
            "null" -> value == null || value === JSONObject.NULL
            "string" -> value is String
            "boolean" -> value is Boolean
            "integer" -> value is Int || value is Long || (value is Double && value % 1.0 == 0.0)
            "number" -> value is Number
            "array" -> value is JSONArray
            "object" -> value is JSONObject
            else -> true
        }
    }

    private fun validatePropValue(fnName: String, key: String, value: Any?, propSchema: JSONObject): String? {
        val enumArr = propSchema.optJSONArray("enum")
        if (enumArr != null && enumArr.length() > 0) {
            val allowedList = ArrayList<Any?>()
            var matched = false
            for (j in 0 until enumArr.length()) {
                val ev = enumArr.get(j)
                allowedList.add(ev)
                if (valuesEqual(value, ev)) {
                    matched = true
                    break
                }
            }
            if (!matched) {
                return "Parameter '$key' in tool '$fnName' has invalid value '$value'; allowed enum values: $allowedList."
            }
        }

        val declaredType = if (propSchema.has("type") && !propSchema.isNull("type")) propSchema.get("type") else null
        when (declaredType) {
            is String -> {
                if (value != null && value !== JSONObject.NULL && !matchesJsonType(value, declaredType)) {
                    return "Parameter '$key' in tool '$fnName' must be of type '$declaredType'."
                }
            }
            is JSONArray -> {
                val allowedTypes = (0 until declaredType.length()).map { declaredType.optString(it) }.filter { it.isNotEmpty() }
                if (allowedTypes.isNotEmpty() && allowedTypes.none { matchesJsonType(value, it) }) {
                    return "Parameter '$key' in tool '$fnName' must match one of types $allowedTypes."
                }
            }
        }

        if (value is Number) {
            val d = value.toDouble()
            propSchema.optDoubleOrNull("minimum")?.let { minV ->
                if (d < minV) return "Parameter '$key' in tool '$fnName' must be >= $minV."
            }
            propSchema.optDoubleOrNull("maximum")?.let { maxV ->
                if (d > maxV) return "Parameter '$key' in tool '$fnName' must be <= $maxV."
            }
        }
        if (value is JSONArray) {
            propSchema.optIntOrNull("minItems")?.let { minI ->
                if (value.length() < minI) return "Parameter '$key' in tool '$fnName' requires at least $minI item(s)."
            }
        }
        if (value is String) {
            propSchema.optIntOrNull("minLength")?.let { minL ->
                if (value.length < minL) return "Parameter '$key' in tool '$fnName' requires minLength $minL."
            }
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
            val fn = t.resolvedFunction()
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
                    validatePropValue(fnName, k, v, propSchema)?.let { errors.add(it) }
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
        tools: List<Tool>? = null,
        failedToolNames: List<String>? = null,
    ): List<JSONObject> {
        val repaired = baseMessages.map { JSONObject(it.toString()) }.toMutableList()
        var preview = rawAssistantOutput.trim()
        if (preview.length > 4000) {
            preview = preview.take(4000) + "\n...[truncated]"
        }
        if (preview.isNotEmpty()) {
            repaired.add(JSONObject().put("role", "assistant").put("content", preview))
        }

        val schemaHint = buildString {
            if (!tools.isNullOrEmpty() && !failedToolNames.isNullOrEmpty()) {
                val wanted = failedToolNames.toSet()
                val matched = tools.map { it.resolvedFunction() }.filter { it.name in wanted }.take(4)
                if (matched.isNotEmpty()) {
                    append("\nRelevant tool schema(s):\n")
                    for (fn in matched) {
                        append(JSONObject().put("name", fn.name).put("parameters", fn.parameters ?: JSONObject()).toString())
                        append("\n")
                    }
                }
            }
        }

        val correctionPrompt = buildString {
            append("[System Tool-Call Validation Error]\n")
            append(errorSummary)
            append(schemaHint)
            append("\nFix ALL errors above immediately. Output ONLY a valid <tool_calls>...</tool_calls> XML block ")
            append("with an exact tool name from <tools> and all required parameters properly typed inside <parameter name=\"...\">...</parameter> tags.")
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
