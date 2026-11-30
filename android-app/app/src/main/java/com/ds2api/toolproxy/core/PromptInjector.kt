package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.optBoolOrNull
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject

object PromptInjector {

    private val TOOL_SYSTEM_PROMPT_TEMPLATE = """You have access to the following tools:

<tools>
{tools_definition}
</tools>

When you need to call one or more tools, output your tool calls strictly in the following XML format:

<tool_calls>
<invoke name="tool_name">
<parameter name="param_name">param_value</parameter>
</invoke>
</tool_calls>

Rules:
1. When calling tool(s), output ONLY the raw <tool_calls>...</tool_calls> XML block directly. DO NOT wrap it in markdown code fences (like ```xml or ```), and DO NOT output conversational filler before or after it.
2. You MUST stop immediately after </tool_calls>. NEVER output <tool_response> or simulate tool results yourself.
3. {parallel_rule}
4. Pre-flight check BEFORE outputting <tool_calls>:
   - Use the EXACT tool `name` defined in <tools> (never invent aliases or prefixes).
   - Provide EVERY parameter listed in `"required"` and strictly obey `"enum"` allowed values.
   - Never fabricate file paths, URLs, or IDs that you haven't observed in context or tool outputs.
5. For string parameters, put the exact raw text inside <parameter> without extra surrounding quotes. For object or array parameters, put valid JSON inside <parameter>. For zero-argument tools, output <invoke name="tool_name"></invoke>.
6. If no tool call is required, answer directly in plain text without any <tool_calls>, <invoke>, or XML tool tags.{tool_choice_instruction}"""

    fun serializeParamValue(value: Any?): String {
        return when (value) {
            null, JSONObject.NULL -> "null"
            is Boolean -> if (value) "true" else "false"
            is JSONObject -> value.toString()
            is JSONArray -> value.toString()
            else -> value.toString()
        }
    }

    private fun parseToolChoice(
        toolChoice: Any?,
        parallelToolCalls: Boolean? = null,
    ): Pair<String, Boolean> {
        var disableParallel = parallelToolCalls == false
        var instruction = ""

        when (toolChoice) {
            is String -> {
                when (toolChoice.trim().lowercase()) {
                    "required", "any" -> {
                        instruction = "\nCRITICAL: You MUST select and invoke at least one tool from the tools list above using <tool_calls>."
                    }
                    "none" -> {
                        instruction = "\nCRITICAL: Do NOT invoke any tools. Respond directly in plain text."
                    }
                }
            }
            is JSONObject -> {
                if (toolChoice.optBoolOrNull("disable_parallel_tool_use") == true) {
                    disableParallel = true
                }
                when ((toolChoice.optStringOrNull("type") ?: "").trim().lowercase()) {
                    "any", "required" -> {
                        instruction = "\nCRITICAL: You MUST select and invoke at least one tool from the tools list above using <tool_calls>."
                    }
                    "none" -> {
                        instruction = "\nCRITICAL: Do NOT invoke any tools. Respond directly in plain text."
                    }
                    "function" -> {
                        val fnObj = toolChoice.optJSONObject("function")
                        val targetFn = fnObj?.optStringOrNull("name") ?: toolChoice.optStringOrNull("name")
                        if (!targetFn.isNullOrEmpty()) {
                            instruction = "\nCRITICAL: You MUST specifically call the tool '$targetFn' using <tool_calls>."
                        }
                    }
                    "tool" -> {
                        val targetFn = toolChoice.optStringOrNull("name")
                        if (!targetFn.isNullOrEmpty()) {
                            instruction = "\nCRITICAL: You MUST specifically call the tool '$targetFn' using <tool_calls>."
                        }
                    }
                }
            }
        }
        return instruction to disableParallel
    }

    private fun cleanSchemaForPrompt(schema: JSONObject?): JSONObject {
        val cleaned = JSONObject()
        if (schema == null) return cleaned
        val keys = schema.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            if (k != "\$schema") {
                cleaned.put(k, schema.get(k))
            }
        }
        return cleaned
    }

    fun formatToolsAsXmlPrompt(
        tools: List<Tool>,
        toolChoice: Any? = null,
        parallelToolCalls: Boolean? = null,
    ): String {
        val compact = tools.size > 6
        val toolDefs = ArrayList<String>(tools.size)

        for (t in tools) {
            val fn = t.getFunction()
            val toolInfo = JSONObject()
            toolInfo.put("name", fn.name)
            toolInfo.put("description", fn.description)
            toolInfo.put("parameters", cleanSchemaForPrompt(fn.parameters))
            toolDefs.add(if (compact) toolInfo.toString() else toolInfo.toString(2))
        }

        val toolsStr = toolDefs.joinToString("\n")
        val (choiceInstr, disableParallel) = parseToolChoice(toolChoice, parallelToolCalls)
        val parallelRule = if (disableParallel) {
            "Invoke AT MOST ONE <invoke> block per turn."
        } else {
            "You may place multiple <invoke> blocks inside one <tool_calls>...</tool_calls> when calling multiple tools in parallel."
        }

        return TOOL_SYSTEM_PROMPT_TEMPLATE
            .replace("{tools_definition}", toolsStr)
            .replace("{parallel_rule}", parallelRule)
            .replace("{tool_choice_instruction}", choiceInstr)
    }
}
