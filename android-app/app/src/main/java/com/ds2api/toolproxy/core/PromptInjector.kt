package com.ds2api.toolproxy.core

import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.optBoolOrNull
import com.ds2api.toolproxy.model.optIntOrNull
import com.ds2api.toolproxy.model.optStringOrNull
import org.json.JSONArray
import org.json.JSONObject

data class ThinkingConfig(
    val enabled: Boolean,
    val effort: String?,
    val budgetTokens: Int?,
)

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
   - Provide EVERY parameter listed in `"required"` and strictly obey `"enum"` allowed values and parameter types.
   - Never fabricate file paths, URLs, or IDs that you haven't observed in context or tool outputs.
5. For string parameters, put the exact raw text inside <parameter> without extra surrounding quotes. For object or array parameters, put valid JSON inside <parameter>. For zero-argument tools, output <invoke name="tool_name"></invoke>.
6. If no tool call is required, answer directly in plain text without any <tool_calls>, <invoke>, or XML tool tags.{tool_choice_instruction}"""

    private val REASONING_MODEL_HINTS = listOf(
        "reasoner", "r1", "thinking", "o1", "o3", "o4", "gpt-5", "sonnet-4", "opus-4", "v4",
    )

    private fun normalizeEffort(value: String?): String? {
        if (value.isNullOrBlank()) return null
        return when (value.trim().lowercase()) {
            "none", "off", "disabled" -> "none"
            "minimal", "low" -> "low"
            "medium", "med", "default" -> "medium"
            "high" -> "high"
            "xhigh", "max", "very_high" -> "max"
            else -> null
        }
    }

    fun resolveThinkingConfig(
        model: String? = null,
        reasoningEffort: String? = null,
        reasoning: JSONObject? = null,
        enableThinking: Boolean? = null,
        thinking: JSONObject? = null,
        thinkingBudget: Int? = null,
        outputConfig: JSONObject? = null,
        configThinkingMode: String = "auto",
        configDefaultEffort: String = "high",
    ): ThinkingConfig {
        val defaultEff = normalizeEffort(configDefaultEffort).let { if (it == null || it == "none") "high" else it }
        var budget = thinkingBudget?.takeIf { it > 0 }
        var reqEffort: String? = null
        var explicitState: Boolean? = null

        if (thinking != null) {
            val tType = (thinking.optStringOrNull("type") ?: "").trim().lowercase()
            thinking.optIntOrNull("budget_tokens")?.takeIf { it > 0 }?.let { budget = it }
            if (tType == "disabled") {
                explicitState = false
            } else if (tType == "enabled" || tType == "adaptive") {
                explicitState = true
                budget?.let { b ->
                    reqEffort = when {
                        b >= 24000 -> "max"
                        b >= 10000 -> "high"
                        b >= 3000 -> "medium"
                        else -> "low"
                    }
                }
            }
        }

        val ocEffort = outputConfig?.optStringOrNull("effort")
        if (!ocEffort.isNullOrEmpty()) {
            val eff = normalizeEffort(ocEffort)
            if (eff == "none") {
                explicitState = false
            } else if (eff != null) {
                reqEffort = eff
                if (explicitState == null) explicitState = true
            }
        }

        val rawEff = reasoningEffort ?: reasoning?.optStringOrNull("effort")
        if (!rawEff.isNullOrEmpty()) {
            val eff = normalizeEffort(rawEff)
            if (eff == "none") {
                explicitState = false
            } else if (eff != null) {
                reqEffort = eff
                explicitState = true
            }
        }

        if (enableThinking == false) explicitState = false
        else if (enableThinking == true) explicitState = true

        if (explicitState == false) return ThinkingConfig(false, null, null)
        if (explicitState == true) return ThinkingConfig(true, reqEffort ?: defaultEff, budget)

        return when (configThinkingMode.trim().lowercase()) {
            "off" -> ThinkingConfig(false, null, null)
            "always" -> ThinkingConfig(true, defaultEff, budget)
            else -> {
                val mLow = (model ?: "").trim().lowercase()
                if (REASONING_MODEL_HINTS.any { it in mLow }) {
                    ThinkingConfig(true, defaultEff, budget)
                } else {
                    ThinkingConfig(false, null, null)
                }
            }
        }
    }

    fun buildThinkingPrompt(effort: String = "high", hasTools: Boolean = false, budgetTokens: Int? = null): String {
        val eff = normalizeEffort(effort) ?: "high"
        val depthGuide = when (eff) {
            "low" -> "Think concisely inside <think>...</think> to check key constraints, then output your response."
            "medium" -> "Reason step by step inside <think>...</think> to analyze requirements, verify key assumptions, and catch edge cases before answering."
            "max" -> "Perform thorough, deep analytical reasoning inside <think>...</think>: decompose the problem into sub-goals, examine hidden edge cases and failure modes, verify facts/invariants against context, evaluate alternatives, and double-check every detail before producing your final output."
            else -> "Perform structured deep reasoning inside <think>...</think>: break down multi-step requirements, cross-check constraints and edge cases against the context, and verify accuracy before responding."
        }
        val budgetHint = if (budgetTokens != null && budgetTokens > 0) " Target reasoning depth budget: up to ~$budgetTokens tokens." else ""
        val toolHint = if (hasTools) {
            " CRITICAL: Always close </think> cleanly BEFORE outputting <tool_calls>...</tool_calls>. Never place <tool_calls> inside <think>."
        } else {
            " Always close </think> cleanly before your final answer."
        }
        return "[Enhanced Reasoning Mode: effort=$eff]\n$depthGuide$budgetHint$toolHint"
    }

    fun buildResponseFormatPrompt(responseFormat: Any?): String {
        if (responseFormat !is JSONObject) return ""
        val rfType = (responseFormat.optStringOrNull("type") ?: "").trim().lowercase()
        if (rfType == "json_object") {
            return "[Structured Output Requirement]\nYour final non-thinking response MUST be a single valid JSON object with no extra prose or markdown fences."
        }
        if (rfType == "json_schema") {
            val js = responseFormat.optJSONObject("json_schema") ?: responseFormat
            val schema = js.optJSONObject("schema") ?: return ""
            val name = js.optStringOrNull("name") ?: "response"
            return "[Structured Output Requirement: $name]\nYour final non-thinking response MUST strictly conform to this JSON Schema and output ONLY valid JSON:\n$schema"
        }
        return ""
    }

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

    private fun cleanSchemaForPrompt(schema: JSONObject?, slim: Boolean = false, depth: Int = 0): JSONObject {
        val cleaned = JSONObject()
        if (schema == null) return cleaned
        val dropKeys = if (slim) setOf("\$schema", "\$id", "\$comment", "title", "examples") else setOf("\$schema", "\$id", "\$comment")
        val keys = schema.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            if (k in dropKeys) continue
            val v = schema.get(k)
            when {
                slim && k == "description" && v is String && v.length > 180 ->
                    cleaned.put(k, v.take(180).trimEnd() + "...")
                slim && v is JSONObject && depth < 6 ->
                    cleaned.put(k, cleanSchemaForPrompt(v, slim = true, depth = depth + 1))
                slim && v is JSONArray && depth < 6 -> {
                    val newArr = JSONArray()
                    for (i in 0 until v.length()) {
                        val item = v.get(i)
                        newArr.put(if (item is JSONObject) cleanSchemaForPrompt(item, slim = true, depth = depth + 1) else item)
                    }
                    cleaned.put(k, newArr)
                }
                else -> cleaned.put(k, v)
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
        val slim = tools.size > 12
        val toolDefs = ArrayList<String>(tools.size)

        for (t in tools) {
            val fn = t.resolvedFunction()
            val desc = if (slim && fn.description.length > 360) fn.description.take(360).trimEnd() + "..." else fn.description
            val toolInfo = JSONObject()
            toolInfo.put("name", fn.name)
            toolInfo.put("description", desc)
            toolInfo.put("parameters", cleanSchemaForPrompt(fn.parameters, slim = slim))
            if (fn.strict == true) toolInfo.put("strict", true)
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
