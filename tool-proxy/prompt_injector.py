import json
from typing import List, Optional, Union, Dict, Any, Tuple
from models import Tool

TOOL_SYSTEM_PROMPT_TEMPLATE = """You have access to the following tools:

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


_REASONING_MODEL_HINTS = (
    "reasoner", "r1", "thinking", "o1", "o3", "o4", "gpt-5", "sonnet-4", "opus-4", "v4",
)


def _normalize_effort(val: Optional[str]) -> Optional[str]:
    if not val:
        return None
    low = str(val).strip().lower()
    mapping = {
        "none": "none",
        "off": "none",
        "disabled": "none",
        "minimal": "low",
        "low": "low",
        "medium": "medium",
        "med": "medium",
        "default": "medium",
        "high": "high",
        "xhigh": "max",
        "max": "max",
        "very_high": "max",
    }
    return mapping.get(low)


def resolve_thinking_config(
    model: Optional[str] = None,
    reasoning_effort: Optional[str] = None,
    reasoning: Optional[Dict[str, Any]] = None,
    enable_thinking: Optional[bool] = None,
    thinking: Optional[Dict[str, Any]] = None,
    thinking_budget: Optional[int] = None,
    output_config: Optional[Dict[str, Any]] = None,
    config_thinking_mode: str = "auto",
    config_default_effort: str = "high",
) -> Tuple[bool, Optional[str], Optional[int]]:
    """
    Resolves unified thinking settings across OpenAI Chat, OpenAI Responses, Anthropic Messages,
    and global proxy configuration.
    Returns: (thinking_enabled, effort_level, budget_tokens)
    """
    default_eff = _normalize_effort(config_default_effort) or "high"
    if default_eff == "none":
        default_eff = "medium"

    budget = thinking_budget if (isinstance(thinking_budget, int) and thinking_budget > 0) else None
    req_effort: Optional[str] = None
    explicit_state: Optional[bool] = None

    # 1. Explicit Anthropic `thinking` object
    if isinstance(thinking, dict):
        t_type = str(thinking.get("type", "")).strip().lower()
        if isinstance(thinking.get("budget_tokens"), int) and thinking["budget_tokens"] > 0:
            budget = thinking["budget_tokens"]
        if t_type == "disabled":
            explicit_state = False
        elif t_type in ("enabled", "adaptive"):
            explicit_state = True
            if budget:
                if budget >= 24000:
                    req_effort = "max"
                elif budget >= 10000:
                    req_effort = "high"
                elif budget >= 3000:
                    req_effort = "medium"
                else:
                    req_effort = "low"

    # 2. Anthropic `output_config.effort`
    if isinstance(output_config, dict) and output_config.get("effort"):
        eff = _normalize_effort(output_config.get("effort"))
        if eff == "none":
            explicit_state = False
        elif eff:
            req_effort = eff
            if explicit_state is None:
                explicit_state = True

    # 3. OpenAI Chat `reasoning_effort` or Responses `reasoning: {"effort": ...}`
    raw_eff = reasoning_effort
    if not raw_eff and isinstance(reasoning, dict):
        raw_eff = reasoning.get("effort")
    if raw_eff:
        eff = _normalize_effort(raw_eff)
        if eff == "none":
            explicit_state = False
        elif eff:
            req_effort = eff
            explicit_state = True

    # 4. DeepSeek / Qwen / vLLM `enable_thinking`
    if enable_thinking is False:
        explicit_state = False
    elif enable_thinking is True:
        explicit_state = True

    # Apply explicit per-request setting first
    if explicit_state is False:
        return False, None, None
    if explicit_state is True:
        return True, req_effort or default_eff, budget

    # Fall back to global proxy config mode
    mode = (config_thinking_mode or "auto").strip().lower()
    if mode == "off":
        return False, None, None
    if mode == "always":
        return True, default_eff, budget

    # mode == "auto": activate enhanced thinking guidance for reasoning-oriented models
    m_low = (model or "").strip().lower()
    if any(h in m_low for h in _REASONING_MODEL_HINTS):
        return True, default_eff, budget

    return False, None, None


def build_thinking_prompt(
    effort: str = "high",
    has_tools: bool = False,
    budget_tokens: Optional[int] = None,
) -> str:
    eff = _normalize_effort(effort) or "high"
    if eff == "low":
        depth_guide = "Think concisely inside <think>...</think> to check key constraints, then output your response."
    elif eff == "medium":
        depth_guide = (
            "Reason step by step inside <think>...</think> to analyze requirements, verify key assumptions, "
            "and catch edge cases before answering."
        )
    elif eff == "max":
        depth_guide = (
            "Perform thorough, deep analytical reasoning inside <think>...</think>: decompose the problem into "
            "sub-goals, examine hidden edge cases and failure modes, verify facts/invariants against the provided "
            "context, evaluate alternatives, and double-check every detail before producing your final output."
        )
    else:  # high
        depth_guide = (
            "Perform structured deep reasoning inside <think>...</think>: break down multi-step requirements, "
            "cross-check constraints and edge cases against the context, and verify accuracy before responding."
        )

    budget_hint = f" Target reasoning depth budget: up to ~{budget_tokens} tokens." if budget_tokens else ""
    tool_hint = (
        " CRITICAL: Always close </think> cleanly BEFORE outputting <tool_calls>...</tool_calls>. "
        "Inside <think>, plan which exact tool(s) and required parameters you need; never place <tool_calls> inside <think>."
        if has_tools
        else " Always close </think> cleanly before your final answer."
    )
    return f"[Enhanced Reasoning Mode: effort={eff}]\n{depth_guide}{budget_hint}{tool_hint}"


def build_response_format_prompt(response_format: Optional[Dict[str, Any]]) -> str:
    if not isinstance(response_format, dict):
        return ""
    rf_type = str(response_format.get("type", "")).strip().lower()
    if rf_type == "json_object":
        return (
            "[Structured Output Requirement]\n"
            "Your final non-thinking response MUST be a single valid JSON object with no extra prose or markdown fences."
        )
    if rf_type == "json_schema":
        js = response_format.get("json_schema") or response_format
        schema = js.get("schema") if isinstance(js, dict) else None
        name = js.get("name", "response") if isinstance(js, dict) else "response"
        if isinstance(schema, dict):
            schema_str = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
            return (
                f"[Structured Output Requirement: {name}]\n"
                f"Your final non-thinking response MUST strictly conform to this JSON Schema and output ONLY valid JSON:\n{schema_str}"
            )
    return ""


def _parse_tool_choice(
    tool_choice: Optional[Union[str, Dict[str, Any]]],
    parallel_tool_calls: Optional[bool] = None,
) -> Tuple[str, bool]:
    disable_parallel = parallel_tool_calls is False
    instruction = ""

    if isinstance(tool_choice, str):
        tc_lower = tool_choice.strip().lower()
        if tc_lower in ("required", "any"):
            instruction = "\nCRITICAL: You MUST select and invoke at least one tool from the tools list above using <tool_calls>."
        elif tc_lower == "none":
            instruction = "\nCRITICAL: Do NOT invoke any tools. Respond directly in plain text."
    elif isinstance(tool_choice, dict):
        if tool_choice.get("disable_parallel_tool_use") is True:
            disable_parallel = True

        tc_type = str(tool_choice.get("type", "")).strip().lower()
        if tc_type in ("any", "required"):
            instruction = "\nCRITICAL: You MUST select and invoke at least one tool from the tools list above using <tool_calls>."
        elif tc_type == "none":
            instruction = "\nCRITICAL: Do NOT invoke any tools. Respond directly in plain text."
        elif tc_type == "function":
            target_fn = (
                (tool_choice.get("function") or {}).get("name")
                if isinstance(tool_choice.get("function"), dict)
                else tool_choice.get("name")
            )
            if target_fn:
                instruction = f"\nCRITICAL: You MUST specifically call the tool '{target_fn}' using <tool_calls>."
        elif tc_type == "tool":
            target_fn = tool_choice.get("name")
            if target_fn:
                instruction = f"\nCRITICAL: You MUST specifically call the tool '{target_fn}' using <tool_calls>."

    return instruction, disable_parallel


def _clean_schema_for_prompt(schema: Optional[Dict[str, Any]], slim: bool = False, depth: int = 0) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    drop_keys = {"$schema", "$id", "$comment"}
    if slim:
        drop_keys.update({"title", "examples"})
    out: Dict[str, Any] = {}
    for k, v in schema.items():
        if k in drop_keys:
            continue
        if slim and k == "description" and isinstance(v, str) and len(v) > 180:
            out[k] = v[:180].rstrip() + "..."
        elif slim and isinstance(v, dict) and depth < 6:
            out[k] = _clean_schema_for_prompt(v, slim=True, depth=depth + 1)
        elif slim and isinstance(v, list) and depth < 6:
            out[k] = [_clean_schema_for_prompt(x, slim=True, depth=depth + 1) if isinstance(x, dict) else x for x in v]
        else:
            out[k] = v
    return out


def format_tools_as_xml_prompt(
    tools: List[Tool],
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    parallel_tool_calls: Optional[bool] = None,
) -> str:
    tools_def = []
    compact = len(tools) > 6
    slim = len(tools) > 12

    for t in tools:
        fn = t.get_function() if hasattr(t, "get_function") else t.function
        desc = fn.description or ""
        if slim and len(desc) > 360:
            desc = desc[:360].rstrip() + "..."
        tool_info: Dict[str, Any] = {
            "name": fn.name,
            "description": desc,
            "parameters": _clean_schema_for_prompt(fn.parameters, slim=slim),
        }
        if getattr(fn, "strict", None) is True:
            tool_info["strict"] = True
        if compact:
            tools_def.append(json.dumps(tool_info, ensure_ascii=False, separators=(",", ":")))
        else:
            tools_def.append(json.dumps(tool_info, ensure_ascii=False, indent=2))

    tools_str = "\n".join(tools_def)
    tool_choice_instruction, disable_parallel = _parse_tool_choice(tool_choice, parallel_tool_calls)

    if disable_parallel:
        parallel_rule = "Invoke AT MOST ONE <invoke> block per turn."
    else:
        parallel_rule = "You may place multiple <invoke> blocks inside one <tool_calls>...</tool_calls> when calling multiple tools in parallel."

    return TOOL_SYSTEM_PROMPT_TEMPLATE.format(
        tools_definition=tools_str,
        parallel_rule=parallel_rule,
        tool_choice_instruction=tool_choice_instruction,
    )
