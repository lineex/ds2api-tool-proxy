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
   - Provide EVERY parameter listed in `"required"` and strictly obey `"enum"` allowed values.
   - Never fabricate file paths, URLs, or IDs that you haven't observed in context or tool outputs.
5. For string parameters, put the exact raw text inside <parameter> without extra surrounding quotes. For object or array parameters, put valid JSON inside <parameter>. For zero-argument tools, output <invoke name="tool_name"></invoke>.
6. If no tool call is required, answer directly in plain text without any <tool_calls>, <invoke>, or XML tool tags.{tool_choice_instruction}"""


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
            # OpenAI Chat: {"type": "function", "function": {"name": "..."}}
            # Responses API: {"type": "function", "name": "..."}
            target_fn = (
                (tool_choice.get("function") or {}).get("name")
                if isinstance(tool_choice.get("function"), dict)
                else tool_choice.get("name")
            )
            if target_fn:
                instruction = f"\nCRITICAL: You MUST specifically call the tool '{target_fn}' using <tool_calls>."
        elif tc_type == "tool":
            # Anthropic: {"type": "tool", "name": "..."}
            target_fn = tool_choice.get("name")
            if target_fn:
                instruction = f"\nCRITICAL: You MUST specifically call the tool '{target_fn}' using <tool_calls>."

    return instruction, disable_parallel


def _clean_schema_for_prompt(schema: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not isinstance(schema, dict):
        return {}
    cleaned = {k: v for k, v in schema.items() if k != "$schema"}
    return cleaned


def format_tools_as_xml_prompt(
    tools: List[Tool],
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None,
    parallel_tool_calls: Optional[bool] = None,
) -> str:
    tools_def = []
    compact = len(tools) > 6

    for t in tools:
        fn = t.get_function() if hasattr(t, "get_function") else t.function
        tool_info = {
            "name": fn.name,
            "description": fn.description or "",
            "parameters": _clean_schema_for_prompt(fn.parameters),
        }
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
