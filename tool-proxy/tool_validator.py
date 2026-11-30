import json
from typing import List, Dict, Any, Optional, Tuple
from models import Tool, ToolCall


def is_tool_choice_none(tool_choice: Any) -> bool:
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() == "none"
    if isinstance(tool_choice, dict):
        return str(tool_choice.get("type", "")).strip().lower() == "none"
    return False


def is_tool_choice_forcing_tool(tool_choice: Any) -> bool:
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() in ("required", "any")
    if isinstance(tool_choice, dict):
        t = str(tool_choice.get("type", "")).strip().lower()
        return t in ("required", "any", "function", "tool")
    return False


def get_forced_tool_name(tool_choice: Any) -> Optional[str]:
    if isinstance(tool_choice, dict):
        t = str(tool_choice.get("type", "")).strip().lower()
        if t == "function":
            fn = tool_choice.get("function")
            if isinstance(fn, dict) and fn.get("name"):
                return str(fn["name"])
            if tool_choice.get("name"):
                return str(tool_choice["name"])
        elif t == "tool" and tool_choice.get("name"):
            return str(tool_choice["name"])
    return None


def validate_tool_calls(
    tool_calls: List[ToolCall],
    tools: Optional[List[Tool]],
    tool_choice: Any = None,
) -> Tuple[bool, str]:
    """
    Validates parsed ToolCalls against declared tools and tool_choice constraints.
    Returns (is_valid, formatted_error_summary).
    """
    if not tools:
        return True, ""

    tool_map: Dict[str, Dict[str, Any]] = {}
    for t in tools:
        fn = t.get_function() if hasattr(t, "get_function") else t.function
        if fn and fn.name:
            tool_map[fn.name] = fn.parameters or {}

    if not tool_map:
        return True, ""

    errors: List[str] = []

    if is_tool_choice_none(tool_choice):
        if tool_calls:
            errors.append("tool_choice is 'none': you must NOT call any tools.")
        return len(errors) == 0, "\n".join(errors)

    forced_name = get_forced_tool_name(tool_choice)
    if forced_name:
        if not any(tc.function.name == forced_name for tc in tool_calls):
            errors.append(f"tool_choice requires calling the tool '{forced_name}'.")
    elif is_tool_choice_forcing_tool(tool_choice):
        if not tool_calls:
            avail = ", ".join(list(tool_map.keys())[:25])
            errors.append(f"tool_choice is required: you MUST invoke at least one tool from [{avail}].")

    for tc in tool_calls:
        fn_name = tc.function.name
        if fn_name not in tool_map:
            avail = ", ".join(list(tool_map.keys())[:25])
            errors.append(f"Unknown tool name '{fn_name}'. Available tools: [{avail}].")
            continue

        schema = tool_map[fn_name]
        raw_args = tc.function.arguments
        if isinstance(raw_args, dict):
            args = raw_args
        elif isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except Exception:
                errors.append(f"Tool '{fn_name}' has invalid JSON arguments.")
                continue
        else:
            args = {}

        if not isinstance(args, dict):
            errors.append(f"Tool '{fn_name}' arguments must be a JSON object.")
            continue

        props = schema.get("properties") if isinstance(schema, dict) else {}
        if "_raw" in args and isinstance(props, dict) and props:
            errors.append(f"Tool '{fn_name}' arguments failed parameter parsing; output valid <parameter name=\"...\"> XML tags.")
            continue

        required = schema.get("required") if isinstance(schema, dict) else []
        if isinstance(required, list):
            for req_key in required:
                if req_key not in args or args[req_key] is None:
                    errors.append(f"Tool '{fn_name}' is missing required parameter '{req_key}'.")

        if isinstance(props, dict):
            for k, v in args.items():
                p_schema = props.get(k)
                if isinstance(p_schema, dict):
                    enum_vals = p_schema.get("enum")
                    if isinstance(enum_vals, list) and enum_vals and v not in enum_vals:
                        errors.append(
                            f"Parameter '{k}' in tool '{fn_name}' has invalid value {v!r}; allowed enum values: {enum_vals}."
                        )

    return len(errors) == 0, "\n".join(errors)


def build_repair_messages(
    base_messages: List[Dict[str, Any]],
    raw_assistant_output: str,
    error_summary: str,
) -> List[Dict[str, Any]]:
    """Appends a concise self-correction feedback turn for upstream retry."""
    repaired = list(base_messages)
    assistant_preview = (raw_assistant_output or "").strip()
    if len(assistant_preview) > 4000:
        assistant_preview = assistant_preview[:4000] + "\n...[truncated]"
    if assistant_preview:
        repaired.append({"role": "assistant", "content": assistant_preview})

    correction_prompt = (
        "[System Tool-Call Validation Error]\n"
        f"{error_summary}\n\n"
        "Fix ALL errors above immediately. Output ONLY a valid <tool_calls>...</tool_calls> XML block "
        "with an exact tool name from <tools> and all required parameters properly formatted inside <parameter name=\"...\">...</parameter> tags."
    )
    if repaired and repaired[-1].get("role") == "user":
        repaired[-1] = {
            "role": "user",
            "content": str(repaired[-1].get("content", "")) + "\n\n" + correction_prompt,
        }
    else:
        repaired.append({"role": "user", "content": correction_prompt})
    return repaired
