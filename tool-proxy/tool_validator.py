import json
import re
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


_MALFORMED_TOOL_ATTEMPT_RE = re.compile(
    r"(?:<\s*(?:[|｜]DSML[|｜])?(?:tool_calls?|function_calls?|invoke)\b"
    r"|<\s*function\s*="
    r"|<[|｜]\s*tool[\s_▁]*call"
    r"|\[TOOL_CALLS\])",
    re.IGNORECASE,
)


def looks_like_malformed_tool_attempt(raw_text: str) -> bool:
    """
    Returns True when the model clearly attempted to emit a tool call envelope
    but produced broken/unparseable XML/JSON syntax.
    """
    if not raw_text:
        return False
    # Ignore if the text is only a markdown tutorial mentioning tags inside normal prose?
    # Only flag when explicit tool call markers appear without normal closing/parsing.
    return bool(_MALFORMED_TOOL_ATTEMPT_RE.search(raw_text))


def _matches_json_type(value: Any, expected: str) -> bool:
    t = expected.lower()
    if t == "null":
        return value is None
    if t == "string":
        return isinstance(value, str)
    if t == "boolean":
        return isinstance(value, bool)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if t == "array":
        return isinstance(value, list)
    if t == "object":
        return isinstance(value, dict)
    return True


def _validate_value_against_prop_schema(
    fn_name: str,
    param_key: str,
    value: Any,
    prop_schema: Dict[str, Any],
) -> Optional[str]:
    if not isinstance(prop_schema, dict):
        return None

    # 1. Enum validation
    enum_vals = prop_schema.get("enum")
    if isinstance(enum_vals, list) and enum_vals and value not in enum_vals:
        return (
            f"Parameter '{param_key}' in tool '{fn_name}' has invalid value {value!r}; "
            f"allowed enum values: {enum_vals}."
        )

    # 2. Type / union type validation
    declared_type = prop_schema.get("type")
    if isinstance(declared_type, str):
        if value is not None and not _matches_json_type(value, declared_type):
            return (
                f"Parameter '{param_key}' in tool '{fn_name}' must be of type '{declared_type}', "
                f"got {type(value).__name__} ({value!r})."
            )
    elif isinstance(declared_type, list) and declared_type:
        if not any(_matches_json_type(value, str(t)) for t in declared_type):
            return (
                f"Parameter '{param_key}' in tool '{fn_name}' must match one of types {declared_type}, "
                f"got {type(value).__name__}."
            )
    else:
        for union_key in ("anyOf", "oneOf"):
            branches = prop_schema.get(union_key)
            if isinstance(branches, list) and branches:
                branch_types = [
                    str(b.get("type"))
                    for b in branches
                    if isinstance(b, dict) and isinstance(b.get("type"), str)
                ]
                if branch_types and not any(_matches_json_type(value, bt) for bt in branch_types):
                    return (
                        f"Parameter '{param_key}' in tool '{fn_name}' does not match allowed schema types {branch_types}."
                    )

    # 3. Numeric & collection bounds
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if isinstance(prop_schema.get("minimum"), (int, float)) and value < prop_schema["minimum"]:
            return f"Parameter '{param_key}' in tool '{fn_name}' must be >= {prop_schema['minimum']} (got {value})."
        if isinstance(prop_schema.get("maximum"), (int, float)) and value > prop_schema["maximum"]:
            return f"Parameter '{param_key}' in tool '{fn_name}' must be <= {prop_schema['maximum']} (got {value})."

    if isinstance(value, list):
        if isinstance(prop_schema.get("minItems"), int) and len(value) < prop_schema["minItems"]:
            return f"Parameter '{param_key}' in tool '{fn_name}' requires at least {prop_schema['minItems']} item(s)."

    if isinstance(value, str):
        if isinstance(prop_schema.get("minLength"), int) and len(value) < prop_schema["minLength"]:
            return f"Parameter '{param_key}' in tool '{fn_name}' requires minLength {prop_schema['minLength']}."

    return None


def validate_tool_calls(
    tool_calls: List[ToolCall],
    tools: Optional[List[Tool]],
    tool_choice: Any = None,
) -> Tuple[bool, str]:
    """
    Validates parsed ToolCalls against declared tools and tool_choice constraints
    (unknown tools, JSON validity, required fields, types, enums, numeric/array bounds).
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
            errors.append(
                f"Tool '{fn_name}' arguments failed parameter parsing; output valid <parameter name=\"...\"> XML tags."
            )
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
                    err = _validate_value_against_prop_schema(fn_name, k, v, p_schema)
                    if err:
                        errors.append(err)

    return len(errors) == 0, "\n".join(errors)


def build_repair_messages(
    base_messages: List[Dict[str, Any]],
    raw_assistant_output: str,
    error_summary: str,
    tools: Optional[List[Tool]] = None,
    failed_tool_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Appends a targeted self-correction feedback turn (including exact schema reminder) for upstream retry."""
    repaired = list(base_messages)
    assistant_preview = (raw_assistant_output or "").strip()
    if len(assistant_preview) > 4000:
        assistant_preview = assistant_preview[:4000] + "\n...[truncated]"
    if assistant_preview:
        repaired.append({"role": "assistant", "content": assistant_preview})

    schema_hint = ""
    if tools and failed_tool_names:
        wanted = set(failed_tool_names)
        matched_schemas = []
        for t in tools:
            fn = t.get_function() if hasattr(t, "get_function") else t.function
            if fn and fn.name in wanted:
                matched_schemas.append(
                    json.dumps(
                        {"name": fn.name, "parameters": fn.parameters or {}},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                )
        if matched_schemas:
            schema_hint = "\nRelevant tool schema(s):\n" + "\n".join(matched_schemas[:4]) + "\n"

    correction_prompt = (
        "[System Tool-Call Validation Error]\n"
        f"{error_summary}\n"
        f"{schema_hint}\n"
        "Fix ALL errors above immediately. Output ONLY a valid <tool_calls>...</tool_calls> XML block "
        "with an exact tool name from <tools> and all required parameters properly typed inside <parameter name=\"...\">...</parameter> tags."
    )
    if repaired and repaired[-1].get("role") == "user":
        repaired[-1] = {
            "role": "user",
            "content": str(repaired[-1].get("content", "")) + "\n\n" + correction_prompt,
        }
    else:
        repaired.append({"role": "user", "content": correction_prompt})
    return repaired
