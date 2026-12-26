import json
import re
from typing import List, Dict, Any, Union, Optional
from models import ChatMessage, Tool
from prompt_injector import (
    format_tools_as_xml_prompt,
    build_thinking_prompt,
    build_response_format_prompt,
)
from context_manager import compact_messages_for_context, strip_oversized_base64
from metrics import metrics, proxy_log


def serialize_param_value(val: Any) -> str:
    """Serializes a parameter value into clean XML/JSON-compatible text."""
    if isinstance(val, bool):
        return "true" if val else "false"
    elif val is None:
        return "null"
    elif isinstance(val, (dict, list)):
        return json.dumps(val, ensure_ascii=False)
    else:
        return str(val)


def extract_text_from_content(content: Union[str, List[Any], Any]) -> str:
    """Extracts text from string, structured content lists, or dict items."""
    if content is None or content == "":
        return ""
    if isinstance(content, str):
        return strip_oversized_base64(content)
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(strip_oversized_base64(p))
            elif isinstance(p, dict):
                p_type = p.get("type", "")
                if "text" in p and isinstance(p["text"], str):
                    parts.append(strip_oversized_base64(p["text"]))
                elif p_type == "tool_reference" and p.get("tool_name"):
                    parts.append(f"[Tool Reference: {p['tool_name']}]")
                elif p_type in ("image", "image_url", "input_image", "audio", "input_audio", "video"):
                    parts.append(f"[{p_type.replace('_', ' ').title()}]")
                elif p_type in ("document", "file", "input_file"):
                    src = p.get("source") or {}
                    if isinstance(src, dict) and isinstance(src.get("data"), str) and src.get("media_type", "").startswith("text/"):
                        parts.append(strip_oversized_base64(src["data"]))
                    else:
                        title = p.get("title") or p.get("filename") or "Document"
                        parts.append(f"[Document: {title}]")
                else:
                    try:
                        dumped = strip_oversized_base64(json.dumps(p, ensure_ascii=False))
                        if len(dumped) > 8000 and ("base64" in dumped.lower() or "file_data" in dumped.lower()):
                            parts.append(f"[{p_type or 'Media'} payload omitted]")
                        else:
                            parts.append(dumped)
                    except Exception:
                        parts.append(str(p))
            else:
                parts.append(strip_oversized_base64(str(p)))
        return "\n".join(parts)
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return strip_oversized_base64(content["text"])
        return strip_oversized_base64(json.dumps(content, ensure_ascii=False))
    return strip_oversized_base64(str(content))


def _escape_nested_tool_response_tags(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"</\s*tool_response\s*>", "&lt;/tool_response&gt;", text, flags=re.IGNORECASE)


def convert_messages(
    messages: List[ChatMessage],
    tools: Optional[List[Tool]] = None,
    tool_choice: Any = None,
    parallel_tool_calls: Optional[bool] = None,
    thinking_enabled: bool = False,
    thinking_effort: Optional[str] = None,
    thinking_budget: Optional[int] = None,
    response_format: Optional[Dict[str, Any]] = None,
    enable_context_compression: Optional[bool] = None,
    max_input_tokens: Optional[int] = None,
) -> List[Dict[str, Any]]:
    converted: List[Dict[str, Any]] = []

    # Map tool_call_id to function name so role="tool" messages can reference the tool name
    tool_id_to_name: Dict[str, str] = {}
    for msg in messages:
        if msg.tool_calls:
            for tc in msg.tool_calls:
                if tc.id:
                    tool_id_to_name[tc.id] = tc.function.name

    i = 0
    while i < len(messages):
        msg = messages[i]
        role = msg.role
        if role == "developer":
            role = "system"
        content = extract_text_from_content(msg.content)

        if role == "assistant" and msg.tool_calls:
            xml_invokes = []
            for tc in msg.tool_calls:
                fn_name = tc.function.name
                raw_args = tc.function.arguments
                if isinstance(raw_args, dict):
                    args = raw_args
                elif isinstance(raw_args, str):
                    try:
                        args = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        args = {"_raw": raw_args} if raw_args.strip() else {}
                else:
                    args = {}

                param_strs = []
                if isinstance(args, dict):
                    for k, v in args.items():
                        param_strs.append(f'<parameter name="{k}">{serialize_param_value(v)}</parameter>')
                elif args:
                    param_strs.append(f'<parameter name="_value">{serialize_param_value(args)}</parameter>')
                params_body = "\n".join(param_strs)
                if params_body:
                    xml_invokes.append(f'<invoke name="{fn_name}">\n{params_body}\n</invoke>')
                else:
                    xml_invokes.append(f'<invoke name="{fn_name}"></invoke>')

            xml_block = "<tool_calls>\n" + "\n".join(xml_invokes) + "\n</tool_calls>"
            final_content = (content + "\n" + xml_block).strip() if content else xml_block
            converted.append({"role": "assistant", "content": final_content})
            i += 1

        elif role == "tool":
            tool_responses = []
            while i < len(messages) and messages[i].role == "tool":
                curr_msg = messages[i]
                c_text = _escape_nested_tool_response_tags(extract_text_from_content(curr_msg.content))
                t_name = tool_id_to_name.get(curr_msg.tool_call_id or "", curr_msg.name or "unknown_tool")
                call_id_attr = f' id="{curr_msg.tool_call_id}"' if curr_msg.tool_call_id else ""
                tool_responses.append(f'<tool_response name="{t_name}"{call_id_attr}>\n{c_text}\n</tool_response>')
                i += 1

            merged_content = "\n".join(tool_responses)
            converted.append({"role": "user", "content": merged_content})

        else:
            converted.append({"role": role, "content": content})
            i += 1

    # Merge consecutive same-role messages and consolidate all system messages at index 0
    system_parts: List[str] = []
    non_system: List[Dict[str, Any]] = []
    for m in converted:
        if m["role"] == "system":
            if m["content"]:
                system_parts.append(m["content"])
        else:
            if non_system and non_system[-1]["role"] == m["role"]:
                prev = non_system[-1]["content"]
                curr = m["content"]
                if prev and curr:
                    non_system[-1]["content"] = prev + "\n\n" + curr
                elif curr:
                    non_system[-1]["content"] = curr
            else:
                non_system.append(m)

    final_msgs: List[Dict[str, Any]] = []
    if system_parts:
        final_msgs.append({"role": "system", "content": "\n\n".join(system_parts)})
    final_msgs.extend(non_system)

    extra_system_sections: List[str] = []

    # 1. Inject tool system prompt if tools exist (skip if already injected)
    if tools:
        has_injected_tools = bool(
            final_msgs
            and final_msgs[0]["role"] == "system"
            and "<tools>" in final_msgs[0]["content"]
            and "</tools>" in final_msgs[0]["content"]
        )
        if not has_injected_tools:
            extra_system_sections.append(
                format_tools_as_xml_prompt(
                    tools,
                    tool_choice=tool_choice,
                    parallel_tool_calls=parallel_tool_calls,
                )
            )

    # 2. Inject effort-calibrated thinking guidance if enabled
    if thinking_enabled and thinking_effort:
        has_thinking_guide = bool(
            final_msgs
            and final_msgs[0]["role"] == "system"
            and "[Enhanced Reasoning Mode:" in final_msgs[0]["content"]
        )
        if not has_thinking_guide:
            extra_system_sections.append(
                build_thinking_prompt(
                    effort=thinking_effort,
                    has_tools=bool(tools),
                    budget_tokens=thinking_budget,
                )
            )

    # 3. Inject structured JSON output guidance if json_schema / json_object requested
    if response_format:
        rf_prompt = build_response_format_prompt(response_format)
        if rf_prompt:
            extra_system_sections.append(rf_prompt)

    if extra_system_sections:
        addon = "\n\n".join(extra_system_sections)
        if final_msgs and final_msgs[0]["role"] == "system":
            final_msgs[0]["content"] = (final_msgs[0]["content"] + "\n\n" + addon).strip()
        else:
            final_msgs.insert(0, {"role": "system", "content": addon})

    # 4. Proactive long-context compaction if input approaches configured context ceiling
    if enable_context_compression and max_input_tokens and max_input_tokens > 0:
        final_msgs, was_compacted = compact_messages_for_context(final_msgs, max_input_tokens=max_input_tokens)
        if was_compacted:
            metrics.inc("context_compressions")
            proxy_log(f"[ContextManager] Proactively compacted long conversation to fit <= {max_input_tokens} input tokens.")

    return final_msgs
