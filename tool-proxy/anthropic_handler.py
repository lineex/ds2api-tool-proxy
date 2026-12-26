import uuid
import json
from typing import List, Dict, Any, AsyncGenerator, Optional, Tuple
from config import config
from models import Tool, ToolFunction, ChatMessage, ToolCall
from message_converter import (
    convert_messages,
    serialize_param_value,
    extract_text_from_content,
    _escape_nested_tool_response_tags,
)
from prompt_injector import resolve_thinking_config
from tool_parser import strip_all_tool_tags
from tool_validator import is_tool_choice_none
from web_search_executor import BUILTIN_WEBSEARCH_TOOLS
from agent_loop import iter_agent_events, lines_to_events
from proxy import build_upstream_urls, map_model_name, _extract_chunk_fields, compute_effective_max_tokens
from http_client import stream_upstream_lines, get_effective_input_cap
from context_manager import estimate_tokens, estimate_messages_tokens
from metrics import metrics, proxy_log

ANTHROPIC_ARG_CHUNK_SIZE = 4096


def generate_anthropic_id(prefix: str = "msg") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def convert_anthropic_tools_to_openai(anthropic_tools: List[Dict[str, Any]]) -> List[Tool]:
    openai_tools = []
    for at in anthropic_tools:
        if not isinstance(at, dict):
            continue
        t_type = str(at.get("type") or "").lower()
        name = at.get("name") or at.get("type") or "unknown_tool"
        desc = at.get("description") or ""
        schema = at.get("input_schema") or at.get("parameters")
        if not schema:
            if "web_search" in t_type or name == "web_search":
                desc = desc or "Search the web for information."
                schema = {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
            elif "web_fetch" in t_type or name == "web_fetch":
                desc = desc or "Fetch webpage content by URL."
                schema = {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}
            elif "bash" in t_type:
                desc = desc or "Execute a bash shell command."
                schema = {"type": "object", "properties": {"command": {"type": "string"}, "restart": {"type": "boolean"}}, "required": ["command"]}
            elif "text_editor" in t_type or "str_replace" in name:
                desc = desc or "View, create, or edit files with string replacements."
                schema = {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string", "enum": ["view", "create", "str_replace", "insert", "undo_edit"]},
                        "path": {"type": "string"},
                        "file_text": {"type": "string"},
                        "old_str": {"type": "string"},
                        "new_str": {"type": "string"},
                        "insert_line": {"type": "integer"},
                        "view_range": {"type": "array", "items": {"type": "integer"}},
                    },
                    "required": ["command", "path"],
                }
            elif "computer" in t_type:
                desc = desc or "Control computer GUI actions."
                schema = {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string"},
                        "coordinate": {"type": "array", "items": {"type": "integer"}},
                        "text": {"type": "string"},
                    },
                    "required": ["action"],
                }
            elif "memory" in t_type:
                desc = desc or "Read or write persistent memory files."
                schema = {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "path": {"type": "string"},
                        "file_text": {"type": "string"},
                    },
                    "required": ["command"],
                }
            else:
                schema = {"type": "object", "properties": {}}
        openai_tools.append(
            Tool(
                type="function",
                function=ToolFunction(
                    name=name,
                    description=desc,
                    parameters=schema,
                    strict=at.get("strict"),
                ),
            )
        )
    return openai_tools


def convert_anthropic_messages(
    messages: List[Dict[str, Any]],
    system: Optional[Any] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
    converted = []
    tool_id_to_name: Dict[str, str] = {}

    system_text = ""
    if isinstance(system, str):
        system_text = system
    elif isinstance(system, list):
        system_parts = []
        for s in system:
            if isinstance(s, dict) and s.get("type") == "text":
                system_parts.append(s.get("text", ""))
            elif isinstance(s, str):
                system_parts.append(s)
        system_text = "\n".join(system_parts)

    if system_text:
        converted.append({"role": "system", "content": system_text})

    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")

        if isinstance(content, str):
            converted.append({"role": role, "content": content})
        elif isinstance(content, list):
            text_blocks = []
            tool_use_invokes = []

            for block in content:
                if isinstance(block, str):
                    text_blocks.append(block)
                    continue
                if not isinstance(block, dict):
                    continue
                b_type = block.get("type")
                if b_type == "text":
                    text_blocks.append(block.get("text", ""))
                elif b_type in ("thinking", "redacted_thinking"):
                    continue
                elif b_type in ("tool_use", "server_tool_use", "mcp_tool_use"):
                    t_id = block.get("id", "")
                    t_name = block.get("name", "")
                    if t_id and t_name:
                        tool_id_to_name[t_id] = t_name
                    t_input = block.get("input", {})
                    param_strs = []
                    if isinstance(t_input, dict):
                        for k, v in t_input.items():
                            param_strs.append(f'<parameter name="{k}">{serialize_param_value(v)}</parameter>')
                    elif t_input is not None:
                        param_strs.append(f'<parameter name="_input">{serialize_param_value(t_input)}</parameter>')
                    params_body = "\n".join(param_strs)
                    if params_body:
                        tool_use_invokes.append(f'<invoke name="{t_name}">\n{params_body}\n</invoke>')
                    else:
                        tool_use_invokes.append(f'<invoke name="{t_name}"></invoke>')
                elif b_type in ("tool_result", "web_search_tool_result", "web_fetch_tool_result", "mcp_tool_result"):
                    t_id = block.get("tool_use_id", "")
                    t_name = tool_id_to_name.get(t_id, b_type.replace("_tool_result", "") if b_type != "tool_result" else "unknown_tool")
                    res_content = extract_text_from_content(block.get("content", ""))
                    res_content = _escape_nested_tool_response_tags(res_content)
                    err_attr = ' status="error"' if block.get("is_error") else ""
                    tool_res_xml = f'<tool_response name="{t_name}" id="{t_id}"{err_attr}>\n{res_content}\n</tool_response>'
                    text_blocks.append(tool_res_xml)
                elif b_type == "document":
                    src = block.get("source") or {}
                    if isinstance(src, dict) and isinstance(src.get("data"), str) and str(src.get("media_type", "")).startswith("text/"):
                        title = block.get("title") or "Document"
                        text_blocks.append(f"[Document: {title}]\n{src['data']}")
                    else:
                        text_blocks.append("[Document]")
                elif b_type == "image":
                    text_blocks.append("[Image]")

            if tool_use_invokes:
                xml_block = "<tool_calls>\n" + "\n".join(tool_use_invokes) + "\n</tool_calls>"
                text_blocks.append(xml_block)

            converted.append({"role": role, "content": "\n".join([t for t in text_blocks if t is not None])})

    return converted, tool_id_to_name


def handle_anthropic_count_tokens(body: Dict[str, Any]) -> Dict[str, int]:
    """CJK + code aware token estimator for Claude Code /v1/messages/count_tokens."""
    raw_messages = body.get("messages", [])
    raw_system = body.get("system")
    raw_tools = body.get("tools", [])
    total = estimate_tokens(raw_system) + estimate_tokens(raw_messages) + estimate_tokens(raw_tools)
    return {"input_tokens": max(1, total)}


async def handle_anthropic_messages(body: Dict[str, Any], auth_header: Optional[str] = None):
    model = body.get("model", config.default_model)
    target_model = map_model_name(model)
    raw_messages = body.get("messages", [])
    raw_system = body.get("system")
    raw_tools = body.get("tools", [])
    raw_tool_choice = body.get("tool_choice")
    raw_thinking = body.get("thinking")
    raw_output_config = body.get("output_config")
    stream = body.get("stream", False)

    parallel_tool_calls: Optional[bool] = None
    if isinstance(raw_tool_choice, dict) and raw_tool_choice.get("disable_parallel_tool_use") is True:
        parallel_tool_calls = False

    openai_tools = convert_anthropic_tools_to_openai(raw_tools) if raw_tools else []
    has_client_tools = bool(openai_tools)
    builtin_websearch_active = (
        not has_client_tools
        and bool(getattr(config, "enable_builtin_websearch", False))
        and not is_tool_choice_none(raw_tool_choice)
    )
    effective_tools = openai_tools or (BUILTIN_WEBSEARCH_TOOLS if builtin_websearch_active else [])

    thinking_enabled, thinking_effort, thinking_budget = resolve_thinking_config(
        model=model,
        thinking=raw_thinking if isinstance(raw_thinking, dict) else None,
        output_config=raw_output_config if isinstance(raw_output_config, dict) else None,
        config_thinking_mode=getattr(config, "thinking_mode", "auto"),
        config_default_effort=getattr(config, "default_reasoning_effort", "high"),
    )

    metrics.record_request(
        protocol="anthropic",
        model=model,
        stream=bool(stream),
        tools_count=len(openai_tools),
        thinking_effort=thinking_effort if thinking_enabled else "off",
    )
    proxy_log(
        f"[Anthropic] Messages request -> Model: {model}, Stream: {stream}, "
        f"Tools: {len(openai_tools)}, Thinking: {thinking_effort if thinking_enabled else 'off'}"
    )

    upstream_url, fallback_url = build_upstream_urls(config.upstream_base_url)

    ctx_limit = max(8192, int(getattr(config, "context_length", 1048576) or 1048576))
    soft_input_cap, _ = get_effective_input_cap(upstream_url, target_model, max(4096, ctx_limit - 8192))

    converted_msgs, _ = convert_anthropic_messages(raw_messages, raw_system)
    chat_msgs = [ChatMessage(role=m["role"], content=m["content"]) for m in converted_msgs]
    final_msgs = convert_messages(
        chat_msgs,
        tools=effective_tools,
        tool_choice=raw_tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        thinking_enabled=thinking_enabled,
        thinking_effort=thinking_effort,
        thinking_budget=thinking_budget,
        enable_context_compression=bool(getattr(config, "enable_context_compression", True)),
        max_input_tokens=soft_input_cap,
    )

    headers = {"Content-Type": "application/json"}
    if config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    elif auth_header:
        headers["Authorization"] = auth_header

    requested_max = body.get("max_tokens")
    payload: Dict[str, Any] = {
        "model": target_model,
        "messages": final_msgs,
        "temperature": body.get("temperature"),
        "top_p": body.get("top_p"),
        "max_tokens": compute_effective_max_tokens(final_msgs, requested_max),
        "stop": body.get("stop_sequences"),
        "stream": True,
    }
    if thinking_enabled and thinking_effort and isinstance(raw_thinking, dict):
        payload["reasoning_effort"] = "high" if thinking_effort == "max" else thinking_effort
    payload = {k: v for k, v in payload.items() if v is not None}

    est_input_tokens = estimate_messages_tokens(final_msgs)

    events_gen = iter_agent_events(
        upstream_url=upstream_url,
        fallback_url=fallback_url,
        payload=payload,
        headers=headers,
        stream_fn=stream_upstream_lines,
        extract_chunk_fn=_extract_chunk_fields,
        compute_max_tokens_fn=compute_effective_max_tokens,
        has_client_tools=has_client_tools,
        tools=openai_tools,
        tool_choice=raw_tool_choice,
        requested_max_tokens=requested_max,
        builtin_websearch_active=builtin_websearch_active,
    )

    if not stream:
        return await _assemble_anthropic_from_events(events_gen, model, bool(effective_tools), est_input_tokens=est_input_tokens)

    return _render_anthropic_stream(events_gen, model, est_input_tokens=est_input_tokens)


async def _assemble_anthropic_from_events(
    events_gen: AsyncGenerator[Tuple[str, Any], None],
    model: str,
    has_tools: bool,
    est_input_tokens: int = 20,
) -> Dict[str, Any]:
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    parsed_tcs: List[ToolCall] = []
    final_finish = "stop"
    usage_data: Dict[str, Any] = {}

    async for kind, val in events_gen:
        if kind == "meta":
            if val.get("usage"):
                usage_data = val["usage"]
        elif kind == "ping":
            continue
        elif kind == "reasoning":
            reasoning_parts.append(val)
        elif kind == "text":
            content_parts.append(val)
        elif kind == "tool_calls":
            parsed_tcs.extend(val)
        elif kind == "finish":
            final_finish = val
        elif kind == "error":
            raise val

    final_reasoning = "".join(reasoning_parts).strip()
    clean_text = "".join(content_parts)
    if has_tools and clean_text:
        clean_text = strip_all_tool_tags(clean_text)

    anthropic_content = []
    if final_reasoning:
        anthropic_content.append({"type": "thinking", "thinking": final_reasoning, "signature": "proxy_verified"})

    if clean_text:
        anthropic_content.append({"type": "text", "text": clean_text})

    stop_reason = "end_turn"
    if parsed_tcs:
        stop_reason = "tool_use"
        for tc in parsed_tcs:
            try:
                args_dict = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
            except Exception:
                args_dict = {}
            if not isinstance(args_dict, dict):
                args_dict = {"value": args_dict}
            anthropic_content.append({
                "type": "tool_use",
                "id": tc.id,
                "name": tc.function.name,
                "input": args_dict,
            })
    elif final_finish == "length":
        stop_reason = "max_tokens"

    if not anthropic_content:
        anthropic_content.append({"type": "text", "text": ""})

    prompt_tokens = usage_data.get("prompt_tokens") or est_input_tokens or 20
    completion_tokens = usage_data.get("completion_tokens") or max(
        1, (len(clean_text) + len(final_reasoning) + len(json.dumps(anthropic_content, ensure_ascii=False))) // 3
    )
    metrics.record_usage(prompt_tokens, completion_tokens)

    return {
        "id": generate_anthropic_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": anthropic_content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": prompt_tokens,
            "output_tokens": completion_tokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        },
    }


async def _render_anthropic_stream(
    events_gen: AsyncGenerator[Tuple[str, Any], None],
    model: str,
    est_input_tokens: int = 10,
) -> AsyncGenerator[str, None]:
    msg_id = generate_anthropic_id("msg")

    start_evt = {
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": est_input_tokens,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        },
    }
    yield f"event: message_start\ndata: {json.dumps(start_evt, ensure_ascii=False)}\n\n"

    block_index = 0
    active_block: Optional[str] = None
    total_chars = 0
    final_finish = "stop"
    has_tool_use = False
    usage_data: Dict[str, Any] = {}

    def close_active_block() -> List[str]:
        nonlocal active_block, block_index
        out: List[str] = []
        if active_block is not None:
            if active_block == "thinking":
                out.append(f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'signature_delta', 'signature': 'proxy_verified'}})}\n\n")
            out.append(f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_index})}\n\n")
            block_index += 1
            active_block = None
        return out

    async for kind, val in events_gen:
        if kind == "meta":
            if val.get("usage"):
                usage_data = val["usage"]
        elif kind == "ping":
            yield f"event: ping\ndata: {json.dumps({'type': 'ping'})}\n\n"
        elif kind == "reasoning":
            total_chars += len(val)
            if active_block != "thinking":
                for s in close_active_block():
                    yield s
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_index, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
                active_block = "thinking"
            yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'thinking_delta', 'thinking': val}}, ensure_ascii=False)}\n\n"

        elif kind == "text":
            total_chars += len(val)
            if active_block != "text":
                for s in close_active_block():
                    yield s
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                active_block = "text"
            yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'text_delta', 'text': val}}, ensure_ascii=False)}\n\n"

        elif kind == "tool_calls":
            has_tool_use = True
            for s in close_active_block():
                yield s
            for tc in val:
                try:
                    args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
                except Exception:
                    args = {}
                if not isinstance(args, dict):
                    args = {"value": args}
                args_json = json.dumps(args, ensure_ascii=False)
                total_chars += len(args_json)
                tool_use_id = tc.id
                yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_index, 'content_block': {'type': 'tool_use', 'id': tool_use_id, 'name': tc.function.name, 'input': {}}})}\n\n"
                if len(args_json) <= ANTHROPIC_ARG_CHUNK_SIZE:
                    yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'input_json_delta', 'partial_json': args_json}}, ensure_ascii=False)}\n\n"
                else:
                    for pos in range(0, len(args_json), ANTHROPIC_ARG_CHUNK_SIZE):
                        piece = args_json[pos : pos + ANTHROPIC_ARG_CHUNK_SIZE]
                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'input_json_delta', 'partial_json': piece}}, ensure_ascii=False)}\n\n"
                yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': block_index})}\n\n"
                block_index += 1

        elif kind == "finish":
            final_finish = val

        elif kind == "error":
            if total_chars == 0 and not has_tool_use:
                err_txt = f"[代理服务提示: 上游处理异常: {val}]"
                if active_block != "text":
                    for s in close_active_block():
                        yield s
                    yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': block_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
                    active_block = "text"
                yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': block_index, 'delta': {'type': 'text_delta', 'text': err_txt}}, ensure_ascii=False)}\n\n"

    for s in close_active_block():
        yield s

    stop_reason = "end_turn"
    if has_tool_use:
        stop_reason = "tool_use"
    elif final_finish == "length":
        stop_reason = "max_tokens"

    in_tokens = usage_data.get("prompt_tokens") or est_input_tokens or 10
    out_tokens = usage_data.get("completion_tokens") or max(1, total_chars // 3)
    metrics.record_usage(in_tokens, out_tokens)
    yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': {'output_tokens': out_tokens}})}\n\n"
    yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n"


async def stream_anthropic_messages(
    lines_gen: AsyncGenerator[str, None],
    model: str,
    has_tools: bool,
    tools: Optional[List[Tool]] = None,
    tool_choice: Any = None,
) -> AsyncGenerator[str, None]:
    evts = lines_to_events(lines_gen, _extract_chunk_fields, has_tools, tools=tools, tool_choice=tool_choice)
    async for out in _render_anthropic_stream(evts, model):
        yield out
