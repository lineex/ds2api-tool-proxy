import time
import uuid
import json
from typing import Dict, Any, List, Optional, AsyncGenerator, Tuple
from fastapi import HTTPException
from config import config
from models import ChatCompletionRequest, ChatMessage, Tool, ToolFunction, ToolCall, FunctionCall
from message_converter import convert_messages
from prompt_injector import resolve_thinking_config
from tool_validator import is_tool_choice_none
from web_search_executor import BUILTIN_WEBSEARCH_TOOLS
from agent_loop import iter_agent_events, lines_to_events
from proxy import (
    handle_chat_completion,
    map_model_name,
    build_upstream_urls,
    build_clean_payload,
    compute_effective_max_tokens,
    _extract_chunk_fields,
)
from http_client import stream_upstream_lines, get_effective_input_cap
from context_manager import estimate_tokens, estimate_messages_tokens
from metrics import metrics, proxy_log

RESPONSE_STORE: Dict[str, Dict[str, Any]] = {}
RESPONSE_HISTORY: Dict[str, List[ChatMessage]] = {}
RESPONSE_INPUT_ITEMS: Dict[str, List[Dict[str, Any]]] = {}
MAX_STORE_SIZE = 500
RESPONSES_ARG_CHUNK_SIZE = 4096


def generate_response_id() -> str:
    return f"resp_{uuid.uuid4().hex[:20]}"


def _save_stored_response(
    resp_id: str,
    resp_obj: Dict[str, Any],
    messages: List[ChatMessage],
    raw_input_items: Optional[List[Dict[str, Any]]] = None,
):
    if len(RESPONSE_STORE) > MAX_STORE_SIZE:
        oldest_keys = list(RESPONSE_STORE.keys())[:100]
        for k in oldest_keys:
            RESPONSE_STORE.pop(k, None)
            RESPONSE_HISTORY.pop(k, None)
            RESPONSE_INPUT_ITEMS.pop(k, None)
    RESPONSE_STORE[resp_id] = resp_obj
    RESPONSE_HISTORY[resp_id] = list(messages)
    if raw_input_items is not None:
        RESPONSE_INPUT_ITEMS[resp_id] = list(raw_input_items)


def _normalize_text_format(text_cfg: Any) -> Optional[Dict[str, Any]]:
    """Converts Responses API `text.format` to Chat Completions `response_format`."""
    if not isinstance(text_cfg, dict):
        return None
    fmt = text_cfg.get("format")
    if not isinstance(fmt, dict):
        return None
    f_type = str(fmt.get("type", "")).strip().lower()
    if f_type == "json_object":
        return {"type": "json_object"}
    if f_type == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": fmt.get("name", "response"),
                "schema": fmt.get("schema", {}),
                "strict": fmt.get("strict", True),
            },
        }
    return None


def parse_tool_dict(t: Dict[str, Any]) -> Tool:
    if "function" in t and isinstance(t["function"], dict):
        fn_dict = t["function"]
        return Tool(
            type=t.get("type", "function"),
            function=ToolFunction(
                name=fn_dict.get("name") or t.get("name") or t.get("type", "tool"),
                description=fn_dict.get("description", ""),
                parameters=fn_dict.get("parameters") or {"type": "object", "properties": {}},
                strict=fn_dict.get("strict"),
            ),
        )
    else:
        t_type = str(t.get("type", "function"))
        t_name = t.get("name") or t_type or "tool"
        t_desc = t.get("description", "")
        t_params = t.get("parameters")
        if t_params is None:
            if t_type in ("web_search", "web_search_preview"):
                t_desc = t_desc or "Search the web for current information."
                t_params = {
                    "type": "object",
                    "properties": {"query": {"type": "string", "description": "Search query"}},
                    "required": ["query"],
                }
            elif t_type == "custom":
                t_desc = t_desc or f"Custom freeform tool {t_name}"
                t_params = {
                    "type": "object",
                    "properties": {"input": {"type": "string", "description": "Raw freeform input payload"}},
                    "required": ["input"],
                }
            elif t_type in ("shell", "local_shell"):
                t_desc = t_desc or "Execute a local shell command."
                t_params = {
                    "type": "object",
                    "properties": {
                        "command": {"type": "array", "items": {"type": "string"}},
                        "workdir": {"type": "string"},
                        "timeout_ms": {"type": "integer"},
                    },
                    "required": ["command"],
                }
        return Tool(
            type=t_type,
            function=ToolFunction(
                name=t_name,
                description=t_desc,
                parameters=t_params or {"type": "object", "properties": {}},
                strict=t.get("strict"),
            ),
        )


def parse_responses_input(input_data: Any, instructions: str = "") -> List[ChatMessage]:
    messages: List[ChatMessage] = []
    if instructions:
        messages.append(ChatMessage(role="system", content=instructions))

    if isinstance(input_data, str):
        messages.append(ChatMessage(role="user", content=input_data))
    elif isinstance(input_data, list):
        pending_tool_calls: List[ToolCall] = []

        def flush_pending_calls():
            nonlocal pending_tool_calls
            if pending_tool_calls:
                messages.append(ChatMessage(role="assistant", content=None, tool_calls=pending_tool_calls))
                pending_tool_calls = []

        for item in input_data:
            if isinstance(item, str):
                flush_pending_calls()
                messages.append(ChatMessage(role="user", content=item))
            elif isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "function_call":
                    call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                    fn_name = item.get("name", "")
                    fn_args = item.get("arguments", "{}")
                    if isinstance(fn_args, dict):
                        fn_args = json.dumps(fn_args, ensure_ascii=False)
                    tc = ToolCall(id=call_id, type="function", function=FunctionCall(name=fn_name, arguments=fn_args))
                    pending_tool_calls.append(tc)
                elif item_type == "custom_tool_call":
                    call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                    fn_name = item.get("name", "custom")
                    raw_in = item.get("input", "")
                    fn_args = json.dumps({"input": raw_in}, ensure_ascii=False)
                    pending_tool_calls.append(ToolCall(id=call_id, type="function", function=FunctionCall(name=fn_name, arguments=fn_args)))
                elif item_type == "local_shell_call":
                    call_id = item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}"
                    action = item.get("action") or {}
                    fn_args = json.dumps(action if isinstance(action, dict) else {"command": action}, ensure_ascii=False)
                    pending_tool_calls.append(ToolCall(id=call_id, type="function", function=FunctionCall(name="local_shell", arguments=fn_args)))
                elif item_type in ("function_call_output", "custom_tool_call_output", "local_shell_call_output"):
                    flush_pending_calls()
                    call_id = item.get("call_id", "")
                    output_val = item.get("output", "")
                    if isinstance(output_val, (dict, list)):
                        output_val = json.dumps(output_val, ensure_ascii=False)
                    messages.append(ChatMessage(role="tool", tool_call_id=call_id, content=str(output_val)))
                elif item_type == "reasoning":
                    continue
                elif item_type == "message" or "role" in item:
                    flush_pending_calls()
                    role = item.get("role", "user")
                    if role in ("system", "developer"):
                        role = "system"
                    raw_content = item.get("content", "")
                    text_parts = []
                    if isinstance(raw_content, str):
                        text_parts.append(raw_content)
                    elif isinstance(raw_content, list):
                        for c in raw_content:
                            if isinstance(c, str):
                                text_parts.append(c)
                            elif isinstance(c, dict):
                                if "text" in c and isinstance(c["text"], str):
                                    text_parts.append(c["text"])
                                elif "input_text" in c and isinstance(c["input_text"], str):
                                    text_parts.append(c["input_text"])
                                elif "output_text" in c and isinstance(c["output_text"], str):
                                    text_parts.append(c["output_text"])
                                elif c.get("type") in ("input_image", "image_url", "image"):
                                    text_parts.append("[Image]")
                    content_str = "\n".join(text_parts)
                    messages.append(ChatMessage(role=role, content=content_str))

        flush_pending_calls()

    return messages


def _append_output_to_history(base_messages: List[ChatMessage], output_items: List[Dict[str, Any]]) -> List[ChatMessage]:
    updated = list(base_messages)
    text_parts: List[str] = []
    tcs: List[ToolCall] = []
    for item in output_items:
        itype = item.get("type")
        if itype == "message":
            for c in item.get("content", []):
                if isinstance(c, dict) and c.get("text"):
                    text_parts.append(c["text"])
        elif itype == "function_call":
            tcs.append(ToolCall(
                id=item.get("call_id") or item.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                type="function",
                function=FunctionCall(
                    name=item.get("name", ""),
                    arguments=item.get("arguments", "{}"),
                ),
            ))
    if text_parts or tcs:
        updated.append(ChatMessage(
            role="assistant",
            content="\n".join(text_parts) if text_parts else None,
            tool_calls=tcs or None,
        ))
    return updated


def handle_responses_input_tokens(body: Dict[str, Any]) -> Dict[str, Any]:
    total = (
        estimate_tokens(body.get("instructions"))
        + estimate_tokens(body.get("input"))
        + estimate_tokens(body.get("tools"))
    )
    return {"object": "response.input_tokens", "input_tokens": max(1, total)}


def _extract_raw_input_items(input_data: Any) -> List[Dict[str, Any]]:
    if isinstance(input_data, str):
        return [{"type": "message", "role": "user", "content": [{"type": "input_text", "text": input_data}]}]
    if isinstance(input_data, list):
        return [item if isinstance(item, dict) else {"type": "message", "role": "user", "content": str(item)} for item in input_data]
    return []


async def handle_responses_create(body: Dict[str, Any], auth_header: Optional[str] = None):
    requested_model = body.get("model", config.default_model)
    target_model = map_model_name(requested_model)
    input_data = body.get("input", [])
    instructions = body.get("instructions", "")
    tools = body.get("tools", [])
    tool_choice = body.get("tool_choice")
    parallel_tool_calls = body.get("parallel_tool_calls")
    max_tokens = body.get("max_output_tokens") or body.get("max_tokens")
    previous_response_id = body.get("previous_response_id")
    reasoning_cfg = body.get("reasoning") if isinstance(body.get("reasoning"), dict) else None
    response_format = _normalize_text_format(body.get("text"))
    stream = body.get("stream", False)

    messages: List[ChatMessage] = []
    if previous_response_id and previous_response_id in RESPONSE_HISTORY:
        prior = RESPONSE_HISTORY[previous_response_id]
        if instructions:
            messages.append(ChatMessage(role="system", content=instructions))
            messages.extend([m for m in prior if m.role != "system"])
            new_msgs = parse_responses_input(input_data, instructions="")
        else:
            messages.extend(prior)
            new_msgs = parse_responses_input(input_data, instructions="")
        messages.extend(new_msgs)
    else:
        messages = parse_responses_input(input_data, instructions)

    raw_input_items = _extract_raw_input_items(input_data)
    parsed_tools = [parse_tool_dict(t) for t in tools if isinstance(t, dict)] if tools else None

    thinking_enabled, thinking_effort, thinking_budget = resolve_thinking_config(
        model=requested_model,
        reasoning=reasoning_cfg,
        config_thinking_mode=getattr(config, "thinking_mode", "auto"),
        config_default_effort=getattr(config, "default_reasoning_effort", "high"),
    )

    metrics.record_request(
        protocol="responses",
        model=requested_model,
        stream=bool(stream),
        tools_count=len(parsed_tools or []),
        thinking_effort=thinking_effort if thinking_enabled else "off",
    )
    proxy_log(
        f"[Responses] Create request -> Model: {requested_model}, Stream: {stream}, "
        f"Tools: {len(parsed_tools or [])}, Thinking: {thinking_effort if thinking_enabled else 'off'}"
    )

    chat_req = ChatCompletionRequest(
        model=requested_model,
        messages=messages,
        tools=parsed_tools,
        tool_choice=tool_choice,
        parallel_tool_calls=parallel_tool_calls,
        stream=stream,
        temperature=body.get("temperature"),
        top_p=body.get("top_p"),
        max_tokens=max_tokens,
        response_format=response_format,
        reasoning=reasoning_cfg,
    )

    if not stream:
        result = await handle_chat_completion(chat_req, auth_header=auth_header, protocol_label="responses")
        resp_id = generate_response_id()

        choices = result.get("choices", [])
        output_items = []
        finish_reason = "stop"
        if choices:
            finish_reason = choices[0].get("finish_reason", "stop")
            msg = choices[0].get("message", {})
            content = msg.get("content")
            tool_calls = msg.get("tool_calls")
            reasoning = msg.get("reasoning_content")

            if reasoning:
                output_items.append({
                    "id": f"rs_{uuid.uuid4().hex[:18]}",
                    "type": "reasoning",
                    "status": "completed",
                    "content": [{"type": "text", "text": reasoning}],
                    "summary": [{"type": "summary_text", "text": reasoning}],
                })

            if content:
                output_items.append({
                    "id": f"msg_{uuid.uuid4().hex[:18]}",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": content,
                            "annotations": [],
                        }
                    ],
                })

            if tool_calls:
                for tc in tool_calls:
                    fn = tc.get("function", {})
                    cid = tc.get("id", f"call_{uuid.uuid4().hex[:12]}")
                    item_id = cid if cid.startswith("fc_") else f"fc_{cid}"
                    output_items.append({
                        "id": item_id,
                        "type": "function_call",
                        "status": "completed",
                        "name": fn.get("name"),
                        "call_id": cid,
                        "arguments": fn.get("arguments", "{}"),
                    })

        status_val = "incomplete" if (finish_reason == "length" and not any(i["type"] == "function_call" for i in output_items)) else "completed"
        resp_object = {
            "id": resp_id,
            "object": "response",
            "created_at": int(time.time()),
            "model": requested_model,
            "status": status_val,
            "output": output_items,
            "usage": {
                "input_tokens": result.get("usage", {}).get("prompt_tokens", 10),
                "output_tokens": result.get("usage", {}).get("completion_tokens", 20),
                "total_tokens": result.get("usage", {}).get("total_tokens", 30),
            },
        }
        if status_val == "incomplete":
            resp_object["incomplete_details"] = {"reason": "max_output_tokens"}

        _save_stored_response(
            resp_id,
            resp_object,
            _append_output_to_history(messages, output_items),
            raw_input_items=raw_input_items,
        )
        return resp_object

    upstream_url, fallback_url = build_upstream_urls(config.upstream_base_url)

    headers = {"Content-Type": "application/json"}
    if config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    elif auth_header:
        headers["Authorization"] = auth_header

    has_client_tools = bool(parsed_tools)
    builtin_websearch_active = (
        not has_client_tools
        and bool(getattr(config, "enable_builtin_websearch", False))
        and not is_tool_choice_none(tool_choice)
    )
    effective_tools = parsed_tools or (BUILTIN_WEBSEARCH_TOOLS if builtin_websearch_active else None)

    ctx_limit = max(8192, int(getattr(config, "context_length", 1048576) or 1048576))
    soft_input_cap, _ = get_effective_input_cap(upstream_url, target_model, max(4096, ctx_limit - 8192))

    converted_msgs = convert_messages(
        chat_req.messages,
        tools=effective_tools,
        tool_choice=chat_req.tool_choice,
        parallel_tool_calls=chat_req.parallel_tool_calls,
        thinking_enabled=thinking_enabled,
        thinking_effort=thinking_effort,
        thinking_budget=thinking_budget,
        response_format=response_format,
        enable_context_compression=bool(getattr(config, "enable_context_compression", True)),
        max_input_tokens=soft_input_cap,
    )
    payload = build_clean_payload(
        chat_req,
        converted_msgs,
        thinking_enabled=thinking_enabled,
        thinking_effort=thinking_effort,
    )
    payload["model"] = target_model
    est_in_tokens = estimate_messages_tokens(converted_msgs)

    events_gen = iter_agent_events(
        upstream_url=upstream_url,
        fallback_url=fallback_url,
        payload=payload,
        headers=headers,
        stream_fn=stream_upstream_lines,
        extract_chunk_fn=_extract_chunk_fields,
        compute_max_tokens_fn=compute_effective_max_tokens,
        has_client_tools=has_client_tools,
        tools=parsed_tools,
        tool_choice=tool_choice,
        requested_max_tokens=max_tokens,
        builtin_websearch_active=builtin_websearch_active,
    )
    return _render_responses_stream(
        events_gen,
        chat_req,
        requested_model,
        history_messages=messages,
        raw_input_items=raw_input_items,
        est_in_tokens=est_in_tokens,
    )


async def _render_responses_stream(
    events_gen: AsyncGenerator[Tuple[str, Any], None],
    chat_req: ChatCompletionRequest,
    model: str,
    history_messages: Optional[List[ChatMessage]] = None,
    raw_input_items: Optional[List[Dict[str, Any]]] = None,
    est_in_tokens: int = 10,
) -> AsyncGenerator[str, None]:
    resp_id = generate_response_id()
    created_at = int(time.time())
    seq_num = 0

    def emit(payload: Dict[str, Any]) -> str:
        nonlocal seq_num
        payload["sequence_number"] = seq_num
        seq_num += 1
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    base_resp = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "model": model,
        "status": "in_progress",
        "output": [],
    }
    yield emit({"type": "response.created", "response": base_resp})
    yield emit({"type": "response.in_progress", "response": base_resp})

    output_index = 0
    reasoning_item_id = f"rs_{uuid.uuid4().hex[:18]}"
    msg_item_id = f"msg_{uuid.uuid4().hex[:18]}"
    reasoning_open = False
    message_open = False
    accumulated_reasoning = ""
    accumulated_content = ""
    final_output_items: List[Dict[str, Any]] = []
    final_finish = "stop"
    usage_data: Dict[str, Any] = {}

    def close_reasoning() -> List[str]:
        nonlocal reasoning_open, output_index, reasoning_item_id, accumulated_reasoning
        out: List[str] = []
        if reasoning_open:
            summary_part = {"type": "summary_text", "text": accumulated_reasoning}
            item = {
                "id": reasoning_item_id,
                "type": "reasoning",
                "status": "completed",
                "content": [{"type": "text", "text": accumulated_reasoning}],
                "summary": [summary_part],
            }
            out.append(emit({
                "type": "response.reasoning_summary_text.done",
                "response_id": resp_id,
                "item_id": reasoning_item_id,
                "output_index": output_index,
                "summary_index": 0,
                "text": accumulated_reasoning,
            }))
            out.append(emit({
                "type": "response.reasoning_summary_part.done",
                "response_id": resp_id,
                "item_id": reasoning_item_id,
                "output_index": output_index,
                "summary_index": 0,
                "part": summary_part,
            }))
            out.append(emit({
                "type": "response.reasoning_text.done",
                "response_id": resp_id,
                "item_id": reasoning_item_id,
                "output_index": output_index,
                "text": accumulated_reasoning,
            }))
            out.append(emit({
                "type": "response.output_item.done",
                "response_id": resp_id,
                "output_index": output_index,
                "item": item,
            }))
            final_output_items.append(item)
            output_index += 1
            reasoning_open = False
            accumulated_reasoning = ""
            reasoning_item_id = f"rs_{uuid.uuid4().hex[:18]}"
        return out

    def close_message() -> List[str]:
        nonlocal message_open, output_index, msg_item_id, accumulated_content
        out: List[str] = []
        if message_open:
            part = {"type": "output_text", "text": accumulated_content, "annotations": []}
            item = {
                "id": msg_item_id,
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [part],
            }
            out.append(emit({
                "type": "response.output_text.done",
                "response_id": resp_id,
                "item_id": msg_item_id,
                "output_index": output_index,
                "content_index": 0,
                "text": accumulated_content,
            }))
            out.append(emit({
                "type": "response.content_part.done",
                "response_id": resp_id,
                "item_id": msg_item_id,
                "output_index": output_index,
                "content_index": 0,
                "part": part,
            }))
            out.append(emit({
                "type": "response.output_item.done",
                "response_id": resp_id,
                "output_index": output_index,
                "item": item,
            }))
            final_output_items.append(item)
            output_index += 1
            message_open = False
            accumulated_content = ""
            msg_item_id = f"msg_{uuid.uuid4().hex[:18]}"
        return out

    async for kind, val in events_gen:
        if kind == "meta":
            if val.get("usage"):
                usage_data = val["usage"]
        elif kind == "ping":
            yield ": keep-alive\n\n"
        elif kind == "reasoning":
            for s in close_message():
                yield s
            if not reasoning_open:
                yield emit({
                    "type": "response.output_item.added",
                    "response_id": resp_id,
                    "output_index": output_index,
                    "item": {"id": reasoning_item_id, "type": "reasoning", "status": "in_progress", "summary": []},
                })
                yield emit({
                    "type": "response.reasoning_summary_part.added",
                    "response_id": resp_id,
                    "item_id": reasoning_item_id,
                    "output_index": output_index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                })
                reasoning_open = True
            accumulated_reasoning += val
            yield emit({
                "type": "response.reasoning_summary_text.delta",
                "response_id": resp_id,
                "item_id": reasoning_item_id,
                "output_index": output_index,
                "summary_index": 0,
                "delta": val,
            })
            yield emit({
                "type": "response.reasoning_text.delta",
                "response_id": resp_id,
                "item_id": reasoning_item_id,
                "output_index": output_index,
                "delta": val,
            })
        elif kind == "text":
            for s in close_reasoning():
                yield s
            if not message_open:
                yield emit({
                    "type": "response.output_item.added",
                    "response_id": resp_id,
                    "output_index": output_index,
                    "item": {"id": msg_item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
                })
                yield emit({
                    "type": "response.content_part.added",
                    "response_id": resp_id,
                    "item_id": msg_item_id,
                    "output_index": output_index,
                    "content_index": 0,
                    "part": {"type": "output_text", "text": "", "annotations": []},
                })
                message_open = True
            accumulated_content += val
            yield emit({
                "type": "response.output_text.delta",
                "response_id": resp_id,
                "item_id": msg_item_id,
                "output_index": output_index,
                "content_index": 0,
                "delta": val,
            })
        elif kind == "tool_calls":
            for s in close_reasoning():
                yield s
            for s in close_message():
                yield s
            for tc in val:
                raw_id = tc.id
                fc_id = raw_id if raw_id.startswith("fc_") else f"fc_{raw_id}"
                fn = tc.function
                args_str = fn.arguments if isinstance(fn.arguments, str) else json.dumps(fn.arguments, ensure_ascii=False)
                fc_added = {
                    "id": fc_id,
                    "type": "function_call",
                    "status": "in_progress",
                    "name": fn.name,
                    "call_id": raw_id,
                    "arguments": "",
                }
                fc_done = {
                    "id": fc_id,
                    "type": "function_call",
                    "status": "completed",
                    "name": fn.name,
                    "call_id": raw_id,
                    "arguments": args_str,
                }
                yield emit({"type": "response.output_item.added", "response_id": resp_id, "output_index": output_index, "item": fc_added})
                if len(args_str) <= RESPONSES_ARG_CHUNK_SIZE:
                    yield emit({"type": "response.function_call_arguments.delta", "response_id": resp_id, "item_id": fc_id, "output_index": output_index, "delta": args_str})
                else:
                    for pos in range(0, len(args_str), RESPONSES_ARG_CHUNK_SIZE):
                        piece = args_str[pos : pos + RESPONSES_ARG_CHUNK_SIZE]
                        yield emit({"type": "response.function_call_arguments.delta", "response_id": resp_id, "item_id": fc_id, "output_index": output_index, "delta": piece})
                yield emit({"type": "response.function_call_arguments.done", "response_id": resp_id, "item_id": fc_id, "output_index": output_index, "name": fn.name, "arguments": args_str})
                yield emit({"type": "response.output_item.done", "response_id": resp_id, "output_index": output_index, "item": fc_done})
                final_output_items.append(fc_done)
                output_index += 1
        elif kind == "finish":
            final_finish = val
        elif kind == "error":
            if not final_output_items and not accumulated_content:
                yield emit({"type": "error", "error": {"message": str(val)}})
                return

    for s in close_reasoning():
        yield s
    for s in close_message():
        yield s

    has_fc = any(item.get("type") == "function_call" for item in final_output_items)
    is_incomplete = final_finish == "length" and not has_fc
    in_tok = usage_data.get("prompt_tokens") or est_in_tokens or 10
    out_tok = usage_data.get("completion_tokens") or max(len(json.dumps(final_output_items, ensure_ascii=False)) // 3, 1)
    metrics.record_usage(in_tok, out_tok)

    final_resp_obj = {
        "id": resp_id,
        "object": "response",
        "created_at": created_at,
        "model": model,
        "status": "incomplete" if is_incomplete else "completed",
        "output": final_output_items,
        "usage": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
        },
    }
    if is_incomplete:
        final_resp_obj["incomplete_details"] = {"reason": "max_output_tokens"}
        yield emit({"type": "response.incomplete", "response": final_resp_obj})
    else:
        yield emit({"type": "response.completed", "response": final_resp_obj})

    _save_stored_response(
        resp_id,
        final_resp_obj,
        _append_output_to_history(history_messages or chat_req.messages, final_output_items),
        raw_input_items=raw_input_items,
    )


async def stream_responses_create(
    lines_gen: AsyncGenerator[str, None],
    chat_req: ChatCompletionRequest,
    model: str,
    history_messages: Optional[List[ChatMessage]] = None,
) -> AsyncGenerator[str, None]:
    has_tools = bool(chat_req.tools)
    evts = lines_to_events(lines_gen, _extract_chunk_fields, has_tools, tools=chat_req.tools, tool_choice=chat_req.tool_choice)
    async for out in _render_responses_stream(evts, chat_req, model, history_messages=history_messages):
        yield out


def get_stored_response(response_id: str):
    if response_id in RESPONSE_STORE:
        return RESPONSE_STORE[response_id]
    raise HTTPException(status_code=404, detail="Response ID not found")


def get_stored_input_items(response_id: str) -> Dict[str, Any]:
    if response_id not in RESPONSE_STORE:
        raise HTTPException(status_code=404, detail="Response ID not found")
    items = RESPONSE_INPUT_ITEMS.get(response_id, [])
    return {
        "object": "list",
        "data": items,
        "first_id": items[0].get("id") if items and isinstance(items[0], dict) else None,
        "last_id": items[-1].get("id") if items and isinstance(items[-1], dict) else None,
        "has_more": False,
    }
