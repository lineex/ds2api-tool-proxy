import time
import json
import re
from typing import AsyncGenerator, Dict, Any, Optional, Tuple, List
from config import config
from models import ChatCompletionRequest, Tool, ToolCall
from message_converter import convert_messages
from prompt_injector import resolve_thinking_config
from tool_parser import strip_all_tool_tags
from tool_validator import is_tool_choice_none
from web_search_executor import BUILTIN_WEBSEARCH_TOOLS
from agent_loop import iter_agent_events, lines_to_events
from http_client import stream_upstream_lines, get_effective_input_cap
from context_manager import estimate_messages_tokens
from metrics import metrics, proxy_log

VALID_FINISH_REASONS = {"stop", "length", "tool_calls", "content_filter"}
FINISH_KEYS = {"finish_reason", "finishreason", "stop_reason", "stopreason", "reason"}
ARG_STREAM_CHUNK_SIZE = 4096


def sanitize_any_obj(obj: Any) -> Tuple[Any, Optional[str]]:
    detected_finish: Optional[str] = None
    if isinstance(obj, dict):
        new_dict = {}
        for k, v in obj.items():
            if k.lower() in FINISH_KEYS:
                if v is not None:
                    v_low = str(v).lower()
                    norm_val = v_low if v_low in VALID_FINISH_REASONS else "stop"
                    new_dict[k] = norm_val
                    if k.lower() in ("finish_reason", "finishreason"):
                        detected_finish = norm_val
                    elif detected_finish is None:
                        detected_finish = norm_val
                else:
                    new_dict[k] = None
            else:
                sub_v, sub_finish = sanitize_any_obj(v)
                new_dict[k] = sub_v
                if sub_finish and detected_finish is None:
                    detected_finish = sub_finish
        return new_dict, detected_finish
    elif isinstance(obj, list):
        new_list = []
        for item in obj:
            sub_item, sub_finish = sanitize_any_obj(item)
            new_list.append(sub_item)
            if sub_finish and detected_finish is None:
                detected_finish = sub_finish
        return new_list, detected_finish
    else:
        return obj, None


def _sub_finish_reason(match):
    key = match.group(1)
    val = match.group(2)
    if val.lower() in VALID_FINISH_REASONS:
        return f'"{key}":"{val.lower()}"'
    return f'"{key}":"stop"'


def sanitize_raw_line(line_str: str) -> str:
    pattern = r'"(finish_reason|finishReason|stop_reason|reason)"\s*:\s*"([^"]*)"'
    return re.sub(pattern, _sub_finish_reason, line_str)


def map_model_name(req_model: Optional[str]) -> str:
    """
    Maps client requested model alias (e.g. deepseek-*, claude-*, gpt-*, o1/o3/o4, codex-*, gemini-*)
    to the configured upstream model id (e.g. dsv4).
    """
    upstream_default = config.default_model or "dsv4"
    if getattr(config, "force_default_model", False) or not req_model:
        return upstream_default

    cleaned = req_model.lower().strip()
    aliases = {
        "deepseek-chat", "deepseek-reasoner", "deepseek-v3", "deepseek-r1",
        "deepseek-ai/deepseek-v3", "deepseek-ai/deepseek-r1",
        "deepseek-v4", "deepseek-v4-flash", "deepseek-v4-flash-w8a8-mtp",
        "deepseek-ai/deepseek-v4", "deepseek-flash", "dsv4",
        "default", "auto", "chat",
    }
    foreign_prefixes = ("deepseek", "claude-", "gpt-", "o1-", "o3-", "o4-", "codex", "gemini-")
    if cleaned in aliases or cleaned.startswith(foreign_prefixes) or cleaned in ("o1", "o3", "o4"):
        return upstream_default
    return req_model


def build_upstream_urls(base_url: str) -> Tuple[str, Optional[str]]:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url, None
    if url.endswith("/v1"):
        return f"{url}/chat/completions", f"{url[:-3]}/chat/completions"
    return f"{url}/v1/chat/completions", f"{url}/chat/completions"


def compute_effective_max_tokens(converted_messages: list, requested_max_tokens: Optional[int] = None) -> int:
    """
    Computes a safe, generous max_tokens grounded in DeepSeek-V4-Flash specs (1M context / 384K output)
    using CJK+code-aware token estimation.
    """
    ctx_limit = max(8192, int(getattr(config, "context_length", 1048576) or 1048576))
    max_out_cap = max(4096, int(getattr(config, "max_output_tokens", 393216) or 393216))

    est_input_tokens = max(64, estimate_messages_tokens(converted_messages))
    remaining_ctx = max(4096, ctx_limit - est_input_tokens - 1024)

    if requested_max_tokens is not None and int(requested_max_tokens) > 0:
        return min(int(requested_max_tokens), max_out_cap, remaining_ctx)
    return min(max_out_cap, remaining_ctx)


def build_clean_payload(
    request: ChatCompletionRequest,
    converted_messages: list,
    thinking_enabled: Optional[bool] = None,
    thinking_effort: Optional[str] = None,
) -> Dict[str, Any]:
    target_model = map_model_name(request.model)
    payload: Dict[str, Any] = {
        "model": target_model,
        "messages": converted_messages,
        "stream": True,
    }
    if request.temperature is not None:
        payload["temperature"] = request.temperature
    if request.top_p is not None:
        payload["top_p"] = request.top_p
    effective_max_tokens = request.max_tokens if request.max_tokens is not None else request.max_completion_tokens
    payload["max_tokens"] = compute_effective_max_tokens(converted_messages, effective_max_tokens)
    if request.stop is not None:
        payload["stop"] = request.stop
    if request.presence_penalty is not None:
        payload["presence_penalty"] = request.presence_penalty
    if request.frequency_penalty is not None:
        payload["frequency_penalty"] = request.frequency_penalty
    if request.seed is not None:
        payload["seed"] = request.seed
    if request.response_format is not None:
        payload["response_format"] = request.response_format

    # Forward explicit reasoning hints safely (http_client strips them automatically on HTTP 400 if upstream rejects)
    if request.reasoning_effort is not None:
        payload["reasoning_effort"] = request.reasoning_effort
    elif isinstance(request.reasoning, dict) and request.reasoning.get("effort"):
        payload["reasoning_effort"] = request.reasoning["effort"]
    elif thinking_enabled and thinking_effort and getattr(config, "thinking_mode", "auto") == "always":
        payload["reasoning_effort"] = "high" if thinking_effort == "max" else thinking_effort

    if request.enable_thinking is not None:
        payload["enable_thinking"] = request.enable_thinking
    if request.chat_template_kwargs is not None:
        payload["chat_template_kwargs"] = request.chat_template_kwargs

    return payload


def _extract_chunk_fields(raw_data: str) -> Tuple[Optional[str], str, str, Optional[List[Dict[str, Any]]], Optional[str], Optional[Dict[str, Any]]]:
    sanitized = sanitize_raw_line(raw_data)
    chunk = json.loads(sanitized)
    cid = chunk.get("id")
    chunk, detected_finish = sanitize_any_obj(chunk)

    delta_content = ""
    delta_reasoning = ""
    delta_tool_calls = None
    choices = chunk.get("choices") or []
    if choices:
        c0 = choices[0]
        if c0.get("finish_reason") is not None:
            detected_finish = c0.get("finish_reason")
        delta = c0.get("delta") or {}
        if isinstance(delta, dict):
            delta_content = delta.get("content") or ""
            delta_reasoning = (
                delta.get("reasoning_content")
                or delta.get("reasoning")
                or delta.get("thinking")
                or ""
            )
            if delta.get("tool_calls"):
                delta_tool_calls = delta.get("tool_calls")

    usage = chunk.get("usage")
    return cid, delta_content, delta_reasoning, delta_tool_calls, detected_finish, usage


async def handle_chat_completion(
    request: ChatCompletionRequest,
    auth_header: Optional[str] = None,
    protocol_label: str = "openai",
) -> Any:
    primary_url, fallback_url = build_upstream_urls(config.upstream_base_url)

    has_client_tools = bool(request.tools)
    builtin_websearch_active = (
        not has_client_tools
        and bool(getattr(config, "enable_builtin_websearch", False))
        and not is_tool_choice_none(request.tool_choice)
    )
    effective_tools = request.tools or (BUILTIN_WEBSEARCH_TOOLS if builtin_websearch_active else None)

    thinking_enabled, thinking_effort, thinking_budget = resolve_thinking_config(
        model=request.model,
        reasoning_effort=request.reasoning_effort,
        reasoning=request.reasoning,
        enable_thinking=request.enable_thinking,
        thinking=request.thinking,
        thinking_budget=request.thinking_budget,
        config_thinking_mode=getattr(config, "thinking_mode", "auto"),
        config_default_effort=getattr(config, "default_reasoning_effort", "high"),
    )

    if protocol_label == "openai":
        metrics.record_request(
            protocol="openai",
            model=request.model or config.default_model,
            stream=bool(request.stream),
            tools_count=len(request.tools or []),
            thinking_effort=thinking_effort if thinking_enabled else "off",
        )

    proxy_log(
        f"[Proxy] ChatCompletion request -> Model: {request.model}, ClientStream: {request.stream}, "
        f"Tools: {len(request.tools or [])}, BuiltinSearch: {builtin_websearch_active}, "
        f"Thinking: {thinking_effort if thinking_enabled else 'off'}"
    )
    proxy_log(f"[Proxy] Target upstream URL: {primary_url}")

    headers = {"Content-Type": "application/json"}
    if config.upstream_api_key:
        headers["Authorization"] = f"Bearer {config.upstream_api_key}"
    elif auth_header:
        headers["Authorization"] = auth_header

    ctx_limit = max(8192, int(getattr(config, "context_length", 1048576) or 1048576))
    target_model = map_model_name(request.model)
    soft_input_cap, _ = get_effective_input_cap(primary_url, target_model, max(4096, ctx_limit - 8192))

    converted_messages = convert_messages(
        messages=request.messages,
        tools=effective_tools,
        tool_choice=request.tool_choice,
        parallel_tool_calls=request.parallel_tool_calls,
        thinking_enabled=thinking_enabled,
        thinking_effort=thinking_effort,
        thinking_budget=thinking_budget,
        response_format=request.response_format,
        enable_context_compression=bool(getattr(config, "enable_context_compression", True)),
        max_input_tokens=soft_input_cap,
    )

    payload = build_clean_payload(
        request,
        converted_messages,
        thinking_enabled=thinking_enabled,
        thinking_effort=thinking_effort,
    )
    requested_max = request.max_tokens if request.max_tokens is not None else request.max_completion_tokens
    include_usage = bool(
        isinstance(request.stream_options, dict) and request.stream_options.get("include_usage")
    )
    resp_model = request.model or config.default_model
    est_prompt_tokens = estimate_messages_tokens(converted_messages)

    events_gen = iter_agent_events(
        upstream_url=primary_url,
        fallback_url=fallback_url,
        payload=payload,
        headers=headers,
        stream_fn=stream_upstream_lines,
        extract_chunk_fn=_extract_chunk_fields,
        compute_max_tokens_fn=compute_effective_max_tokens,
        has_client_tools=has_client_tools,
        tools=request.tools,
        tool_choice=request.tool_choice,
        requested_max_tokens=requested_max,
        builtin_websearch_active=builtin_websearch_active,
    )

    if not request.stream:
        return await _assemble_from_events(events_gen, bool(effective_tools), resp_model, est_prompt_tokens=est_prompt_tokens)

    return _render_openai_stream(events_gen, resp_model, include_usage=include_usage, est_prompt_tokens=est_prompt_tokens)


async def _assemble_from_events(
    events_gen: AsyncGenerator[Tuple[str, Any], None],
    has_tools: bool,
    model_name: str,
    est_prompt_tokens: int = 20,
) -> Dict[str, Any]:
    content_parts: List[str] = []
    reasoning_parts: List[str] = []
    parsed_tcs: List[ToolCall] = []
    finish_reason = "stop"
    chunk_id = f"chatcmpl-{int(time.time())}"
    usage_in: Dict[str, Any] = {}

    async for kind, val in events_gen:
        if kind == "meta":
            if val.get("chunk_id"):
                chunk_id = val["chunk_id"]
            if val.get("usage"):
                usage_in = val["usage"]
        elif kind == "ping":
            continue
        elif kind == "reasoning":
            reasoning_parts.append(val)
        elif kind == "text":
            content_parts.append(val)
        elif kind == "tool_calls":
            parsed_tcs.extend(val)
        elif kind == "finish":
            finish_reason = val
        elif kind == "error":
            raise val

    final_content: Optional[str] = "".join(content_parts)
    if has_tools and final_content:
        final_content = strip_all_tool_tags(final_content)
    final_reasoning = "".join(reasoning_parts).strip() or None

    tool_calls_payload = []
    if parsed_tcs:
        tool_calls_payload = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in parsed_tcs
        ]
        finish_reason = "tool_calls"
        if not final_content:
            final_content = None

    msg: Dict[str, Any] = {
        "role": "assistant",
        "content": final_content,
    }
    if final_reasoning:
        msg["reasoning_content"] = final_reasoning
    if tool_calls_payload:
        msg["tool_calls"] = tool_calls_payload

    prompt_tokens = usage_in.get("prompt_tokens") or est_prompt_tokens or 20
    completion_tokens = usage_in.get("completion_tokens") or max(
        1, (len(final_content or "") + len(final_reasoning or "") + len(json.dumps(tool_calls_payload, ensure_ascii=False))) // 3
    )
    metrics.record_usage(prompt_tokens, completion_tokens)

    return {
        "id": chunk_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


async def assemble_non_stream_response(
    lines_gen: AsyncGenerator[str, None],
    has_tools: bool,
    model_name: str,
    tools: Optional[List[Tool]] = None,
    tool_choice: Any = None,
) -> Dict[str, Any]:
    evts = lines_to_events(lines_gen, _extract_chunk_fields, has_tools, tools=tools, tool_choice=tool_choice)
    return await _assemble_from_events(evts, has_tools, model_name)


def format_openai_chunk(chunk_id: str, model_name: str, delta: dict, finish_reason: Optional[str] = None) -> str:
    chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"


async def _render_openai_stream(
    events_gen: AsyncGenerator[Tuple[str, Any], None],
    model_name: str,
    include_usage: bool = False,
    est_prompt_tokens: int = 20,
) -> AsyncGenerator[str, None]:
    chunk_id = f"chatcmpl-{int(time.time())}"
    yield format_openai_chunk(chunk_id, model_name, {"role": "assistant", "content": ""})

    total_emitted_chars = 0
    final_finish_reason = "stop"
    had_tool_calls = False
    usage_data: Optional[Dict[str, Any]] = None

    async for kind, val in events_gen:
        if kind == "meta":
            if val.get("chunk_id"):
                chunk_id = val["chunk_id"]
            if val.get("usage"):
                usage_data = val["usage"]
        elif kind == "ping":
            yield ": keep-alive\n\n"
        elif kind == "reasoning":
            total_emitted_chars += len(val)
            yield format_openai_chunk(chunk_id, model_name, {"reasoning_content": val})
        elif kind == "text":
            total_emitted_chars += len(val)
            yield format_openai_chunk(chunk_id, model_name, {"content": val})
        elif kind == "tool_calls":
            had_tool_calls = True
            proxy_log(f"[Proxy] Parsed {len(val)} tool call(s) from stream.")
            # If all tool calls are small, emit compactly in one delta; if any argument is huge, chunk smoothly
            max_arg_len = max((len(str(tc.function.arguments or "")) for tc in val), default=0)
            if max_arg_len <= ARG_STREAM_CHUNK_SIZE:
                tc_payload = [
                    {
                        "index": i,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for i, tc in enumerate(val)
                ]
                total_emitted_chars += len(json.dumps(tc_payload, ensure_ascii=False))
                yield format_openai_chunk(chunk_id, model_name, {"tool_calls": tc_payload}, finish_reason=None)
            else:
                for i, tc in enumerate(val):
                    arg_str = tc.function.arguments if isinstance(tc.function.arguments, str) else json.dumps(tc.function.arguments, ensure_ascii=False)
                    first_piece = arg_str[:ARG_STREAM_CHUNK_SIZE]
                    first_item = {
                        "index": i,
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": first_piece,
                        },
                    }
                    total_emitted_chars += len(first_piece) + len(tc.function.name)
                    yield format_openai_chunk(chunk_id, model_name, {"tool_calls": [first_item]}, finish_reason=None)
                    for pos in range(ARG_STREAM_CHUNK_SIZE, len(arg_str), ARG_STREAM_CHUNK_SIZE):
                        piece = arg_str[pos : pos + ARG_STREAM_CHUNK_SIZE]
                        total_emitted_chars += len(piece)
                        yield format_openai_chunk(
                            chunk_id,
                            model_name,
                            {"tool_calls": [{"index": i, "function": {"arguments": piece}}]},
                            finish_reason=None,
                        )
        elif kind == "finish":
            final_finish_reason = val
        elif kind == "error":
            if total_emitted_chars == 0 and not had_tool_calls:
                yield format_openai_chunk(chunk_id, model_name, {"content": f"\n\n[代理服务提示: 上游处理异常: {val}]"})

    yield format_openai_chunk(chunk_id, model_name, {}, finish_reason=final_finish_reason)

    u = usage_data or {}
    p_tok = u.get("prompt_tokens") or est_prompt_tokens or 20
    c_tok = u.get("completion_tokens") or max(1, total_emitted_chars // 3)
    metrics.record_usage(p_tok, c_tok)

    if include_usage or usage_data:
        usage_chunk = {
            "id": chunk_id,
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": model_name,
            "choices": [],
            "usage": {
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": p_tok + c_tok,
            },
        }
        yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"


async def stream_chat_completion(
    lines_gen: AsyncGenerator[str, None],
    has_tools: bool,
    model_name: str,
    tools: Optional[List[Tool]] = None,
    include_usage: bool = False,
    tool_choice: Any = None,
) -> AsyncGenerator[str, None]:
    evts = lines_to_events(lines_gen, _extract_chunk_fields, has_tools, tools=tools, tool_choice=tool_choice)
    async for out in _render_openai_stream(evts, model_name, include_usage=include_usage):
        yield out
