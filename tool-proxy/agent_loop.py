import asyncio
import json
import time
from typing import AsyncGenerator, Callable, Dict, Any, List, Optional, Tuple
from config import config
from models import Tool, ToolCall
from stream_parser import UnifiedStreamParser
from tool_parser import strip_all_tool_tags
from tool_validator import (
    validate_tool_calls,
    build_repair_messages,
    is_tool_choice_forcing_tool,
    looks_like_malformed_tool_attempt,
)
from web_search_executor import (
    BUILTIN_WEBSEARCH_TOOLS,
    execute_builtin_tool_call,
)
from message_converter import serialize_param_value
from context_manager import dedup_continuation_prefix, compact_messages_for_context
from http_client import get_effective_input_cap
from metrics import metrics, proxy_log


def _format_tool_calls_as_xml(tool_calls: List[ToolCall]) -> str:
    invokes = []
    for tc in tool_calls:
        try:
            args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else (tc.function.arguments or {})
        except Exception:
            args = {}
        param_strs = []
        if isinstance(args, dict):
            for k, v in args.items():
                param_strs.append(f'<parameter name="{k}">{serialize_param_value(v)}</parameter>')
        body = "\n".join(param_strs)
        if body:
            invokes.append(f'<invoke name="{tc.function.name}">\n{body}\n</invoke>')
        else:
            invokes.append(f'<invoke name="{tc.function.name}"></invoke>')
    return "<tool_calls>\n" + "\n".join(invokes) + "\n</tool_calls>"


async def _iter_lines_with_keepalive(
    lines_gen: AsyncGenerator[str, None],
    keepalive_interval: Optional[float],
) -> AsyncGenerator[Tuple[str, Optional[str]], None]:
    """
    Wraps an async line generator so long upstream prefills (100K-1M context) or deep thinking
    silences emit periodic ("ping", None) heartbeats without cancelling the active upstream read.
    """
    if not keepalive_interval or keepalive_interval <= 0:
        async for line in lines_gen:
            yield ("line", line)
        return

    aiter = lines_gen.__aiter__()
    next_task: Optional[asyncio.Task] = None
    try:
        while True:
            if next_task is None:
                next_task = asyncio.ensure_future(aiter.__anext__())
            done, _ = await asyncio.wait({next_task}, timeout=keepalive_interval)
            if not done:
                yield ("ping", None)
                continue
            try:
                line = next_task.result()
            except StopAsyncIteration:
                break
            finally:
                next_task = None
            yield ("line", line)
    finally:
        if next_task is not None and not next_task.done():
            next_task.cancel()
            try:
                await next_task
            except BaseException:
                pass


def _build_continuation_messages(
    base_messages: List[Dict[str, Any]],
    accumulated_text: str,
) -> List[Dict[str, Any]]:
    """
    Builds a seamless continuation turn when upstream stops at finish_reason='length'.
    Preserves full continuity while instructing zero repetition of already-emitted text.
    """
    msgs = [dict(m) for m in base_messages]
    # Keep assistant context bounded so multi-round continuations don't explode context
    assistant_snapshot = accumulated_text
    if len(assistant_snapshot) > 24000:
        assistant_snapshot = (
            assistant_snapshot[:6000]
            + "\n\n...[earlier part already generated]...\n\n"
            + assistant_snapshot[-18000:]
        )
    tail_anchor = accumulated_text[-160:].replace("\n", "\\n")
    msgs.append({"role": "assistant", "content": assistant_snapshot})
    msgs.append({
        "role": "user",
        "content": (
            "[System Auto-Continue]\n"
            "Your previous response was cut off by an output length limit. "
            f"The exact end of what was already emitted is: \"{tail_anchor}\"\n"
            "Continue seamlessly from the VERY NEXT character. "
            "DO NOT repeat any previously written sentences, headings, or code; DO NOT add greetings like 'Sure' or 'Continuing'."
        ),
    })
    return msgs


async def iter_agent_events(
    upstream_url: str,
    fallback_url: Optional[str],
    payload: Dict[str, Any],
    headers: Dict[str, str],
    stream_fn: Callable[..., AsyncGenerator[str, None]],
    extract_chunk_fn: Callable[[str], Tuple[Optional[str], str, str, Optional[List[Dict[str, Any]]], Optional[str], Optional[Dict[str, Any]]]],
    compute_max_tokens_fn: Callable[[list, Optional[int]], int],
    has_client_tools: bool,
    tools: Optional[List[Tool]],
    tool_choice: Any = None,
    requested_max_tokens: Optional[int] = None,
    builtin_websearch_active: bool = False,
    keepalive_seconds: Optional[float] = None,
) -> AsyncGenerator[Tuple[str, Any], None]:
    """
    Unified Agentic Turn Orchestrator across OpenAI Chat, Anthropic Messages, and OpenAI Responses.
    Features:
    - Real-time zero-leak streaming via UnifiedStreamParser (including unclosed <think> rescue)
    - Deep Schema Pre-flight Validation + Multi-Attempt Self-Correction Retry (up to max_repair_attempts)
    - Malformed XML/JSON tool-call attempt rescue when parser yields 0 tool calls
    - Seamless Long-Text Auto-Continue when finish_reason == 'length' (with overlap deduplication)
    - Periodic SSE Keep-Alive heartbeats during long prefills / deep thinking
    - Autonomous Built-in WebSearch / WebFetch execution loop (up to 3 rounds) when client supplies no tools

    Yields events:
      ("meta", {"chunk_id": ..., "usage": ...})
      ("ping", None)
      ("reasoning", str)
      ("text", str)
      ("tool_calls", List[ToolCall])
      ("finish", str)
      ("error", Exception)
    """
    effective_tools = list(tools) if tools else (list(BUILTIN_WEBSEARCH_TOOLS) if builtin_websearch_active else [])
    effective_has_tools = bool(effective_tools)
    max_repair_attempts = max(0, int(getattr(config, "max_repair_attempts", 2))) if (
        bool(getattr(config, "enable_auto_repair", True)) and effective_has_tools
    ) else 0
    enable_continue = bool(getattr(config, "enable_auto_continue", True))
    max_continue_rounds = max(0, int(getattr(config, "max_continue_rounds", 3))) if enable_continue else 0
    if requested_max_tokens is not None and 0 < int(requested_max_tokens) < 512:
        # Respect explicit tiny max_tokens caps (client intentionally asked for short output)
        max_continue_rounds = 0

    if keepalive_seconds is None:
        keepalive_seconds = 10.0 if bool(getattr(config, "enable_sse_keepalive", True)) else 0.0

    curr_messages = list(payload.get("messages", []))
    base_messages_for_continue = list(curr_messages)
    max_search_rounds = 3 if builtin_websearch_active else 0
    search_round = 0
    repair_attempts = 0
    continue_round = 0
    accumulated_emitted_text = ""
    chunk_id = f"chatcmpl-{int(time.time())}"
    latest_usage: Optional[Dict[str, Any]] = None

    metrics.inc("active_streams")
    try:
        while True:
            is_final_search_synthesis = builtin_websearch_active and search_round >= max_search_rounds
            is_continuation_turn = continue_round > 0
            round_has_tools = effective_has_tools and not is_continuation_turn

            # Proactive context safety on multi-round loops (search/repair/continue)
            if bool(getattr(config, "enable_context_compression", True)):
                ctx_limit = max(8192, int(getattr(config, "context_length", 1048576) or 1048576))
                soft_input_cap, learned_bytes = get_effective_input_cap(
                    upstream_url,
                    str(payload.get("model") or config.default_model or ""),
                    max(4096, ctx_limit - 8192),
                )
                curr_messages, compacted_now = compact_messages_for_context(
                    curr_messages,
                    max_input_tokens=soft_input_cap,
                    max_payload_bytes=learned_bytes,
                )
                if compacted_now:
                    metrics.inc("context_compressions")

            round_payload = dict(payload)
            round_payload["messages"] = curr_messages
            round_payload["max_tokens"] = compute_max_tokens_fn(curr_messages, requested_max_tokens)

            force_tool_call = round_has_tools and not is_final_search_synthesis and is_tool_choice_forcing_tool(tool_choice)
            hold_text = force_tool_call and repair_attempts < max_repair_attempts

            parser = UnifiedStreamParser(
                has_tools=round_has_tools,
                tools=effective_tools if round_has_tools else [],
                tool_choice=tool_choice,
            )

            lines_gen = stream_fn(upstream_url, round_payload, headers, fallback_url=fallback_url)
            held_texts: List[str] = []
            raw_content_parts: List[str] = []
            parsed_tcs: List[ToolCall] = []
            turn_finish = "stop"
            stream_err: Optional[Exception] = None

            # Continuation overlap-dedup lead buffer
            cont_lead_buf = ""
            cont_flushed = not is_continuation_turn

            def _emit_or_buffer_cont(txt: str) -> List[str]:
                nonlocal cont_lead_buf, cont_flushed
                if cont_flushed:
                    return [txt]
                cont_lead_buf += txt
                if len(cont_lead_buf) >= 240:
                    deduped = dedup_continuation_prefix(accumulated_emitted_text, cont_lead_buf)
                    cont_lead_buf = ""
                    cont_flushed = True
                    return [deduped] if deduped else []
                return []

            try:
                async for item_kind, line in _iter_lines_with_keepalive(lines_gen, keepalive_seconds):
                    if item_kind == "ping":
                        yield ("ping", None)
                        continue
                    if not line:
                        continue
                    line_str = line.strip()
                    if not line_str.startswith("data:"):
                        continue
                    raw_data = line_str[5:].strip()
                    if not raw_data:
                        continue
                    if raw_data == "[DONE]":
                        break

                    try:
                        cid, dc, dr, dtc, df, du = extract_chunk_fn(raw_data)
                        if cid:
                            chunk_id = cid
                        if du:
                            latest_usage = du
                    except Exception:
                        continue

                    if dc:
                        raw_content_parts.append(dc)

                    for kind, val in parser.feed(dc, dr, dtc, df, du):
                        if kind == "reasoning":
                            yield ("reasoning", val)
                        elif kind == "text":
                            if hold_text:
                                held_texts.append(val)
                            else:
                                for out_txt in _emit_or_buffer_cont(val):
                                    accumulated_emitted_text += out_txt
                                    yield ("text", out_txt)

                    if parser.should_stop_upstream:
                        break
            except Exception as e:
                stream_err = e
                proxy_log(f"[AgentLoop Stream Error] {e}")
            finally:
                try:
                    await lines_gen.aclose()
                except Exception:
                    pass

            for kind, val in parser.finalize():
                if kind == "reasoning":
                    yield ("reasoning", val)
                elif kind == "text":
                    if hold_text:
                        held_texts.append(val)
                    else:
                        for out_txt in _emit_or_buffer_cont(val):
                            accumulated_emitted_text += out_txt
                            yield ("text", out_txt)
                elif kind == "tool_calls":
                    parsed_tcs.extend(val)
                elif kind == "finish":
                    turn_finish = val

            # Flush any remaining continuation lead buffer (< 240 chars short continuation)
            if not cont_flushed and cont_lead_buf:
                deduped = dedup_continuation_prefix(accumulated_emitted_text, cont_lead_buf)
                cont_lead_buf = ""
                cont_flushed = True
                if deduped:
                    accumulated_emitted_text += deduped
                    yield ("text", deduped)

            if parser.usage:
                latest_usage = parser.usage
            yield ("meta", {"chunk_id": chunk_id, "usage": latest_usage})

            raw_assistant = "".join(raw_content_parts)

            # 1. Schema Validation + Multi-Attempt Self-Correction Retry
            if max_repair_attempts > 0 and round_has_tools and not is_final_search_synthesis and repair_attempts < max_repair_attempts:
                malformed_attempt = (not parsed_tcs) and looks_like_malformed_tool_attempt(raw_assistant)
                should_validate = bool(parsed_tcs) or force_tool_call or malformed_attempt
                if should_validate:
                    if malformed_attempt:
                        is_valid = False
                        err_summary = (
                            "Your previous output contained malformed or incomplete tool-call XML/JSON tags "
                            "that could not be parsed. Re-emit a clean, complete <tool_calls><invoke name=\"...\">...</invoke></tool_calls> block."
                        )
                    else:
                        is_valid, err_summary = validate_tool_calls(parsed_tcs, effective_tools, tool_choice=tool_choice)
                    if not is_valid:
                        repair_attempts += 1
                        metrics.inc("auto_repair_triggered")
                        proxy_log(
                            f"[AutoRepair {repair_attempts}/{max_repair_attempts}] Schema validation failed ({err_summary}); running self-correction turn..."
                        )
                        failed_names = [tc.function.name for tc in parsed_tcs if tc.function.name]
                        curr_messages = build_repair_messages(
                            curr_messages,
                            raw_assistant,
                            err_summary,
                            tools=effective_tools,
                            failed_tool_names=failed_names,
                        )
                        continue
                    elif repair_attempts > 0:
                        metrics.inc("auto_repair_succeeded")

            # Flush held texts if we reached here without retrying
            if held_texts and not parsed_tcs:
                for ht in held_texts:
                    accumulated_emitted_text += ht
                    yield ("text", ht)

            # 2. Built-in WebSearch Execution Loop (only when client sent NO tools & builtin search active)
            if builtin_websearch_active and parsed_tcs and search_round < max_search_rounds:
                search_round += 1
                metrics.inc("builtin_websearch_runs")
                search_summary = ", ".join(
                    f"{tc.function.name}({tc.function.arguments})" for tc in parsed_tcs
                )
                proxy_log(f"[BuiltinSearch Round {search_round}] Executing: {search_summary[:200]}")
                yield ("reasoning", f"\n[正在联网检索第 {search_round} 轮: {search_summary}]\n")

                results = await asyncio.gather(*(execute_builtin_tool_call(tc) for tc in parsed_tcs))

                xml_calls = _format_tool_calls_as_xml(parsed_tcs)
                curr_messages = list(curr_messages)
                curr_messages.append({"role": "assistant", "content": xml_calls})
                resp_blocks = [
                    f'<tool_response name="{tc.function.name}" id="{tc.id}">\n{res}\n</tool_response>'
                    for tc, res in zip(parsed_tcs, results)
                ]
                if search_round >= max_search_rounds:
                    resp_blocks.append("\nNow synthesize the search results above and provide a direct, accurate final answer with citations.")
                curr_messages.append({"role": "user", "content": "\n".join(resp_blocks)})
                base_messages_for_continue = list(curr_messages)
                accumulated_emitted_text = ""
                continue

            # 3. Seamless Long-Text Auto-Continue when cut off by output length limit (no tool calls)
            if (
                turn_finish == "length"
                and not parsed_tcs
                and not force_tool_call
                and accumulated_emitted_text.strip()
                and continue_round < max_continue_rounds
            ):
                continue_round += 1
                metrics.inc("auto_continue_triggered")
                proxy_log(
                    f"[AutoContinue Round {continue_round}/{max_continue_rounds}] Output truncated (finish_reason=length, {len(accumulated_emitted_text)} chars); requesting seamless continuation..."
                )
                curr_messages = _build_continuation_messages(base_messages_for_continue, accumulated_emitted_text)
                continue

            # 4. Emit final tool_calls (if client tools) or finish
            if stream_err is not None and not parsed_tcs and not raw_content_parts and not accumulated_emitted_text:
                yield ("error", stream_err)
                return

            if parsed_tcs and not builtin_websearch_active:
                metrics.inc("tool_calls_parsed", len(parsed_tcs))
                if held_texts:
                    clean_pre = strip_all_tool_tags("".join(held_texts))
                    if clean_pre:
                        yield ("text", clean_pre)
                yield ("tool_calls", parsed_tcs)
                yield ("finish", "tool_calls")
            else:
                yield ("finish", turn_finish)
            return
    finally:
        metrics.dec("active_streams")


async def lines_to_events(
    lines_gen,
    extract_chunk_fn: Callable[[str], Tuple[Optional[str], str, str, Optional[List[Dict[str, Any]]], Optional[str], Optional[Dict[str, Any]]]],
    has_tools: bool,
    tools: Optional[List[Tool]] = None,
    tool_choice: Any = None,
) -> AsyncGenerator[Tuple[str, Any], None]:
    """Direct single-turn adapter for tests/callers supplying an already-open lines_gen."""
    parser = UnifiedStreamParser(has_tools=has_tools, tools=tools, tool_choice=tool_choice)
    chunk_id = f"chatcmpl-{int(time.time())}"
    latest_usage: Optional[Dict[str, Any]] = None
    stream_err: Optional[Exception] = None
    emitted_any = False

    try:
        async for line in lines_gen:
            if not line:
                continue
            line_str = line.strip()
            if not line_str.startswith("data:"):
                continue
            raw_data = line_str[5:].strip()
            if not raw_data or raw_data == "[DONE]":
                break

            try:
                cid, dc, dr, dtc, df, du = extract_chunk_fn(raw_data)
                if cid:
                    chunk_id = cid
                if du:
                    latest_usage = du
            except Exception:
                continue

            for kind, val in parser.feed(dc, dr, dtc, df, du):
                emitted_any = True
                yield (kind, val)

            if parser.should_stop_upstream:
                break
    except Exception as e:
        stream_err = e
        proxy_log(f"[Stream Error] {e}")
    finally:
        try:
            await lines_gen.aclose()
        except Exception:
            pass

    if parser.usage:
        latest_usage = parser.usage
    yield ("meta", {"chunk_id": chunk_id, "usage": latest_usage})

    final_evts = parser.finalize()
    if stream_err is not None and not emitted_any and not any(k == "tool_calls" for k, _ in final_evts):
        yield ("error", stream_err)
    for kind, val in final_evts:
        yield (kind, val)
