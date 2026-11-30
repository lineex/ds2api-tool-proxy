import asyncio
import json
import time
import uuid
from typing import AsyncGenerator, Callable, Dict, Any, List, Optional, Tuple
from config import config
from models import Tool, ToolCall
from stream_parser import UnifiedStreamParser
from tool_parser import strip_all_tool_tags
from tool_validator import (
    validate_tool_calls,
    build_repair_messages,
    is_tool_choice_forcing_tool,
)
from web_search_executor import (
    BUILTIN_WEBSEARCH_TOOLS,
    execute_builtin_tool_call,
)
from message_converter import serialize_param_value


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
) -> AsyncGenerator[Tuple[str, Any], None]:
    """
    Unified Agentic Turn Orchestrator across OpenAI Chat, Anthropic Messages, and OpenAI Responses.
    Features:
    - Real-time zero-leak streaming via UnifiedStreamParser
    - Schema Pre-flight Validation + 1-shot Self-Correction Retry when enable_auto_repair is enabled
    - Autonomous Built-in WebSearch / WebFetch execution loop when enable_builtin_websearch is enabled
      and client supplied no tools
    Yields events:
      ("meta", {"chunk_id": ..., "usage": ...})
      ("reasoning", str)
      ("text", str)
      ("tool_calls", List[ToolCall])
      ("finish", str)
    """
    effective_tools = list(tools) if tools else (list(BUILTIN_WEBSEARCH_TOOLS) if builtin_websearch_active else [])
    effective_has_tools = bool(effective_tools)
    enable_repair = bool(getattr(config, "enable_auto_repair", True)) and effective_has_tools

    curr_messages = list(payload.get("messages", []))
    max_search_rounds = 3 if builtin_websearch_active else 0
    search_round = 0
    repair_used = False
    chunk_id = f"chatcmpl-{int(time.time())}"
    latest_usage: Optional[Dict[str, Any]] = None

    while True:
        # On final search round, keep parser tag-stripping active while instructing direct synthesis
        is_final_search_synthesis = builtin_websearch_active and search_round >= max_search_rounds
        round_has_tools = effective_has_tools
        round_payload = dict(payload)
        round_payload["messages"] = curr_messages
        round_payload["max_tokens"] = compute_max_tokens_fn(curr_messages, requested_max_tokens)

        force_tool_call = round_has_tools and not is_final_search_synthesis and is_tool_choice_forcing_tool(tool_choice)
        hold_text = force_tool_call and not repair_used and enable_repair

        parser = UnifiedStreamParser(
            has_tools=round_has_tools,
            tools=effective_tools,
            tool_choice=tool_choice,
        )

        lines_gen = stream_fn(upstream_url, round_payload, headers, fallback_url=fallback_url)
        held_texts: List[str] = []
        raw_content_parts: List[str] = []
        parsed_tcs: List[ToolCall] = []
        turn_finish = "stop"
        stream_err: Optional[Exception] = None

        try:
            async for line in lines_gen:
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
                            yield ("text", val)

                if parser.should_stop_upstream:
                    break
        except Exception as e:
            stream_err = e
            print(f"[AgentLoop Stream Error] {e}", flush=True)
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
                    yield ("text", val)
            elif kind == "tool_calls":
                parsed_tcs.extend(val)
            elif kind == "finish":
                turn_finish = val

        if parser.usage:
            latest_usage = parser.usage
        yield ("meta", {"chunk_id": chunk_id, "usage": latest_usage})

        # 1. Schema Validation + Self-Correction Retry (when tools present & repair allowed)
        if enable_repair and round_has_tools and not is_final_search_synthesis and not repair_used:
            should_validate = bool(parsed_tcs) or force_tool_call
            if should_validate:
                is_valid, err_summary = validate_tool_calls(parsed_tcs, effective_tools, tool_choice=tool_choice)
                if not is_valid:
                    repair_used = True
                    print(f"[AutoRepair] Schema validation failed ({err_summary}); running self-correction turn...", flush=True)
                    raw_assistant = "".join(raw_content_parts)
                    curr_messages = build_repair_messages(curr_messages, raw_assistant, err_summary)
                    continue

        # Flush held texts if we reached here without retrying
        if held_texts and not parsed_tcs:
            for ht in held_texts:
                yield ("text", ht)

        # 2. Built-in WebSearch Execution Loop (only when client sent NO tools & builtin search active)
        if builtin_websearch_active and parsed_tcs and search_round < max_search_rounds:
            search_round += 1
            search_summary = ", ".join(
                f"{tc.function.name}({tc.function.arguments})" for tc in parsed_tcs
            )
            print(f"[BuiltinSearch Round {search_round}] Executing: {search_summary[:200]}", flush=True)
            yield ("reasoning", f"\n[正在联网检索第 {search_round} 轮: {search_summary}]\n")

            results = await asyncio.gather(*(execute_builtin_tool_call(tc) for tc in parsed_tcs))

            # Append assistant <tool_calls> and user <tool_response> to conversation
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
            continue

        # 3. Emit final tool_calls (if client tools) or finish
        if stream_err is not None and not parsed_tcs and not raw_content_parts:
            yield ("error", stream_err)
            return

        if parsed_tcs and not builtin_websearch_active:
            if held_texts:
                clean_pre = strip_all_tool_tags("".join(held_texts))
                if clean_pre:
                    yield ("text", clean_pre)
            yield ("tool_calls", parsed_tcs)
            yield ("finish", "tool_calls")
        else:
            yield ("finish", turn_finish)
        return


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
        print(f"[Stream Error] {e}", flush=True)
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
