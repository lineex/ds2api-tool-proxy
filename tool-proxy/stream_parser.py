import re
import json
from typing import List, Dict, Any, Optional, Tuple
from models import Tool, ToolCall, FunctionCall
from tool_parser import (
    parse_xml_tool_calls,
    strip_all_tool_tags,
    normalize_tool_calls_with_schema,
    generate_call_id,
    _normalize_tool_tags,
    _scan_xml_envelope_spans,
    _find_json_objects,
)

_LT_PREFIXES = (
    "<tool_calls>",
    "<tool_call>",
    "<invoke",
    "<function_calls>",
    "<function_call>",
    "<function=",
    "<minimax:tool_call>",
    "<antml:function_calls>",
    "<antml:invoke",
    "<|dsml|",
    "<｜dsml｜",
    "<|tool",
    "<｜tool",
    "<think>",
    "<reasoning>",
    "<thought>",
    "<|thought|>",
    "<｜thought｜>",
)

_THINK_TAG_PAIRS = (
    ("<think>", "</think>"),
    ("<reasoning>", "</reasoning>"),
    ("<thought>", "</thought>"),
    ("<|thought|>", "<|/thought|>"),
    ("<｜thought｜>", "<｜/thought｜>"),
)

_IN_THINK_TOOL_ESCAPE_RE = re.compile(
    r"<(?:[|｜]dsml[|｜])?(?:tool_calls?|function_calls?)\s*>"
    r"|<[|｜]\s*tool[\s_▁]*calls?[\s_▁]*begin\s*[|｜]>"
    r"|<(?:minimax:tool_call|antml:function_calls)\s*>"
    r"|<invoke\s+[^>]*name=",
    re.IGNORECASE,
)

_HALLUCINATION_MARKERS = (
    "<tool_response",
    "<function_response",
    "</tool_response",
    "<|tool_response",
    "<｜tool_response",
    "<｜tool▁response",
    "\nobservation:",
    "\ntool output:",
    "\ntool result:",
    "\nexecution result:",
)


def _is_tool_choice_none(tool_choice: Any) -> bool:
    if isinstance(tool_choice, str):
        return tool_choice.strip().lower() == "none"
    if isinstance(tool_choice, dict):
        return str(tool_choice.get("type", "")).strip().lower() == "none"
    return False

_CONSECUTIVE_TOOL_PREFIXES = (
    "<tool_calls",
    "<tool_call",
    "<invoke",
    "<function",
    "<|dsml|",
    "<｜dsml｜",
    "<|tool",
    "<｜tool",
    "[tool_calls]",
)


class UnifiedStreamParser:
    """
    Protocol-agnostic, parameter-aware streaming parser for reasoning + text + tool calls.
    Eliminates premature cutoff on multi-invoke tool calls, backticks inside parameters,
    partial tag leakage, and post-tool hallucination runaway across OpenAI, Anthropic, and Responses APIs.
    """

    def __init__(
        self,
        has_tools: bool = False,
        tools: Optional[List[Tool]] = None,
        tool_choice: Any = None,
    ):
        self.has_tools = bool(has_tools) and not _is_tool_choice_none(tool_choice)
        self.tools = tools or []
        self.tool_choice = tool_choice

        self._text_buf: str = ""
        self._in_think: bool = False
        self._think_close_tag: str = "</think>"

        self._in_tool_buffer: bool = False
        self._tool_buf: str = ""
        self._tool_envelope: Optional[str] = None

        self._has_emitted_text: bool = False
        self._collected_tool_calls: List[ToolCall] = []
        self._post_tool_buf: str = ""
        self._native_calls: Dict[int, Dict[str, Any]] = {}

        self.upstream_finish_reason: Optional[str] = None
        self.usage: Optional[Dict[str, Any]] = None
        self.should_stop_upstream: bool = False
        self._finalized: bool = False

    def feed(
        self,
        delta_content: str = "",
        delta_reasoning: str = "",
        delta_tool_calls: Optional[List[Dict[str, Any]]] = None,
        finish_reason: Optional[str] = None,
        usage: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[str, Any]]:
        events: List[Tuple[str, Any]] = []

        if usage:
            self.usage = usage
        if finish_reason is not None:
            self.upstream_finish_reason = finish_reason

        if delta_reasoning:
            events.append(("reasoning", delta_reasoning))

        if delta_tool_calls:
            for item in delta_tool_calls:
                if not isinstance(item, dict):
                    continue
                idx = item.get("index")
                if idx is None:
                    idx = len(self._native_calls)
                entry = self._native_calls.setdefault(
                    idx,
                    {"id": None, "type": "function", "name": "", "arguments": ""},
                )
                if item.get("id"):
                    entry["id"] = item["id"]
                if item.get("type"):
                    entry["type"] = item["type"]
                fn = item.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments") is not None:
                        entry["arguments"] += str(fn["arguments"])

        if not delta_content:
            return events

        # Check post-tool continuation if tool calls already captured
        if self._collected_tool_calls and not self._in_tool_buffer:
            self._post_tool_buf += delta_content
            if self._inspect_post_tool_buf():
                return events

        self._text_buf += delta_content

        # Main parsing loop
        while self._text_buf or self._in_tool_buffer:
            if self._in_tool_buffer:
                prev_tool_len = len(self._tool_buf)
                if self._text_buf:
                    self._tool_buf += self._text_buf
                    self._text_buf = ""

                done, complete_part, remainder = self._check_tool_block_complete(check_from=max(0, prev_tool_len - 32))
                if not done:
                    break

                self._in_tool_buffer = False
                self._tool_buf = ""
                prev_env = self._tool_envelope
                self._tool_envelope = None

                clean_text, parsed_calls = parse_xml_tool_calls(
                    complete_part,
                    tools=self.tools,
                    allow_incomplete=False,
                    tool_choice=self.tool_choice,
                )
                if parsed_calls:
                    if clean_text:
                        self._emit_text(clean_text, events)
                    self._collected_tool_calls.extend(parsed_calls)
                    if remainder:
                        self._post_tool_buf += remainder
                        self._inspect_post_tool_buf()
                    if self.should_stop_upstream or not self._text_buf:
                        break
                    continue
                else:
                    if prev_env in ("fenced_json", "raw_json"):
                        self._emit_text(complete_part, events)
                    else:
                        stripped_text = strip_all_tool_tags(complete_part)
                        if stripped_text:
                            self._emit_text(stripped_text, events)
                    if remainder:
                        self._text_buf = remainder
                        continue
                    break

            if not self._text_buf:
                break

            if self._in_think:
                low = self._text_buf.lower()
                close_pos = low.find(self._think_close_tag)

                # Unclosed <think> recovery: if model starts emitting <tool_calls> directly inside thinking,
                # close the thinking block cleanly so the tool call is NOT swallowed as reasoning!
                escape_pos = -1
                if self.has_tools:
                    m_esc = _IN_THINK_TOOL_ESCAPE_RE.search(self._text_buf)
                    if m_esc:
                        escape_pos = m_esc.start()

                if escape_pos != -1 and (close_pos == -1 or escape_pos < close_pos):
                    think_chunk = self._text_buf[:escape_pos]
                    self._text_buf = self._text_buf[escape_pos:]
                    self._in_think = False
                    if think_chunk:
                        events.append(("reasoning", think_chunk))
                    continue

                if close_pos != -1:
                    think_chunk = self._text_buf[:close_pos]
                    self._text_buf = self._text_buf[close_pos + len(self._think_close_tag):]
                    self._in_think = False
                    if think_chunk:
                        events.append(("reasoning", think_chunk))
                    continue
                else:
                    hold_len = max(len(self._think_close_tag), 28 if self.has_tools else 0)
                    if len(self._text_buf) > hold_len:
                        emit_part = self._text_buf[:-hold_len]
                        self._text_buf = self._text_buf[-hold_len:]
                        if emit_part:
                            events.append(("reasoning", emit_part))
                    break

            # Normal mode: look for earliest <think>/<reasoning>/<thought> or tool trigger
            low = self._text_buf.lower()
            think_pos = -1
            found_think_open_len = 7
            found_think_close = "</think>"
            for t_open, t_close in _THINK_TAG_PAIRS:
                idx = low.find(t_open)
                if idx != -1 and (think_pos == -1 or idx < think_pos):
                    think_pos = idx
                    found_think_open_len = len(t_open)
                    found_think_close = t_close

            tool_trigger = self._find_tool_trigger() if self.has_tools else None
            tool_pos = tool_trigger[0] if tool_trigger else -1

            if think_pos != -1 and (tool_pos == -1 or think_pos < tool_pos):
                pre = self._text_buf[:think_pos]
                if pre:
                    self._emit_text(pre, events)
                self._text_buf = self._text_buf[think_pos + found_think_open_len:]
                self._in_think = True
                self._think_close_tag = found_think_close
                continue

            if tool_trigger is not None:
                t_pos, t_env = tool_trigger
                pre = self._text_buf[:t_pos]
                if pre:
                    self._emit_text(pre, events)
                self._tool_buf = self._text_buf[t_pos:]
                self._text_buf = ""
                self._in_tool_buffer = True
                self._tool_envelope = t_env
                continue

            safe_cut = self._compute_safe_holdback()
            if safe_cut > 0:
                emit_part = self._text_buf[:safe_cut]
                self._text_buf = self._text_buf[safe_cut:]
                if emit_part:
                    self._emit_text(emit_part, events)
            break

        return events

    def _inspect_post_tool_buf(self) -> bool:
        """
        Inspects _post_tool_buf after a complete tool call was parsed.
        Returns True if caller should keep waiting/stopping without moving text to _text_buf;
        returns False if _post_tool_buf was moved into _text_buf for another tool call.
        """
        post_low = self._post_tool_buf.lower()
        if any(hm in post_low for hm in _HALLUCINATION_MARKERS) or post_low.lstrip().startswith(("observation:", "tool output:", "tool result:")):
            self.should_stop_upstream = True
            self._post_tool_buf = ""
            return True

        stripped = self._post_tool_buf.lstrip()
        if not stripped:
            return True

        if stripped.startswith("```"):
            after_fence = stripped[3:].lstrip()
            if not after_fence:
                return True
            if any(after_fence.lower().startswith(p) for p in _CONSECUTIVE_TOOL_PREFIXES):
                self._text_buf += after_fence
                self._post_tool_buf = ""
                return False
            if len(after_fence) > 40 or any(hm in after_fence.lower() for hm in _HALLUCINATION_MARKERS):
                self.should_stop_upstream = True
                self._post_tool_buf = ""
            return True

        s_low = stripped.lower()
        if any(s_low.startswith(p) or p.startswith(s_low) for p in _CONSECUTIVE_TOOL_PREFIXES):
            if any(s_low.startswith(p) for p in _CONSECUTIVE_TOOL_PREFIXES) or len(stripped) >= 15:
                self._text_buf += self._post_tool_buf
                self._post_tool_buf = ""
                return False
            return True

        if len(stripped) > 40:
            self.should_stop_upstream = True
            self._post_tool_buf = ""
        return True

    def _emit_text(self, text: str, events: List[Tuple[str, Any]]):
        if not text:
            return
        self._has_emitted_text = True
        events.append(("text", text))

    def _find_tool_trigger(self) -> Optional[Tuple[int, str]]:
        buf = self._text_buf
        low = buf.lower()
        best: Optional[Tuple[int, str]] = None

        def consider(pos: int, env: str):
            nonlocal best
            if pos != -1 and (best is None or pos < best[0]):
                best = (pos, env)

        m_ds_calls = re.search(r"<[|｜]\s*tool[\s_▁]*calls[\s_▁]*begin\s*[|｜]>", low)
        if m_ds_calls:
            consider(m_ds_calls.start(), "ds_native_calls")

        m_ds_single = re.search(r"<[|｜]\s*tool[\s_▁]*call[\s_▁]*begin\s*[|｜]>", low)
        if m_ds_single:
            consider(m_ds_single.start(), "ds_native_single")

        for m in re.finditer(r"<(?:[|｜]dsml[|｜])?(?:function_calls?|tool_calls?)|<(?:minimax:tool_call|antml:function_calls)", low):
            tag_txt = m.group(0)
            if "tool_call" in tag_txt and "tool_calls" not in tag_txt and "minimax" not in tag_txt:
                consider(m.start(), "xml_tool_call")
            else:
                consider(m.start(), "xml_tool_calls")

        m_qwen = re.search(r"<function\s*=", low)
        if m_qwen:
            consider(m_qwen.start(), "qwen_function")

        m_inv = re.search(r"<(?:[|｜]dsml[|｜]|antml:)?invoke\s+", low)
        if m_inv:
            consider(m_inv.start(), "bare_invoke")

        m_mis = low.find("[tool_calls]")
        if m_mis != -1:
            consider(m_mis, "mistral")

        for fm in re.finditer(r"```(?:xml|json|tool_call|tool_calls|text)?\s*", low):
            after = low[fm.end():]
            if not after:
                continue
            if after.startswith(("<tool", "<invoke", "<function", "<|dsml|", "<｜dsml｜", "<|tool", "<｜tool", "<minimax:tool_call", "<antml:", "[tool_calls]")):
                if after.startswith(("<tool_calls", "<function_calls", "<|dsml|function_calls", "<｜dsml｜function_calls")):
                    consider(fm.start(), "xml_tool_calls")
                elif after.startswith("<tool_call"):
                    consider(fm.start(), "xml_tool_call")
                elif after.startswith("<function="):
                    consider(fm.start(), "qwen_function")
                elif after.startswith("<invoke"):
                    consider(fm.start(), "bare_invoke")
                else:
                    consider(fm.start(), "xml_tool_calls")
            elif re.match(r'^[\[{]\s*"(?:name|function|tool)"\s*:', after):
                consider(fm.start(), "fenced_json")

        if not self._has_emitted_text:
            lstripped = buf.lstrip()
            leading_ws = len(buf) - len(lstripped)
            if re.match(r'^[\[{]\s*"(?:name|function|tool)"\s*:', lstripped, flags=re.IGNORECASE):
                consider(leading_ws, "raw_json")

        return best

    def _compute_safe_holdback(self) -> int:
        buf = self._text_buf
        n = len(buf)
        hold_from = n

        lt_pos = buf.rfind("<")
        if lt_pos != -1:
            tail = buf[lt_pos:].lower()
            prefixes = _LT_PREFIXES if self.has_tools else ("<think>", "<reasoning>", "<thought>", "<|thought|>", "<｜thought｜>")
            if any(p.startswith(tail) for p in prefixes):
                hold_from = min(hold_from, lt_pos)

        if self.has_tools:
            br_pos = buf.rfind("[")
            if br_pos != -1:
                tail = buf[br_pos:].lower()
                if "[tool_calls]".startswith(tail):
                    hold_from = min(hold_from, br_pos)

            tick_pos = buf.rfind("```")
            if tick_pos != -1:
                after = buf[tick_pos + 3:]
                if len(after) < 35:
                    m_lang = re.match(r"^([a-zA-Z0-9_\-]*)\s*([\s\S]*)$", after)
                    if m_lang:
                        lang = m_lang.group(1).lower()
                        body = m_lang.group(2).lower()
                        possible_langs = ("", "xml", "json", "tool_call", "tool_calls", "text")
                        if any(pl.startswith(lang) for pl in possible_langs):
                            if not body or any(p.startswith(body) for p in (
                                "<tool_calls", "<tool_call", "<invoke", "<function", "<|dsml|", "<｜dsml｜", "<|tool", "<｜tool",
                                '{"name"', '{"function"', '{"tool"', '[{"name"', "[tool_calls]"
                            )) or re.match(r'^[\[{]\s*"?(?:name|function|tool)?', body):
                                hold_from = min(hold_from, tick_pos)
            elif buf.endswith(("`", "``")):
                strip_ticks = len(buf) - len(buf.rstrip("`"))
                hold_from = min(hold_from, n - strip_ticks)

            if not self._has_emitted_text:
                lstripped = buf.lstrip()
                if lstripped.startswith(("{", "[")) and len(lstripped) < 25:
                    if re.match(r'^[\[{]\s*(?:"(?:n|na|nam|name|f|fu|fun|func|funct|functi|functio|function|t|to|too|tool)?"?)?$', lstripped, flags=re.IGNORECASE):
                        hold_from = 0

        return max(0, hold_from)

    def _check_tool_block_complete(self, check_from: int = 0) -> Tuple[bool, str, str]:
        buf = self._tool_buf
        env = self._tool_envelope
        tail = buf[check_from:].lower()

        if env in ("xml_tool_calls", "xml_tool_call"):
            if "</" not in tail and "/>" not in tail and "```" not in tail:
                return False, "", ""
            tag_name = "tool_calls" if env == "xml_tool_calls" else "tool_call"
            norm = _normalize_tool_tags(buf)
            spans = _scan_xml_envelope_spans(norm, (tag_name,))
            if spans and spans[0][4]:
                fe = spans[0][3]
                if norm.lstrip().startswith("```"):
                    rem = norm[fe:]
                    m_close_fence = re.match(r"^\s*```", rem)
                    if m_close_fence:
                        fe += m_close_fence.end()
                    elif not rem.strip() or rem.strip() in ("`", "``"):
                        return False, "", ""
                return True, norm[:fe], norm[fe:]
            return False, "", ""

        if env == "ds_native_calls":
            if "end" not in tail:
                return False, "", ""
            m = re.search(r"<[|｜]\s*tool[\s_▁]*calls[\s_▁]*end\s*[|｜]>", buf.lower())
            if m:
                return True, buf[: m.end()], buf[m.end():]
            return False, "", ""

        if env == "ds_native_single":
            if "end" not in tail:
                return False, "", ""
            m = re.search(r"<[|｜]\s*tool[\s_▁]*call[\s_▁]*end\s*[|｜]>", buf.lower())
            if m:
                return True, buf[: m.end()], buf[m.end():]
            return False, "", ""

        if env == "qwen_function":
            if "</" not in tail:
                return False, "", ""
            m = re.search(r"</function\s*>", buf.lower())
            if m:
                return True, buf[: m.end()], buf[m.end():]
            return False, "", ""

        if env == "bare_invoke":
            if "</" not in tail and "/>" not in tail:
                return False, "", ""
            norm = _normalize_tool_tags(buf)
            m_self = re.match(r"^(?:```[a-zA-Z]*\s*)?<invoke\s+[^>]*/>", norm, flags=re.IGNORECASE)
            if m_self:
                return True, norm[: m_self.end()], norm[m_self.end():]
            spans = _scan_xml_envelope_spans(norm, ("invoke",))
            if spans and spans[0][4]:
                fe = spans[0][3]
                return True, norm[:fe], norm[fe:]
            return False, "", ""

        if env == "fenced_json":
            if "```" not in tail:
                return False, "", ""
            from tool_parser import repair_and_parse_json
            m_open = re.match(r"^```[a-zA-Z0-9_\-]*\s*", buf)
            start_search = m_open.end() if m_open else 3
            decoder = json.JSONDecoder()
            sub = buf[start_search:]
            first_brace = min([p for p in (sub.find("{"), sub.find("[")) if p != -1], default=-1)
            if first_brace != -1:
                try:
                    _, end_rel = decoder.raw_decode(sub[first_brace:])
                    after_json = start_search + first_brace + end_rel
                    m_close = re.match(r"^\s*```", buf[after_json:])
                    if m_close:
                        end_idx = after_json + m_close.end()
                        return True, buf[:end_idx], buf[end_idx:]
                    return False, "", ""
                except json.JSONDecodeError:
                    # Handle malformed JSON (trailing comma / single quotes / raw newlines) closed by ```
                    m_line_close = re.search(r"(?:\r?\n|^)```(?:\s|$)", sub[first_brace:])
                    if m_line_close:
                        body_candidate = sub[first_brace : first_brace + m_line_close.start()]
                        if repair_and_parse_json(body_candidate, allow_incomplete=False) is not None:
                            end_idx = start_search + first_brace + m_line_close.end()
                            return True, buf[:end_idx], buf[end_idx:]
                    return False, "", ""
            return False, "", ""

        if env in ("raw_json", "mistral"):
            if "}" not in tail and "]" not in tail:
                return False, "", ""
            objs = _find_json_objects(buf, allow_incomplete=False)
            if objs:
                decoder = json.JSONDecoder()
                first_brace = min([p for p in (buf.find("{"), buf.find("[")) if p != -1])
                try:
                    _, end_rel = decoder.raw_decode(buf[first_brace:])
                    end_idx = first_brace + end_rel
                    return True, buf[:end_idx], buf[end_idx:]
                except Exception:
                    pass
            return False, "", ""

        return False, "", ""

    def finalize(self, upstream_finish_reason: Optional[str] = None) -> List[Tuple[str, Any]]:
        if self._finalized:
            return []
        self._finalized = True

        if upstream_finish_reason is not None:
            self.upstream_finish_reason = upstream_finish_reason

        events: List[Tuple[str, Any]] = []
        truncated_by_length = str(self.upstream_finish_reason or "").lower() == "length"

        if self._in_think:
            rem_buf = self._text_buf
            self._text_buf = ""
            self._in_think = False
            # Salvage any tool call emitted at EOF inside unclosed <think>
            if self.has_tools:
                m_esc = _IN_THINK_TOOL_ESCAPE_RE.search(rem_buf)
                if m_esc:
                    think_part = rem_buf[: m_esc.start()].strip()
                    if think_part:
                        events.append(("reasoning", think_part))
                    self._text_buf = rem_buf[m_esc.start():]
                else:
                    rem_think = re.sub(r"</(?:think|reasoning|thought|[|｜]thought[|｜])>", "", rem_buf, flags=re.IGNORECASE).strip()
                    if rem_think:
                        events.append(("reasoning", rem_think))
            else:
                rem_think = re.sub(r"</(?:think|reasoning|thought|[|｜]thought[|｜])>", "", rem_buf, flags=re.IGNORECASE).strip()
                if rem_think:
                    events.append(("reasoning", rem_think))

        leftover = ""
        if self._in_tool_buffer:
            leftover = self._tool_buf + self._text_buf
            self._tool_buf = ""
            self._text_buf = ""
            self._in_tool_buffer = False
        elif self._text_buf:
            leftover = self._text_buf
            self._text_buf = ""

        if leftover:
            if self.has_tools:
                clean_text, parsed_calls = parse_xml_tool_calls(
                    leftover,
                    tools=self.tools,
                    allow_incomplete=True,
                    truncated_by_length=truncated_by_length,
                    tool_choice=self.tool_choice,
                )
                if parsed_calls:
                    if clean_text:
                        self._emit_text(clean_text, events)
                    self._collected_tool_calls.extend(parsed_calls)
                else:
                    cleaned = strip_all_tool_tags(leftover) if self._tool_envelope not in ("fenced_json", "raw_json") else leftover
                    if cleaned and not (truncated_by_length and "<invoke" in leftover.lower()):
                        self._emit_text(cleaned, events)
            else:
                self._emit_text(leftover, events)

        if self._post_tool_buf:
            if self.has_tools and self._collected_tool_calls:
                _, extra_calls = parse_xml_tool_calls(
                    self._post_tool_buf,
                    tools=self.tools,
                    allow_incomplete=True,
                    truncated_by_length=truncated_by_length,
                    tool_choice=self.tool_choice,
                )
                if extra_calls:
                    self._collected_tool_calls.extend(extra_calls)
            elif not self._collected_tool_calls:
                self._emit_text(strip_all_tool_tags(self._post_tool_buf), events)
            self._post_tool_buf = ""

        if self._native_calls:
            native_list: List[ToolCall] = []
            for idx in sorted(self._native_calls.keys()):
                entry = self._native_calls[idx]
                if entry.get("name") or entry.get("arguments"):
                    native_list.append(ToolCall(
                        id=entry.get("id") or generate_call_id(),
                        type=entry.get("type") or "function",
                        function=FunctionCall(
                            name=entry.get("name") or "",
                            arguments=entry.get("arguments") or "{}",
                        ),
                    ))
            if native_list:
                self._collected_tool_calls.extend(normalize_tool_calls_with_schema(native_list, self.tools))

        if self._collected_tool_calls:
            events.append(("tool_calls", self._collected_tool_calls))
            events.append(("finish", "tool_calls"))
        elif self.upstream_finish_reason in ("length", "content_filter"):
            events.append(("finish", self.upstream_finish_reason))
        else:
            events.append(("finish", "stop"))

        return events
