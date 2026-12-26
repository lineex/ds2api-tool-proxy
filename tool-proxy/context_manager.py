import json
import re
from typing import List, Dict, Any, Tuple, Optional


_RE_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_RE_TOOL_RESPONSE = re.compile(r"(<tool_response\b[^>]*>)([\s\S]*?)(</tool_response>)", re.IGNORECASE)


def estimate_tokens(text: Any) -> int:
    """
    Fast, zero-dependency CJK + code + ASCII aware token estimator calibrated for DeepSeek/BPE tokenizers.
    - CJK characters: ~0.72 tokens/char (conservatively ~0.85 for budget safety)
    - ASCII / Latin / code: ~0.30 tokens/char
    """
    if text is None:
        return 0
    if not isinstance(text, str):
        try:
            text = json.dumps(text, ensure_ascii=False)
        except Exception:
            text = str(text)
    if not text:
        return 0
    total_len = len(text)
    # Fast path for huge strings (> 200K chars): sample-based CJK ratio to stay O(1) ms
    if total_len > 200_000:
        sample = text[:50_000] + text[-50_000:]
        cjk_ratio = len(_RE_CJK.findall(sample)) / max(1, len(sample))
        cjk_count = int(total_len * cjk_ratio)
    else:
        cjk_count = len(_RE_CJK.findall(text))
    other_count = total_len - cjk_count
    return max(1, int(cjk_count * 0.85 + other_count * 0.31) + 1)


def estimate_messages_tokens(messages: List[Dict[str, Any]]) -> int:
    total = 16
    for m in messages:
        total += 8 + estimate_tokens(m.get("content", ""))
        if m.get("reasoning_content"):
            total += estimate_tokens(m["reasoning_content"])
    return total


def _truncate_head_tail(text: str, max_chars: int, label: str = "内容") -> str:
    if len(text) <= max_chars:
        return text
    if max_chars < 400:
        return text[:max_chars] + "...[truncated]"
    head_len = int(max_chars * 0.62)
    tail_len = max_chars - head_len - 80
    if tail_len < 120:
        tail_len = 120
        head_len = max(120, max_chars - tail_len - 80)
    omitted = len(text) - head_len - tail_len
    return (
        f"{text[:head_len]}\n\n"
        f"... [代理长上下文保护：已折叠中间 {omitted} 字符{label}，保留首尾关键片段] ...\n\n"
        f"{text[-tail_len:]}"
    )


def _compact_tool_responses_in_content(content: str, max_block_chars: int) -> str:
    if "<tool_response" not in content.lower() or len(content) <= max_block_chars:
        return content

    def _repl(match: re.Match) -> str:
        open_tag, body, close_tag = match.group(1), match.group(2), match.group(3)
        if len(body) <= max_block_chars:
            return match.group(0)
        compacted = _truncate_head_tail(body.strip(), max_block_chars, label="工具输出")
        return f"{open_tag}\n{compacted}\n{close_tag}"

    return _RE_TOOL_RESPONSE.sub(_repl, content)


def _summarize_dropped_messages(dropped: List[Dict[str, Any]], max_summary_chars: int = 4000) -> str:
    lines: List[str] = ["[Earlier Conversation Summary (auto-compacted by proxy to fit long-context window)]"]
    budget = max_summary_chars - len(lines[0]) - 64
    for idx, msg in enumerate(dropped, 1):
        role = msg.get("role", "unknown")
        raw = str(msg.get("content", "")).strip()
        if not raw:
            continue
        # Extract concise tool names if assistant called tools
        tool_names = re.findall(r'<invoke\s+name="([^"]+)"', raw)
        resp_names = re.findall(r'<tool_response\s+name="([^"]+)"', raw)
        if tool_names:
            snippet = f"Called tools: {', '.join(tool_names[:8])}"
        elif resp_names:
            first_line = raw.splitlines()[1:4]
            preview = " ".join(s.strip() for s in first_line if s.strip())[:160]
            snippet = f"Tool outputs ({', '.join(resp_names[:6])}): {preview}"
        else:
            snippet = re.sub(r"\s+", " ", raw)[:220]
        entry = f"- Turn {idx} ({role}): {snippet}"
        if budget - len(entry) - 1 < 0:
            lines.append(f"- ... ({len(dropped) - idx + 1} more earlier turns omitted)")
            break
        lines.append(entry)
        budget -= len(entry) + 1
    return "\n".join(lines)


def compact_messages_for_context(
    messages: List[Dict[str, Any]],
    max_input_tokens: int,
    preserve_recent: int = 6,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Smart, lossless-first multi-stage context compaction for long agent sessions.
    Never modifies the system prompt (with <tools>) or the most recent turns unless strictly necessary.

    Stages:
      1. Head+tail compact verbose <tool_response> blocks in older turns (outside last `preserve_recent`).
      2. Head+tail compact very long older non-system messages.
      3. Fold oldest middle turns (keeping system + first user goal + last `preserve_recent`) into a concise ledger.
      4. Emergency head+tail trim on oversized recent tool outputs if a single turn exceeds the entire context limit.

    Returns: (compacted_messages, was_compacted)
    """
    if not messages or max_input_tokens <= 0:
        return messages, False

    curr_tokens = estimate_messages_tokens(messages)
    if curr_tokens <= max_input_tokens:
        return messages, False

    compacted = [dict(m) for m in messages]
    changed = False

    has_sys = bool(compacted and compacted[0].get("role") == "system")
    body_start = 1 if has_sys else 0
    n = len(compacted)
    recent_start = max(body_start, n - max(2, preserve_recent))

    # Stage 1: Compact verbose <tool_response> blocks in older messages
    for max_chars in (4000, 1600, 700):
        if estimate_messages_tokens(compacted) <= max_input_tokens:
            return compacted, changed
        for i in range(body_start, recent_start):
            c = str(compacted[i].get("content", ""))
            new_c = _compact_tool_responses_in_content(c, max_block_chars=max_chars)
            if new_c != c:
                compacted[i]["content"] = new_c
                changed = True

    # Stage 2: Compact very long plain older messages (keep first user message more generous)
    if estimate_messages_tokens(compacted) > max_input_tokens:
        for i in range(body_start, recent_start):
            c = str(compacted[i].get("content", ""))
            limit = 4000 if i == body_start else 1800
            if len(c) > limit:
                compacted[i]["content"] = _truncate_head_tail(c, limit, label="历史消息")
                changed = True

    # Stage 3: Fold oldest middle turns while retaining system + first user goal + recent window
    if estimate_messages_tokens(compacted) > max_input_tokens and recent_start > body_start + 1:
        keep_first_goal = body_start + 1 if compacted[body_start].get("role") == "user" else body_start
        if recent_start > keep_first_goal:
            middle = compacted[keep_first_goal:recent_start]
            summary_text = _summarize_dropped_messages(middle)
            head = compacted[:keep_first_goal]
            tail = compacted[recent_start:]
            summary_msg = {"role": "user", "content": summary_text}
            merged: List[Dict[str, Any]] = list(head)
            if merged and merged[-1].get("role") == "user":
                merged[-1] = {
                    "role": "user",
                    "content": str(merged[-1].get("content", "")) + "\n\n" + summary_text,
                }
            else:
                merged.append(summary_msg)
            for tm in tail:
                if merged and merged[-1].get("role") == tm.get("role"):
                    merged[-1] = {
                        "role": tm["role"],
                        "content": str(merged[-1].get("content", "")) + "\n\n" + str(tm.get("content", "")),
                    }
                else:
                    merged.append(tm)
            compacted = merged
            changed = True

    # Stage 4: Emergency trim on huge single messages if STILL over upstream context window
    if estimate_messages_tokens(compacted) > max_input_tokens:
        sys_tokens = estimate_tokens(compacted[0].get("content", "")) if has_sys else 0
        avail_tokens = max(1024, max_input_tokens - sys_tokens - 256)
        non_sys_count = max(1, len(compacted) - body_start)
        per_msg_chars = max(1200, int((avail_tokens / non_sys_count) * 2.2))
        for i in range(body_start, len(compacted)):
            c = str(compacted[i].get("content", ""))
            if len(c) > per_msg_chars:
                compacted[i]["content"] = _truncate_head_tail(c, per_msg_chars, label="超长文本")
                changed = True

    return compacted, changed


def dedup_continuation_prefix(accumulated: str, continuation: str, max_check: int = 300) -> str:
    """
    Removes accidental overlap when a model repeats the last few words/lines while auto-continuing
    from a finish_reason='length' truncation.
    """
    if not accumulated or not continuation:
        return continuation

    # Strip boilerplate lead-ins models sometimes prepend on continuation
    cleaned = re.sub(
        r"^(?:(?:好的|当然|继续|接着上文|Sure|Certainly|Continuing|Here is the continuation)[，,：:\s]*\n*)",
        "",
        continuation,
        count=1,
        flags=re.IGNORECASE,
    )
    if not cleaned:
        return continuation

    tail = accumulated[-max_check:]
    head_limit = min(len(tail), len(cleaned), max_check)
    # Find longest exact suffix of `tail` matching prefix of `cleaned` (at least 6 chars to avoid false single-char drops)
    for overlap in range(head_limit, 5, -1):
        if tail.endswith(cleaned[:overlap]):
            return cleaned[overlap:]

    # Also check trimmed leading whitespace match
    stripped_cont = cleaned.lstrip()
    if stripped_cont != cleaned:
        head_limit2 = min(len(tail), len(stripped_cont), max_check)
        for overlap in range(head_limit2, 5, -1):
            if tail.endswith(stripped_cont[:overlap]):
                return stripped_cont[overlap:]

    return cleaned
