import json
import re
from typing import List, Dict, Any, Tuple, Optional


_RE_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af]")
_RE_TOOL_RESPONSE = re.compile(r"(<tool_response\b[^>]*>)([\s\S]*?)(</tool_response>)", re.IGNORECASE)
_RE_TOOLS_BLOCK = re.compile(r"(<tools>\s*)([\s\S]*?)(\s*</tools>)", re.IGNORECASE)
_RE_DATA_URI_B64 = re.compile(
    r"data:[a-zA-Z0-9/+.-]+;base64,[A-Za-z0-9+/=\s]{1024,}",
    re.IGNORECASE,
)


def strip_oversized_base64(text: str) -> str:
    """Replaces huge inline data:...;base64,... blobs (>1KB) with a compact placeholder."""
    if not text or ";base64," not in text.lower():
        return text

    def _repl(match: re.Match) -> str:
        raw = match.group(0)
        return f"[Base64 payload omitted ({len(raw)} chars)]"

    return _RE_DATA_URI_B64.sub(_repl, text)


def estimate_tokens(text: Any) -> int:
    """
    Fast, zero-dependency CJK + code + ASCII aware token estimator calibrated for DeepSeek/BPE tokenizers.
    - CJK characters: ~0.72 tokens/char (conservatively ~0.85 for budget safety)
    - ASCII / Latin / code: ~0.31 tokens/char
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


def estimate_payload_bytes(messages: List[Dict[str, Any]]) -> int:
    """Estimates exact UTF-8 JSON byte size of the serialized messages array."""
    try:
        return len(json.dumps(messages, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    except Exception:
        return sum(len(str(m.get("content", "")).encode("utf-8", errors="ignore")) + 40 for m in messages)


def _truncate_head_tail(text: str, max_chars: int, label: str = "内容") -> str:
    if len(text) <= max_chars:
        return text
    if max_chars < 320:
        keep = max(48, max_chars - 20)
        return text[:keep] + "...[truncated]"
    head_len = int(max_chars * 0.62)
    tail_len = max_chars - head_len - 80
    if tail_len < 100:
        tail_len = 100
        head_len = max(100, max_chars - tail_len - 80)
    omitted = max(0, len(text) - head_len - tail_len)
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


def _summarize_dropped_messages(dropped: List[Dict[str, Any]], max_summary_chars: int = 3200) -> str:
    lines: List[str] = ["[Earlier Conversation Summary (auto-compacted by proxy to fit upstream context window)]"]
    budget = max_summary_chars - len(lines[0]) - 64
    for idx, msg in enumerate(dropped, 1):
        role = msg.get("role", "unknown")
        raw = str(msg.get("content", "")).strip()
        if not raw:
            continue
        tool_names = re.findall(r'<invoke\s+name="([^"]+)"', raw)
        resp_names = re.findall(r'<tool_response\s+name="([^"]+)"', raw)
        if tool_names:
            snippet = f"Called tools: {', '.join(tool_names[:8])}"
        elif resp_names:
            first_line = raw.splitlines()[1:4]
            preview = " ".join(s.strip() for s in first_line if s.strip())[:140]
            snippet = f"Tool outputs ({', '.join(resp_names[:6])}): {preview}"
        else:
            snippet = re.sub(r"\s+", " ", raw)[:180]
        entry = f"- Turn {idx} ({role}): {snippet}"
        if budget - len(entry) - 1 < 0:
            lines.append(f"- ... ({len(dropped) - idx + 1} more earlier turns omitted)")
            break
        lines.append(entry)
        budget -= len(entry) + 1
    return "\n".join(lines)


def _slim_schema_dict(obj: Any, aggressive: bool = False, depth: int = 0) -> Any:
    """Losslessly compacts a JSON Schema dict by removing doc/metadata bloat while preserving structure."""
    if isinstance(obj, dict):
        out: Dict[str, Any] = {}
        drop_keys = {"$schema", "$id", "$comment", "title", "examples"}
        if aggressive:
            drop_keys.update({"default", "additionalProperties"})
        for k, v in obj.items():
            if k in drop_keys:
                continue
            if k == "description" and isinstance(v, str):
                if aggressive and depth >= 2:
                    continue
                lim = 60 if aggressive else 140
                out[k] = (v[:lim] + "...") if len(v) > lim else v
            else:
                out[k] = _slim_schema_dict(v, aggressive=aggressive, depth=depth + 1)
        return out
    if isinstance(obj, list):
        return [_slim_schema_dict(x, aggressive=aggressive, depth=depth + 1) for x in obj]
    return obj


def _parse_tool_json_objects(tools_inner: str) -> List[Dict[str, Any]]:
    """Extracts consecutive JSON objects from inside <tools>...</tools> (pretty or compact)."""
    objs: List[Dict[str, Any]] = []
    decoder = json.JSONDecoder()
    idx = 0
    n = len(tools_inner)
    while idx < n:
        while idx < n and tools_inner[idx] in " \t\r\n,":
            idx += 1
        if idx >= n:
            break
        if tools_inner[idx] != "{":
            nl = tools_inner.find("\n", idx)
            if nl == -1:
                break
            idx = nl + 1
            continue
        try:
            obj, end = decoder.raw_decode(tools_inner, idx)
            if isinstance(obj, dict):
                objs.append(obj)
            idx = end
        except Exception:
            break
    return objs


def _compact_tools_block_in_system(sys_content: str, aggressive: bool = False) -> str:
    """Minifies the <tools>...</tools> section inside system prompt while keeping every tool callable."""
    m = _RE_TOOLS_BLOCK.search(sys_content)
    if not m:
        return sys_content
    inner = m.group(2)
    objs = _parse_tool_json_objects(inner)
    if not objs:
        return sys_content

    slim_lines: List[str] = []
    for obj in objs:
        slimmed = dict(obj)
        if isinstance(slimmed.get("description"), str):
            lim = 70 if aggressive else 160
            desc = re.sub(r"\s+", " ", slimmed["description"]).strip()
            slimmed["description"] = (desc[:lim] + "...") if len(desc) > lim else desc
        if isinstance(slimmed.get("parameters"), dict):
            slimmed["parameters"] = _slim_schema_dict(slimmed["parameters"], aggressive=aggressive, depth=1)
        slim_lines.append(json.dumps(slimmed, ensure_ascii=False, separators=(",", ":")))

    new_inner = "\n".join(slim_lines)
    if len(new_inner) >= len(inner):
        return sys_content
    return sys_content[: m.start(2)] + new_inner + sys_content[m.end(2) :]


def _compact_system_prompt(sys_content: str, max_sys_tokens: int, aggressive: bool = False) -> str:
    """
    Compacts an oversized system prompt while keeping <tools>...</tools> and XML calling rules intact.
    1. Slims <tools> JSON schemas first.
    2. Head+tail compacts only the verbose non-tool prose before/after the proxy tool instructions.
    """
    if estimate_tokens(sys_content) <= max_sys_tokens:
        return sys_content

    cur = _compact_tools_block_in_system(sys_content, aggressive=False)
    if estimate_tokens(cur) <= max_sys_tokens:
        return cur

    if aggressive:
        cur = _compact_tools_block_in_system(cur, aggressive=True)
        if estimate_tokens(cur) <= max_sys_tokens:
            return cur

    # Preserve proxy's injected tool/reasoning block at the tail while trimming verbose upstream system prose
    marker_idx = cur.find("You have access to the following tools:")
    if marker_idx == -1:
        marker_idx = cur.find("<tools>")

    if marker_idx > 400:
        prose_part = cur[:marker_idx]
        tools_and_rules = cur[marker_idx:]
        tools_tokens = estimate_tokens(tools_and_rules)
        prose_budget_tokens = max(256, max_sys_tokens - tools_tokens - 64)
        prose_budget_chars = max(500, int(prose_budget_tokens * 2.1))
        if len(prose_part) > prose_budget_chars:
            cur = _truncate_head_tail(prose_part.strip(), prose_budget_chars, label="系统提示词") + "\n\n" + tools_and_rules
            if estimate_tokens(cur) <= max_sys_tokens:
                return cur
    elif marker_idx == -1:
        target_chars = max(600, int(max_sys_tokens * 2.1))
        if len(cur) > target_chars:
            return _truncate_head_tail(cur, target_chars, label="系统提示词")

    return cur


def _fold_middle_turns(
    compacted: List[Dict[str, Any]],
    body_start: int,
    keep_recent: int,
) -> Tuple[List[Dict[str, Any]], bool]:
    """Folds turns between first user goal (if any) and the last `keep_recent` messages into one ledger."""
    n = len(compacted)
    recent_start = max(body_start, n - max(1, keep_recent))
    if recent_start <= body_start:
        return compacted, False
    keep_first_goal = (
        body_start + 1
        if (keep_recent >= 2 and body_start < recent_start - 1 and compacted[body_start].get("role") == "user")
        else body_start
    )
    if recent_start <= keep_first_goal:
        return compacted, False

    middle = compacted[keep_first_goal:recent_start]
    summary_text = _summarize_dropped_messages(middle)
    head = compacted[:keep_first_goal]
    tail = compacted[recent_start:]

    merged: List[Dict[str, Any]] = list(head)
    if merged and merged[-1].get("role") == "user":
        merged[-1] = {
            "role": "user",
            "content": str(merged[-1].get("content", "")) + "\n\n" + summary_text,
        }
    else:
        merged.append({"role": "user", "content": summary_text})

    for tm in tail:
        if merged and merged[-1].get("role") == tm.get("role"):
            merged[-1] = {
                "role": tm["role"],
                "content": str(merged[-1].get("content", "")) + "\n\n" + str(tm.get("content", "")),
            }
        else:
            merged.append(tm)
    return merged, True


def compact_messages_for_context(
    messages: List[Dict[str, Any]],
    max_input_tokens: int,
    preserve_recent: int = 6,
    max_payload_bytes: Optional[int] = None,
    force_shrink: bool = False,
) -> Tuple[List[Dict[str, Any]], bool]:
    """
    Bulletproof, lossless-first multi-stage context compaction for long agent sessions.
    Enforces BOTH `max_input_tokens` and optional `max_payload_bytes` (for HTTP 413 protection).

    Stages:
      0. Strip giant inline base64 data URIs (>1KB).
      1. Head+tail compact verbose <tool_response> blocks in older turns (outside last `preserve_recent`).
      2. Head+tail compact very long older non-system messages.
      3. Fold oldest middle turns (keeping system + first user goal + recent window) into a concise ledger.
      3.5. Compact huge <tool_response> blocks inside recent turns too (largest single-turn explosion culprit).
      4A. Progressively narrow recent window (6 -> 4 -> 2) if still over limit.
      4B. Slim <tools> schemas and trim verbose system prose while preserving tool definitions & XML rules.
      4C. Guaranteed hard-budget proportional trim across non-system messages (no artificial 1200-char stall).
      4D. If `force_shrink=True` and nothing changed yet, shrink the largest message by 40% to guarantee progress.

    Returns: (compacted_messages, was_compacted)
    """
    if not messages or (max_input_tokens <= 0 and not max_payload_bytes):
        return messages, False

    def _fits(msgs: List[Dict[str, Any]]) -> bool:
        if max_input_tokens > 0 and estimate_messages_tokens(msgs) > max_input_tokens:
            return False
        if max_payload_bytes is not None and max_payload_bytes > 0 and estimate_payload_bytes(msgs) > max_payload_bytes:
            return False
        return True

    if not force_shrink and _fits(messages):
        return messages, False

    compacted = [dict(m) for m in messages]
    changed = False

    # Stage 0: Strip oversized inline base64 data URIs
    for m in compacted:
        c = m.get("content")
        if isinstance(c, str):
            cleaned = strip_oversized_base64(c)
            if cleaned != c:
                m["content"] = cleaned
                changed = True

    if not force_shrink and _fits(compacted):
        return compacted, changed

    has_sys = bool(compacted and compacted[0].get("role") == "system")
    body_start = 1 if has_sys else 0
    recent_start = max(body_start, len(compacted) - max(2, preserve_recent))

    # Stage 1: Compact verbose <tool_response> blocks in older messages
    for max_chars in (4000, 1600, 700):
        if _fits(compacted):
            return compacted, changed
        for i in range(body_start, recent_start):
            c = str(compacted[i].get("content", ""))
            new_c = _compact_tool_responses_in_content(c, max_block_chars=max_chars)
            if new_c != c:
                compacted[i]["content"] = new_c
                changed = True

    # Stage 2: Compact very long plain older messages (keep first user message more generous)
    if not _fits(compacted):
        for i in range(body_start, recent_start):
            c = str(compacted[i].get("content", ""))
            limit = 4000 if i == body_start else 1800
            if len(c) > limit:
                compacted[i]["content"] = _truncate_head_tail(c, limit, label="历史消息")
                changed = True

    # Stage 3: Fold oldest middle turns while retaining system + first user goal + recent window
    if not _fits(compacted):
        compacted, did_fold = _fold_middle_turns(compacted, body_start, max(2, preserve_recent))
        if did_fold:
            changed = True

    # Stage 3.5: Compact huge <tool_response> blocks inside the RECENT window (coding agents often read 500KB files!)
    if not _fits(compacted):
        # First compact all recent messages except the very latest turn
        for max_chars in (6000, 2400, 1000):
            if _fits(compacted):
                break
            for i in range(body_start, max(body_start, len(compacted) - 1)):
                c = str(compacted[i].get("content", ""))
                new_c = _compact_tool_responses_in_content(c, max_block_chars=max_chars)
                if new_c != c:
                    compacted[i]["content"] = new_c
                    changed = True
        # Then compact the very latest turn's tool_response blocks if STILL over budget
        for max_chars in (12000, 4000, 1500, 600):
            if _fits(compacted):
                break
            if len(compacted) > body_start:
                last_idx = len(compacted) - 1
                c = str(compacted[last_idx].get("content", ""))
                new_c = _compact_tool_responses_in_content(c, max_block_chars=max_chars)
                if new_c != c:
                    compacted[last_idx]["content"] = new_c
                    changed = True

    # Stage 4A: Progressively narrow recent window (4 -> 2) if still over budget
    for keep_r in (4, 2):
        if _fits(compacted):
            break
        if len(compacted) - body_start > keep_r + 1:
            compacted, did_fold = _fold_middle_turns(compacted, body_start, keep_r)
            if did_fold:
                changed = True

    # Stage 4B: Compact oversized system prompt (<tools> slimming + non-tool prose trimming)
    if not _fits(compacted) and has_sys:
        eff_token_cap = max_input_tokens if max_input_tokens > 0 else max(2048, int((max_payload_bytes or 200_000) / 3))
        sys_cap = max(800, int(eff_token_cap * 0.40))
        old_sys = str(compacted[0].get("content", ""))
        new_sys = _compact_system_prompt(old_sys, max_sys_tokens=sys_cap, aggressive=False)
        if new_sys != old_sys:
            compacted[0]["content"] = new_sys
            changed = True
        if not _fits(compacted):
            new_sys2 = _compact_system_prompt(str(compacted[0].get("content", "")), max_sys_tokens=max(600, int(eff_token_cap * 0.30)), aggressive=True)
            if new_sys2 != compacted[0]["content"]:
                compacted[0]["content"] = new_sys2
                changed = True

    # Stage 4C: Guaranteed hard-budget proportional trim across non-system messages
    for _pass in range(3):
        if _fits(compacted):
            break
        non_sys_indices = list(range(body_start, len(compacted)))
        if not non_sys_indices:
            break

        sys_tokens = estimate_tokens(compacted[0].get("content", "")) if has_sys else 0
        sys_bytes = len(str(compacted[0].get("content", "")).encode("utf-8", errors="ignore")) if has_sys else 0

        token_ratio = 1.0
        if max_input_tokens > 0:
            curr_tok = estimate_messages_tokens(compacted)
            if curr_tok > max_input_tokens:
                avail_tok = max(256, max_input_tokens - sys_tokens - 96)
                non_sys_tok = max(1, curr_tok - sys_tokens)
                token_ratio = min(token_ratio, max(0.08, (avail_tok / non_sys_tok) * 0.88))

        byte_ratio = 1.0
        if max_payload_bytes is not None and max_payload_bytes > 0:
            curr_bytes = estimate_payload_bytes(compacted)
            if curr_bytes > max_payload_bytes:
                avail_bytes = max(512, max_payload_bytes - sys_bytes - 512)
                non_sys_bytes = max(1, curr_bytes - sys_bytes)
                byte_ratio = min(byte_ratio, max(0.08, (avail_bytes / non_sys_bytes) * 0.88))

        shrink_ratio = min(token_ratio, byte_ratio)
        if shrink_ratio >= 0.99:
            shrink_ratio = 0.75

        any_trimmed = False
        # Give slightly more budget to the latest user turn than earlier turns
        for idx in non_sys_indices:
            c = str(compacted[idx].get("content", ""))
            if len(c) <= 200:
                continue
            weight = 1.15 if idx == len(compacted) - 1 else 0.85
            target_len = max(200, int(len(c) * shrink_ratio * weight))
            if target_len < len(c):
                compacted[idx]["content"] = _truncate_head_tail(c, target_len, label="超长文本")
                changed = True
                any_trimmed = True

        # If non-system messages are already tiny and system prompt alone exceeds budget, trim system prose
        if not any_trimmed and has_sys and not _fits(compacted):
            sc = str(compacted[0].get("content", ""))
            if len(sc) > 1200:
                compacted[0]["content"] = _truncate_head_tail(sc, max(800, int(len(sc) * 0.65)), label="系统提示词")
                changed = True
                any_trimmed = True

        if not any_trimmed:
            break

    # Stage 4D: Guaranteed monotonic progress when force_shrink=True (reactive upstream 400/413 recovery)
    if force_shrink and not changed:
        best_idx = -1
        best_len = 0
        for i in range(body_start, len(compacted)):
            clen = len(str(compacted[i].get("content", "")))
            if clen > best_len:
                best_len = clen
                best_idx = i
        if best_idx != -1 and best_len > 240:
            compacted[best_idx]["content"] = _truncate_head_tail(
                str(compacted[best_idx].get("content", "")),
                max(200, int(best_len * 0.55)),
                label="上下文",
            )
            changed = True
        elif has_sys:
            sc = str(compacted[0].get("content", ""))
            if len(sc) > 800:
                compacted[0]["content"] = _truncate_head_tail(sc, max(600, int(len(sc) * 0.60)), label="系统提示词")
                changed = True

    return compacted, changed


def dedup_continuation_prefix(accumulated: str, continuation: str, max_check: int = 300) -> str:
    """
    Removes accidental overlap when a model repeats the last few words/lines while auto-continuing
    from a finish_reason='length' truncation.
    """
    if not accumulated or not continuation:
        return continuation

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
    for overlap in range(head_limit, 5, -1):
        if tail.endswith(cleaned[:overlap]):
            return cleaned[overlap:]

    stripped_cont = cleaned.lstrip()
    if stripped_cont != cleaned:
        head_limit2 = min(len(tail), len(stripped_cont), max_check)
        for overlap in range(head_limit2, 5, -1):
            if tail.endswith(stripped_cont[:overlap]):
                return stripped_cont[overlap:]

    return cleaned
