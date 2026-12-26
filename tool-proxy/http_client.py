import asyncio
import json
import queue
import re
import threading
import time
import httpx
from typing import AsyncGenerator, Dict, Any, Optional, Tuple
from fastapi import HTTPException
from config import config
from context_manager import (
    compact_messages_for_context,
    estimate_messages_tokens,
    estimate_payload_bytes,
)
from metrics import metrics, proxy_log


# ==================== Adaptive Upstream Context Ceiling Memory ====================

_LIMITS_LOCK = threading.Lock()
_UPSTREAM_LIMITS: Dict[Tuple[str, str], Dict[str, Any]] = {}
_LEARNED_LIMIT_TTL_SECONDS = 1800.0


def _limit_key(url: str, model: str) -> Tuple[str, str]:
    return (str(url or "").strip().rstrip("/"), str(model or "").strip().lower())


def get_learned_upstream_limits(url: str, model: str) -> Tuple[Optional[int], Optional[int]]:
    """Returns (learned_max_input_tokens, learned_max_body_bytes) if recently observed."""
    key = _limit_key(url, model)
    now = time.time()
    with _LIMITS_LOCK:
        entry = _UPSTREAM_LIMITS.get(key)
        if not entry:
            return None, None
        if now - entry.get("ts", 0.0) > _LEARNED_LIMIT_TTL_SECONDS:
            _UPSTREAM_LIMITS.pop(key, None)
            return None, None
        return entry.get("max_input_tokens"), entry.get("max_body_bytes")


def get_effective_input_cap(url: str, model: str, configured_soft_cap: int) -> Tuple[int, Optional[int]]:
    """Combines configured context cap with any learned real upstream ceiling."""
    learned_toks, learned_bytes = get_learned_upstream_limits(url, model)
    eff_toks = configured_soft_cap
    if learned_toks and learned_toks > 0:
        eff_toks = min(eff_toks, learned_toks)
    return max(2048, eff_toks), learned_bytes


def record_upstream_limits(
    url: str,
    model: str,
    max_input_tokens: Optional[int] = None,
    max_body_bytes: Optional[int] = None,
):
    key = _limit_key(url, model)
    with _LIMITS_LOCK:
        cur = dict(_UPSTREAM_LIMITS.get(key) or {})
        if max_input_tokens and max_input_tokens >= 1024:
            prev_t = cur.get("max_input_tokens")
            cur["max_input_tokens"] = min(prev_t, max_input_tokens) if prev_t else max_input_tokens
        if max_body_bytes and max_body_bytes >= 8192:
            prev_b = cur.get("max_body_bytes")
            cur["max_body_bytes"] = min(prev_b, max_body_bytes) if prev_b else max_body_bytes
        cur["ts"] = time.time()
        _UPSTREAM_LIMITS[key] = cur


def clear_upstream_limits():
    with _LIMITS_LOCK:
        _UPSTREAM_LIMITS.clear()


# ==================== Context / Payload Error Detection & Extraction ====================

_CONTEXT_ERROR_KEYWORDS = (
    "max_tokens",
    "max_completion_tokens",
    "context length",
    "context_length",
    "context window",
    "context_window",
    "context size",
    "context_size",
    "context too large",
    "context_too_large",
    "context is too",
    "maximum context",
    "max context",
    "max_model_len",
    "completion tokens",
    "context_length_exceeded",
    "request_too_large",
    "payload too large",
    "entity too large",
    "body too large",
    "request too large",
    "input too large",
    "prompt too large",
    "message too large",
    "too large",
    "too_large",
    "too big",
    "prompt is too long",
    "prompt too long",
    "input is too long",
    "input too long",
    "message too long",
    "messages too long",
    "content too long",
    "text too long",
    "too long",
    "too_long",
    "too many tokens",
    "token limit",
    "tokens exceed",
    "input tokens",
    "string_above_max_length",
    "above_max_length",
    "content_length_exceeded",
    "length_exceeded",
    "exceeds the model",
    "exceeds maximum",
    "exceeds max",
    "exceeds the limit",
    "exceeds limit",
    "exceeded the maximum",
    "上下文",
    "过长",
    "过大",
    "超长",
    "超限",
    "超出最大",
)

_NON_CONTEXT_EXCLUSIONS = (
    "invalid_api_key",
    "invalid api key",
    "unauthorized",
    "insufficient_quota",
    "billing",
    "rate limit",
    "rate_limit",
    "too many requests",
    "rpm limit",
    "tpm limit",
)

_BODY_BYTE_ERROR_HINTS = (
    "payload too large",
    "entity too large",
    "request body too large",
    "body too large",
    "request_too_large",
    "request too large",
    "post too large",
    "请求体过大",
)


def is_context_limit_error(status_code: int, err_body: str) -> bool:
    """Returns True if an upstream error indicates prompt/context/body size exceeded."""
    if status_code == 413:
        return True
    if not err_body:
        return False
    low = err_body.lower()
    # Avoid misclassifying pure rate-limit / auth errors unless explicit size/context words are present
    has_strong_context = any(
        k in low
        for k in (
            "too large", "too_large", "too long", "too_long", "context", "max_model_len",
            "prompt", "payload", "body too", "entity too", "max_tokens", "上下文", "过长", "过大", "超长", "超限",
        )
    )
    if not has_strong_context and any(ex in low for ex in _NON_CONTEXT_EXCLUSIONS):
        return False
    return any(k in low for k in _CONTEXT_ERROR_KEYWORDS)


def extract_numeric_context_limits(err_body: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Extracts (max_context_tokens, actual_prompt_tokens) from common vLLM / OpenAI / Anthropic /
    DeepSeek / gateway error messages. Returns (None, None) if unnumbered.
    """
    if not err_body:
        return None, None
    low = err_body.lower()

    # 1. vLLM / OpenAI: "maximum context length is 131072 tokens... (145000 in the messages, ..."
    m = re.search(r"maximum context length is (\d+) tokens[\s\S]*?(\d+)\s+in the messages", low)
    if m:
        return int(m.group(1)), int(m.group(2))

    # 2. Anthropic: "prompt is too long: 215000 tokens > 200000 maximum"
    m = re.search(r"(\d+)\s*tokens?\s*>\s*(\d+)\s*(?:maximum|max|limit)", low)
    if m:
        return int(m.group(2)), int(m.group(1))

    # 3. OpenAI / Groq / Together: "Limit 128000, Requested 156000"
    m = re.search(r"limit[:\s]+(\d+)[\s,;]+requested[:\s]+(\d+)", low)
    if m:
        return int(m.group(1)), int(m.group(2))

    # 4. "Your input (145000 tokens) exceeds maximum context length (131072)" / "Prompt length (180000) exceeds max_model_len (131072)"
    m = re.search(
        r"(?:prompt|input|message|context)[\s\w]{0,20}?\(?(\d+)(?:\s*tokens?)?\)?\s*(?:exceeds?|is greater than|>)\s*(?:the\s+)?(?:model'?s\s+)?(?:maximum|max_model_len|max\s+context(?:\s+length)?|limit)[\s\w]{0,16}?\(?(\d+)\)?",
        low,
    )
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if b > 0 and a > b:
            return b, a

    # 5. Single max context number: "maximum context length is 131072" / "max_model_len (65536)" / "最大上下文为 131072"
    m = re.search(
        r"(?:maximum context length|max_model_len|context[_\s]window|context[_\s]length[_\s]limit|max[_\s]context|最大上下文(?:长度)?)\s*(?:is|of|:|=|为|是)?\s*\(?(\d{4,7})\)?",
        low,
    )
    if m:
        val = int(m.group(1))
        if 2048 <= val <= 4_000_000:
            return val, None

    return None, None


def adjust_payload_for_token_limit_error(
    req_payload: Dict[str, Any],
    err_body: str,
    status_code: int = 400,
    shrink_attempt: int = 0,
) -> bool:
    """
    Self-healing HTTP 400/413/422/500/200-SSE payload adapter:
    1. Strips unsupported optional/reasoning parameters if upstream rejects them.
    2. Extracts numeric context limits across OpenAI/vLLM/Anthropic/DeepSeek formats and compacts directly to fit.
    3. Handles unnumbered "too large" / HTTP 413 / "prompt too long" errors with progressive aggressive
       compaction (55% -> 50% -> 45% -> 40% -> 35% -> 30%) on BOTH tokens and UTF-8 JSON bytes!
    4. Steps down max_tokens safely when completion token cap is exceeded.
    """
    low = (err_body or "").lower()

    # 1. Strip unsupported optional / reasoning parameters if upstream rejects them (HTTP 400/422)
    if status_code in (400, 422):
        opt_params = (
            "reasoning_effort",
            "reasoning",
            "enable_thinking",
            "thinking",
            "thinking_budget",
            "chat_template_kwargs",
            "seed",
            "response_format",
            "presence_penalty",
            "frequency_penalty",
            "stop",
        )
        has_reject_hint = any(
            hint in low
            for hint in ("unsupported", "not permitted", "unexpected", "unknown", "invalid", "extra", "unrecognized")
        )
        if has_reject_hint:
            stripped_any = False
            for opt_param in opt_params:
                if opt_param in req_payload and opt_param in low:
                    req_payload.pop(opt_param, None)
                    stripped_any = True
            if stripped_any:
                return True

    # 2. Check if this is a context / token / payload size error
    if not is_context_limit_error(status_code, err_body):
        return False

    is_byte_limit = status_code == 413 or any(h in low for h in _BODY_BYTE_ERROR_HINTS)
    has_msgs = isinstance(req_payload.get("messages"), list) and len(req_payload["messages"]) > 0

    # Pattern A: Explicit numeric context limit extracted from error message
    max_len, msg_toks = extract_numeric_context_limits(err_body)
    if max_len is not None:
        curr_est = estimate_messages_tokens(req_payload["messages"]) if has_msgs else 0
        observed_in = max(msg_toks or 0, curr_est)
        # Case A1: Input itself exceeds or crowds max_len -> compact directly to fit with headroom!
        if has_msgs and (observed_in >= max_len - 1024 or (msg_toks is not None and msg_toks >= max_len - 1024)):
            reserve_out = min(8192, max(1024, max_len // 5))
            # Apply 0.85 safety multiplier against tokenizer mismatch between our estimator and upstream
            target_in = max(1024, int((max_len - reserve_out - 256) * (0.85 if shrink_attempt == 0 else 0.72)))
            preserve = 6 if shrink_attempt == 0 else (4 if shrink_attempt == 1 else 2)
            compacted, was_compacted = compact_messages_for_context(
                req_payload["messages"],
                max_input_tokens=target_in,
                preserve_recent=preserve,
                force_shrink=True,
            )
            if was_compacted:
                req_payload["messages"] = compacted
                metrics.inc("context_compressions")
                new_in = estimate_messages_tokens(compacted)
                curr_max = req_payload.get("max_tokens")
                safe_out = max(512, min(int(curr_max) if isinstance(curr_max, int) else reserve_out, max(1024, max_len - new_in - 512)))
                req_payload["max_tokens"] = safe_out
                return True
        # Case A2: Prompt fits, only max_tokens overflowed max_len
        curr_max = req_payload.get("max_tokens")
        safe_max = max(512, max_len - (msg_toks or curr_est) - 256)
        if isinstance(curr_max, int) and safe_max < curr_max:
            req_payload["max_tokens"] = safe_max
            return True

    # Pattern B: Completion-only cap ("at most 65536 completion tokens" / "max_tokens must be <= 32768")
    is_pure_output_cap = (
        not is_byte_limit
        and any(k in low for k in ("max_tokens", "max_completion_tokens", "completion tokens"))
        and not any(k in low for k in ("too large", "too_large", "prompt", "input", "messages", "context_length_exceeded", "上下文", "过长", "过大"))
    )
    if is_pure_output_cap and "max_tokens" in req_payload:
        curr_max = req_payload.get("max_tokens")
        if not isinstance(curr_max, int):
            req_payload.pop("max_tokens", None)
            return True
        m_cap = re.search(r"(?:at most|must be\s*(?:<=|less than or equal to)|maximum(?:\s+value)?(?:\s+is)?)\s*(\d+)", low)
        if m_cap:
            cap_val = int(m_cap.group(1))
            safe_max = max(512, cap_val - 64)
            if safe_max < curr_max:
                req_payload["max_tokens"] = safe_max
                return True
        if curr_max > 65536:
            req_payload["max_tokens"] = 65536
            return True
        elif curr_max > 16384:
            req_payload["max_tokens"] = 16384
            return True
        else:
            req_payload.pop("max_tokens", None)
            return True

    # Pattern C: Unnumbered "too large" / HTTP 413 / "prompt too long" / "context too large" -> progressive shrink!
    if has_msgs:
        ratios = (0.55, 0.50, 0.45, 0.40, 0.35, 0.30)
        ratio = ratios[min(shrink_attempt, len(ratios) - 1)]
        curr_est = estimate_messages_tokens(req_payload["messages"])
        curr_bytes = estimate_payload_bytes(req_payload["messages"])

        target_in = max(1024, int(curr_est * ratio))
        target_bytes = max(8192, int(curr_bytes * ratio)) if is_byte_limit else None
        preserve = 6 if shrink_attempt == 0 else (4 if shrink_attempt == 1 else 2)

        compacted, was_compacted = compact_messages_for_context(
            req_payload["messages"],
            max_input_tokens=target_in,
            preserve_recent=preserve,
            max_payload_bytes=target_bytes,
            force_shrink=True,
        )
        if was_compacted:
            req_payload["messages"] = compacted
            metrics.inc("context_compressions")
            # Also safely step down max_tokens so input + max_tokens doesn't re-trigger context overflow
            curr_max = req_payload.get("max_tokens")
            if isinstance(curr_max, int):
                out_cap = 32768 if shrink_attempt == 0 else (16384 if shrink_attempt == 1 else 8192)
                if curr_max > out_cap:
                    req_payload["max_tokens"] = out_cap
            return True

    # Pattern D: Final fallback step-down of max_tokens if messages could not be shrunk further
    if "max_tokens" in req_payload:
        curr_max = req_payload.get("max_tokens")
        if not isinstance(curr_max, int):
            req_payload.pop("max_tokens", None)
            return True
        if curr_max > 65536:
            req_payload["max_tokens"] = 65536
            return True
        elif curr_max > 16384:
            req_payload["max_tokens"] = 16384
            return True
        elif curr_max > 4096:
            req_payload["max_tokens"] = 4096
            return True
        else:
            req_payload.pop("max_tokens", None)
            return True

    return False


def _extract_inline_stream_error(line: str) -> Optional[str]:
    """
    Detects upstream gateways that return HTTP 200 with an inline JSON/SSE error payload
    like `{"error": {"message": "context too large"}}` or `data: {"error": ...}`.
    """
    s = line.strip()
    if not s:
        return None
    if s.startswith("data:"):
        s = s[5:].strip()
    if not s or s == "[DONE]" or not s.startswith("{"):
        return None
    if '"error"' not in s and '"detail"' not in s:
        return None
    try:
        obj = json.loads(s)
    except Exception:
        return None
    if not isinstance(obj, dict) or obj.get("choices"):
        return None
    err = obj.get("error") or obj.get("detail")
    if not err:
        return None
    return json.dumps(err, ensure_ascii=False) if not isinstance(err, str) else err


_CLIENT_LOCK = threading.Lock()


def create_client(timeout_val: Optional[float] = None) -> httpx.Client:
    t = float(config.timeout_seconds) if timeout_val is None else timeout_val
    transport = httpx.HTTPTransport(retries=3, verify=False)
    limits = httpx.Limits(max_keepalive_connections=20, max_connections=60, keepalive_expiry=60.0)
    kwargs = {
        "trust_env": False,
        "transport": transport,
        "limits": limits,
        "timeout": httpx.Timeout(t, connect=15.0),
    }
    if config.upstream_proxy and config.upstream_proxy.strip():
        kwargs["proxy"] = config.upstream_proxy.strip()
    return httpx.Client(**kwargs)


_CLIENT = create_client()


def get_sync_client() -> httpx.Client:
    with _CLIENT_LOCK:
        return _CLIENT


def refresh_sync_client():
    global _CLIENT
    clear_upstream_limits()
    with _CLIENT_LOCK:
        old = _CLIENT
        _CLIENT = create_client()
    try:
        old.close()
    except Exception:
        pass


async def stream_upstream_lines(
    url: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    fallback_url: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """
    Ultra-resilient stream reader using a persistent HTTP keep-alive connection pool.
    Features:
    - Handles HTTP 400, 413 (Payload Too Large), 422, 500 context-too-large errors AND HTTP 200 inline JSON/SSE errors
    - Progressive reactive compaction + max_tokens step-down across up to 6 recovery rounds
    - Adaptive learning of upstream's real token/byte ceiling so subsequent turns never hit "too large" again
    - Graceful recovery on mid-stream TCP EOF once data has arrived
    """
    q: queue.Queue = queue.Queue(maxsize=1000)
    stop_sentinel = object()
    cancel_event = threading.Event()

    def safe_put(item: Any) -> bool:
        while not cancel_event.is_set():
            try:
                q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def worker():
        chosen_url = url
        max_attempts = 7
        req_headers = dict(headers)
        req_payload = dict(payload)
        model_id = str(req_payload.get("model") or config.default_model or "")
        received_lines = 0
        shrink_attempt = 0
        net_retries = 0
        last_failed_tokens: Optional[int] = None
        last_failed_bytes: Optional[int] = None
        last_was_byte_limit = False

        # Apply any previously learned real upstream ceiling BEFORE sending first request
        if bool(getattr(config, "enable_context_compression", True)) and isinstance(req_payload.get("messages"), list):
            learned_toks, learned_bytes = get_learned_upstream_limits(chosen_url, model_id)
            if learned_toks or learned_bytes:
                compacted, did_c = compact_messages_for_context(
                    req_payload["messages"],
                    max_input_tokens=learned_toks or 1048576,
                    max_payload_bytes=learned_bytes,
                )
                if did_c:
                    req_payload["messages"] = compacted
                    metrics.inc("context_compressions")
                    proxy_log(
                        f"[ContextManager] Proactively compacted using learned upstream limit "
                        f"(tokens<={learned_toks}, bytes<={learned_bytes})."
                    )

        try:
            for attempt in range(max_attempts):
                if cancel_event.is_set():
                    return
                client = get_sync_client()
                try:
                    with client.stream("POST", chosen_url, json=req_payload, headers=req_headers) as resp:
                        if not safe_put(("status", resp.status_code)):
                            return
                        if resp.status_code != 200:
                            err_body = resp.read().decode("utf-8", errors="ignore")
                            proxy_log(
                                f"[HTTPClient Upstream Error HTTP {resp.status_code}] (attempt {attempt+1}/{max_attempts}, url={chosen_url}): {err_body[:300]}"
                            )
                            can_self_heal = resp.status_code in (400, 413, 422) or (
                                resp.status_code == 500 and is_context_limit_error(500, err_body)
                            )
                            if can_self_heal and attempt < max_attempts - 1:
                                pre_toks = estimate_messages_tokens(req_payload["messages"]) if isinstance(req_payload.get("messages"), list) else 0
                                pre_bytes = estimate_payload_bytes(req_payload["messages"]) if isinstance(req_payload.get("messages"), list) else 0
                                explicit_max_len, _ = extract_numeric_context_limits(err_body)
                                adjusted = adjust_payload_for_token_limit_error(
                                    req_payload,
                                    err_body,
                                    status_code=resp.status_code,
                                    shrink_attempt=shrink_attempt,
                                )
                                if adjusted:
                                    if is_context_limit_error(resp.status_code, err_body):
                                        shrink_attempt += 1
                                        last_failed_tokens = pre_toks
                                        last_failed_bytes = pre_bytes
                                        last_was_byte_limit = resp.status_code == 413 or any(
                                            h in err_body.lower() for h in _BODY_BYTE_ERROR_HINTS
                                        )
                                        if explicit_max_len:
                                            reserve = min(8192, max(1024, explicit_max_len // 5))
                                            record_upstream_limits(
                                                chosen_url,
                                                model_id,
                                                max_input_tokens=max(2048, int((explicit_max_len - reserve) * 0.85)),
                                            )
                                    post_toks = estimate_messages_tokens(req_payload["messages"]) if isinstance(req_payload.get("messages"), list) else 0
                                    proxy_log(
                                        f"[HTTPClient Auto-Adjust] HTTP {resp.status_code} self-healed "
                                        f"(tokens {pre_toks}->{post_toks}, max_tokens={req_payload.get('max_tokens')}, "
                                        f"msgs={len(req_payload.get('messages', []))}); retrying..."
                                    )
                                    continue
                            if resp.status_code in (404, 502) and fallback_url and chosen_url != fallback_url:
                                chosen_url = fallback_url
                                time.sleep(0.2)
                                continue
                            if resp.status_code in (502, 503, 504) and net_retries < 3 and attempt < max_attempts - 1:
                                net_retries += 1
                                time.sleep(0.5)
                                continue
                            metrics.inc("upstream_errors")
                            safe_put(("error", HTTPException(status_code=resp.status_code, detail=err_body or f"Upstream error HTTP {resp.status_code}")))
                            return

                        # HTTP 200: check first non-empty line(s) for inline JSON/SSE error before emitting
                        retry_inline_error = False
                        for line in resp.iter_lines():
                            if cancel_event.is_set():
                                return
                            if received_lines == 0:
                                inline_err = _extract_inline_stream_error(line)
                                if inline_err and attempt < max_attempts - 1:
                                    proxy_log(
                                        f"[HTTPClient Inline 200 Error] (attempt {attempt+1}/{max_attempts}): {inline_err[:300]}"
                                    )
                                    pre_toks = estimate_messages_tokens(req_payload["messages"]) if isinstance(req_payload.get("messages"), list) else 0
                                    pre_bytes = estimate_payload_bytes(req_payload["messages"]) if isinstance(req_payload.get("messages"), list) else 0
                                    explicit_max_len, _ = extract_numeric_context_limits(inline_err)
                                    adjusted = adjust_payload_for_token_limit_error(
                                        req_payload,
                                        inline_err,
                                        status_code=400,
                                        shrink_attempt=shrink_attempt,
                                    )
                                    if adjusted:
                                        if is_context_limit_error(400, inline_err):
                                            shrink_attempt += 1
                                            last_failed_tokens = pre_toks
                                            last_failed_bytes = pre_bytes
                                            if explicit_max_len:
                                                reserve = min(8192, max(1024, explicit_max_len // 5))
                                                record_upstream_limits(
                                                    chosen_url,
                                                    model_id,
                                                    max_input_tokens=max(2048, int((explicit_max_len - reserve) * 0.85)),
                                                )
                                        proxy_log(
                                            f"[HTTPClient Auto-Adjust] Inline 200 error self-healed -> retrying..."
                                        )
                                        retry_inline_error = True
                                        break
                            if line.strip():
                                received_lines += 1
                            if not safe_put(("line", line)):
                                return

                        if retry_inline_error:
                            continue

                        # If we succeeded after reactive compaction, learn the safe ceiling for future turns!
                        if shrink_attempt > 0 and received_lines > 0 and isinstance(req_payload.get("messages"), list):
                            ok_toks = estimate_messages_tokens(req_payload["messages"])
                            ok_bytes = estimate_payload_bytes(req_payload["messages"])
                            learned_t = max(ok_toks, int((last_failed_tokens or ok_toks) * 0.80))
                            learned_b = max(ok_bytes, int((last_failed_bytes or ok_bytes) * 0.80)) if last_was_byte_limit else None
                            record_upstream_limits(chosen_url, model_id, max_input_tokens=learned_t, max_body_bytes=learned_b)
                            proxy_log(
                                f"[ContextManager] Learned upstream ceiling for {model_id}: "
                                f"max_input_tokens~={learned_t}" + (f", max_body_bytes~={learned_b}" if learned_b else "")
                            )
                        return

                except (httpx.RemoteProtocolError, httpx.ReadError) as stream_err:
                    if cancel_event.is_set():
                        return
                    if received_lines > 0:
                        proxy_log(
                            f"[HTTPClient Stream Partial/EOF] Upstream closed after {received_lines} lines ({stream_err}); flushing received content."
                        )
                        return
                    proxy_log(
                        f"[HTTPClient Read/Protocol Error] (attempt {attempt+1}/{max_attempts}) URL: {chosen_url}: {stream_err}"
                    )
                    if net_retries < 3 and attempt < max_attempts - 1:
                        net_retries += 1
                        time.sleep(0.4)
                        continue
                    metrics.inc("upstream_errors")
                    safe_put(("error", HTTPException(status_code=502, detail=f"Upstream stream error on {chosen_url}: {stream_err}")))
                    return

                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as conn_err:
                    if cancel_event.is_set():
                        return
                    if received_lines > 0 and isinstance(conn_err, httpx.ReadTimeout):
                        proxy_log(
                            f"[HTTPClient ReadTimeout After Data] Timeout after {received_lines} lines ({conn_err}); flushing received content."
                        )
                        return
                    proxy_log(
                        f"[HTTPClient Connect/Timeout] (attempt {attempt+1}/{max_attempts}) URL: {chosen_url}: {conn_err}"
                    )
                    if fallback_url and chosen_url != fallback_url and isinstance(conn_err, httpx.ConnectError):
                        chosen_url = fallback_url
                    if net_retries < 3 and attempt < max_attempts - 1:
                        net_retries += 1
                        time.sleep(0.4)
                        continue
                    metrics.inc("upstream_errors")
                    safe_put(("error", HTTPException(status_code=502, detail=f"Cannot connect to upstream URL {chosen_url}: {conn_err}")))
                    return

        except Exception as e:
            if not cancel_event.is_set():
                if received_lines > 0:
                    proxy_log(f"[HTTPClient Warning After Data] {e}; flushing received content.")
                    return
                import traceback
                metrics.inc("upstream_errors")
                proxy_log(f"[HTTPClient Fatal Exception] URL: {chosen_url}, Error: {e}\n{traceback.format_exc()}")
                safe_put(("error", HTTPException(status_code=502, detail=f"Failed to communicate with upstream API: {e}")))
        finally:
            try:
                q.put((stop_sentinel, None), timeout=0.5)
            except Exception:
                pass

    t = threading.Thread(target=worker, daemon=True)
    t.start()

    try:
        while True:
            item = await asyncio.to_thread(q.get)
            kind, val = item
            if kind is stop_sentinel:
                break
            elif kind == "error":
                raise val
            elif kind == "status":
                pass
            elif kind == "line":
                yield val
    finally:
        cancel_event.set()
