import asyncio
import queue
import re
import threading
import time
import httpx
from typing import AsyncGenerator, Dict, Any, Optional
from fastapi import HTTPException
from config import config
from context_manager import compact_messages_for_context, estimate_messages_tokens
from metrics import metrics, proxy_log


def adjust_payload_for_token_limit_error(req_payload: Dict[str, Any], err_body: str) -> bool:
    """
    Self-healing HTTP 400 payload adapter:
    1. Strips unsupported optional/reasoning parameters (reasoning_effort, enable_thinking, thinking,
       chat_template_kwargs, seed, response_format, penalties, stop) if upstream rejects them.
    2. Adjusts max_tokens when exceeding upstream max_model_len or output token cap.
    3. Reactively compacts oversized conversation messages when prompt tokens themselves exceed
       upstream's real context length (zero-crash long-context resilience).
    """
    if not err_body:
        return False

    low = err_body.lower()

    # 1. Strip unsupported optional / reasoning parameters if upstream rejects them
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
    stripped_any = False
    has_reject_hint = any(
        hint in low
        for hint in ("unsupported", "not permitted", "unexpected", "unknown", "invalid", "extra", "unrecognized")
    )
    if has_reject_hint:
        for opt_param in opt_params:
            if opt_param in req_payload and opt_param in low:
                req_payload.pop(opt_param, None)
                stripped_any = True
        if stripped_any:
            return True

    # 2. Token limit / context length / prompt-too-long adjustment
    context_hints = (
        "max_tokens",
        "max_completion_tokens",
        "context length",
        "max_model_len",
        "completion tokens",
        "context_length_exceeded",
        "prompt is too long",
        "too many tokens",
        "input tokens",
    )
    if not any(k in low for k in context_hints):
        return False

    # Pattern 1: vLLM / OpenAI: "maximum context length is 131072 tokens... (784 in the messages, ..."
    m_ctx = re.search(r"maximum context length is (\d+) tokens[\s\S]*?(\d+)\s+in the messages", low)
    if m_ctx:
        max_len = int(m_ctx.group(1))
        msg_toks = int(m_ctx.group(2))
        # Case A: Prompt itself exceeds or nearly fills upstream max_len -> compact messages reactively!
        if msg_toks >= max_len - 1024 and isinstance(req_payload.get("messages"), list):
            reserve_out = min(8192, max(1024, max_len // 5))
            target_in = max(1024, max_len - reserve_out - 256)
            compacted, was_compacted = compact_messages_for_context(req_payload["messages"], max_input_tokens=target_in)
            if was_compacted:
                req_payload["messages"] = compacted
                metrics.inc("context_compressions")
                new_in = estimate_messages_tokens(compacted)
                req_payload["max_tokens"] = max(512, min(int(req_payload.get("max_tokens") or reserve_out), max_len - new_in - 256))
                return True
        # Case B: Prompt fits, only max_tokens was too large
        curr_max = req_payload.get("max_tokens")
        safe_max = max(512, max_len - msg_toks - 256)
        if isinstance(curr_max, int) and safe_max < curr_max:
            req_payload["max_tokens"] = safe_max
            return True

    # Pattern 2: Generic prompt-too-long / context_length_exceeded -> shrink messages by 35%
    if any(k in low for k in ("context_length_exceeded", "prompt is too long", "too many tokens", "input tokens")) and isinstance(req_payload.get("messages"), list):
        curr_est = estimate_messages_tokens(req_payload["messages"])
        if curr_est > 2048:
            target_in = max(1024, int(curr_est * 0.65))
            compacted, was_compacted = compact_messages_for_context(req_payload["messages"], max_input_tokens=target_in)
            if was_compacted:
                req_payload["messages"] = compacted
                metrics.inc("context_compressions")
                if isinstance(req_payload.get("max_tokens"), int) and req_payload["max_tokens"] > 16384:
                    req_payload["max_tokens"] = 16384
                return True

    if "max_tokens" not in req_payload:
        return False

    curr_max = req_payload.get("max_tokens")
    if not isinstance(curr_max, int):
        req_payload.pop("max_tokens", None)
        return True

    # Pattern 3: "at most 65536 completion tokens" / "must be <= 32768"
    m_cap = re.search(r"(?:at most|must be\s*(?:<=|less than or equal to)|maximum(?:\s+value)?(?:\s+is)?)\s*(\d+)", low)
    if m_cap:
        cap_val = int(m_cap.group(1))
        safe_max = max(512, cap_val - 64)
        if safe_max < curr_max:
            req_payload["max_tokens"] = safe_max
            return True

    # Fallback step-down or remove
    if curr_max > 65536:
        req_payload["max_tokens"] = 65536
        return True
    elif curr_max > 16384:
        req_payload["max_tokens"] = 16384
        return True
    else:
        req_payload.pop("max_tokens", None)
        return True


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
    Supports fallback_url, clean early cancellation via cancel_event, HTTP 400 parameter/token/context
    auto-adjustment, and graceful recovery on mid-stream TCP EOF once data has arrived.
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
        max_attempts = 5
        req_headers = dict(headers)
        req_payload = dict(payload)
        received_lines = 0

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
                            if resp.status_code == 400 and attempt < max_attempts - 1 and adjust_payload_for_token_limit_error(req_payload, err_body):
                                proxy_log(
                                    f"[HTTPClient Auto-Adjust] Adjusted payload -> max_tokens={req_payload.get('max_tokens')}, msgs={len(req_payload.get('messages', []))} and retrying..."
                                )
                                continue
                            if resp.status_code in (404, 502) and fallback_url and chosen_url != fallback_url:
                                chosen_url = fallback_url
                                time.sleep(0.2)
                                continue
                            if resp.status_code in (502, 503, 504) and attempt < max_attempts - 1:
                                time.sleep(0.5)
                                continue
                            metrics.inc("upstream_errors")
                            safe_put(("error", HTTPException(status_code=resp.status_code, detail=err_body or f"Upstream error HTTP {resp.status_code}")))
                            return

                        for line in resp.iter_lines():
                            if cancel_event.is_set():
                                return
                            received_lines += 1
                            if not safe_put(("line", line)):
                                return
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
                    if attempt < max_attempts - 1:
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
                    if attempt < max_attempts - 1:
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
