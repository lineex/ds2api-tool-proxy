import threading
import time
from collections import deque
from typing import Dict, Any, List, Optional


class LogBuffer:
    """Thread-safe in-memory ring buffer for live proxy logs."""

    def __init__(self, max_entries: int = 300):
        self._lock = threading.Lock()
        self._entries: deque = deque(maxlen=max_entries)

    def append(self, message: str):
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        with self._lock:
            self._entries.append(line)

    def get_recent(self, limit: int = 150) -> List[str]:
        with self._lock:
            items = list(self._entries)
        return items[-max(1, limit):]

    def clear(self):
        with self._lock:
            self._entries.clear()


class MetricsCollector:
    """Thread-safe live runtime metrics for Web Admin / health monitoring."""

    def __init__(self, max_recent_requests: int = 50):
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._counters: Dict[str, int] = {
            "total_requests": 0,
            "active_streams": 0,
            "openai_chat_requests": 0,
            "anthropic_requests": 0,
            "responses_requests": 0,
            "tool_calls_parsed": 0,
            "auto_repair_triggered": 0,
            "auto_repair_succeeded": 0,
            "auto_continue_triggered": 0,
            "context_compressions": 0,
            "builtin_websearch_runs": 0,
            "upstream_errors": 0,
            "prompt_tokens_total": 0,
            "completion_tokens_total": 0,
        }
        self._recent: deque = deque(maxlen=max_recent_requests)

    def inc(self, key: str, delta: int = 1):
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + delta

    def dec(self, key: str, delta: int = 1):
        with self._lock:
            self._counters[key] = max(0, self._counters.get(key, 0) - delta)

    def record_request(
        self,
        protocol: str,
        model: str,
        stream: bool,
        tools_count: int = 0,
        thinking_effort: Optional[str] = None,
    ):
        with self._lock:
            self._counters["total_requests"] += 1
            if protocol == "openai":
                self._counters["openai_chat_requests"] += 1
            elif protocol == "anthropic":
                self._counters["anthropic_requests"] += 1
            elif protocol == "responses":
                self._counters["responses_requests"] += 1
            self._recent.append({
                "ts": time.strftime("%H:%M:%S"),
                "protocol": protocol,
                "model": model,
                "stream": stream,
                "tools": tools_count,
                "effort": thinking_effort or "auto",
            })

    def record_usage(self, prompt_tokens: int = 0, completion_tokens: int = 0):
        with self._lock:
            if prompt_tokens > 0:
                self._counters["prompt_tokens_total"] += int(prompt_tokens)
            if completion_tokens > 0:
                self._counters["completion_tokens_total"] += int(completion_tokens)

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "uptime_seconds": int(time.time() - self._started_at),
                "counters": dict(self._counters),
                "recent_requests": list(self._recent)[-15:],
            }


log_buffer = LogBuffer(max_entries=400)
metrics = MetricsCollector(max_recent_requests=50)


def proxy_log(msg: str):
    log_buffer.append(msg)
    print(msg, flush=True)
