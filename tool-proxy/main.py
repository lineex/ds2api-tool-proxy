import sys
import time
import httpx
import uvicorn
from pathlib import Path
from fastapi import FastAPI, Request, Header, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, Dict, Any

from config import config, save_config
from models import ChatCompletionRequest, ChatMessage, Tool, ToolFunction
from proxy import handle_chat_completion
from anthropic_handler import handle_anthropic_messages, handle_anthropic_count_tokens
from responses_handler import (
    handle_responses_create,
    handle_responses_input_tokens,
    get_stored_response,
    get_stored_input_items,
    RESPONSE_STORE,
    RESPONSE_HISTORY,
    RESPONSE_INPUT_ITEMS,
)
from autostart import is_auto_start_enabled, set_auto_start
from metrics import metrics, log_buffer, proxy_log

if getattr(sys, 'frozen', False):
    BASE_DIR = Path(sys.executable).parent
    MEIPASS = Path(getattr(sys, '_MEIPASS', BASE_DIR))
    STATIC_DIR = MEIPASS / "static"
    if not STATIC_DIR.exists():
        STATIC_DIR = BASE_DIR / "static"
else:
    STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="DeepSeek Tool Calling & Multi-Protocol Proxy", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    proxy_log(f"[Global Error] {request.method} {request.url.path}: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": {"message": str(exc), "type": "internal_error", "code": 500}},
    )


def verify_api_key(
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    if not config.proxy_api_keys:
        return
    token = None
    if authorization:
        token = authorization.replace("Bearer ", "").strip()
    elif x_api_key:
        token = x_api_key.strip()
    elif api_key:
        token = api_key.strip()

    if not token or token not in config.proxy_api_keys:
        raise HTTPException(status_code=401, detail="Invalid or Missing API Key")


# ==================== Web Admin, Config, Observability & Diagnostics ====================

@app.get("/admin", response_class=HTMLResponse)
@app.get("/settings", response_class=HTMLResponse)
def get_admin_page():
    admin_html = STATIC_DIR / "admin.html"
    if admin_html.exists():
        return FileResponse(admin_html)
    return HTMLResponse("<h2>Admin panel static file not found</h2>", status_code=440)


@app.get("/api/config")
def get_config():
    data = config.model_dump()
    data["auto_start"] = is_auto_start_enabled()
    return data


@app.post("/api/config")
async def update_config(req: Request):
    data = await req.json()
    if "auto_start" in data:
        set_auto_start(bool(data["auto_start"]))
    updated = save_config(data)
    from http_client import refresh_sync_client
    refresh_sync_client()
    proxy_log(
        f"[Config] 热更新配置生效 (Model={updated.default_model}, Thinking={updated.thinking_mode}/{updated.default_reasoning_effort}, "
        f"AutoRepair={updated.enable_auto_repair}, AutoContinue={updated.enable_auto_continue}, "
        f"ContextCompress={updated.enable_context_compression}, BuiltinSearch={updated.enable_builtin_websearch})"
    )
    res_data = updated.model_dump()
    res_data["auto_start"] = is_auto_start_enabled()
    return {"status": "ok", "config": res_data}


@app.get("/api/stats")
def get_stats():
    snap = metrics.snapshot()
    snap["version"] = "2.0.0"
    snap["upstream_base_url"] = config.upstream_base_url
    snap["default_model"] = config.default_model
    snap["context_length"] = config.context_length
    snap["max_output_tokens"] = config.max_output_tokens
    return snap


@app.get("/api/logs")
def get_logs(limit: int = 150):
    return {"logs": log_buffer.get_recent(limit=limit)}


@app.post("/api/logs/clear")
def clear_logs():
    log_buffer.clear()
    return {"status": "ok"}


@app.get("/api/autostart")
def get_autostart():
    return {"enabled": is_auto_start_enabled()}


@app.post("/api/autostart")
async def update_autostart(req: Request):
    data = await req.json()
    enable = data.get("enabled", False)
    ok = set_auto_start(enable)
    return {"status": "ok" if ok else "error", "enabled": is_auto_start_enabled()}


@app.post("/api/test-upstream")
async def test_upstream(req: Request):
    data = await req.json()
    url = data.get("upstream_base_url", config.upstream_base_url).rstrip("/")
    api_key = data.get("upstream_api_key", config.upstream_api_key)
    proxy_url = data.get("upstream_proxy", config.upstream_proxy)

    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    test_target = f"{url}/v1/models" if not url.endswith("/v1") else f"{url}/models"
    start_time = time.time()
    try:
        client_kwargs = {"timeout": 10.0, "trust_env": False}
        if proxy_url and proxy_url.strip():
            client_kwargs["proxy"] = proxy_url.strip()
        async with httpx.AsyncClient(**client_kwargs) as client:
            resp = await client.get(test_target, headers=headers)
            latency = int((time.time() - start_time) * 1000)
            return {
                "ok": resp.is_success,
                "status_code": resp.status_code,
                "latency_ms": latency,
                "message": f"HTTP Status {resp.status_code}",
            }
    except Exception as e:
        latency = int((time.time() - start_time) * 1000)
        return {
            "ok": False,
            "status_code": 0,
            "latency_ms": latency,
            "message": str(e),
        }


@app.post("/api/test-tool-call")
async def test_tool_call():
    """Runs an end-to-end Tool Calling + Thinking diagnostic probe against current upstream."""
    start_time = time.time()
    try:
        probe_req = ChatCompletionRequest(
            model=config.default_model,
            stream=False,
            reasoning_effort="low",
            messages=[
                ChatMessage(role="user", content="Please call get_weather for Beijing in celsius."),
            ],
            tools=[
                Tool(
                    type="function",
                    function=ToolFunction(
                        name="get_weather",
                        description="Get current weather for a city",
                        parameters={
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city"],
                        },
                    ),
                )
            ],
            tool_choice="required",
        )
        res = await handle_chat_completion(probe_req)
        latency = int((time.time() - start_time) * 1000)
        msg = res.get("choices", [{}])[0].get("message", {})
        tcs = msg.get("tool_calls") or []
        return {
            "ok": bool(tcs),
            "latency_ms": latency,
            "has_reasoning": bool(msg.get("reasoning_content")),
            "tool_calls": tcs,
            "content": msg.get("content"),
        }
    except Exception as e:
        latency = int((time.time() - start_time) * 1000)
        return {"ok": False, "latency_ms": latency, "error": str(e)}


@app.get("/")
@app.get("/v1")
@app.get("/v1/")
@app.get("/healthz")
@app.get("/readyz")
def healthz(req: Request):
    accept_header = req.headers.get("accept", "")
    if "text/html" in accept_header and req.url.path == "/":
        admin_html = STATIC_DIR / "admin.html"
        if admin_html.exists():
            return FileResponse(admin_html)
    return {
        "status": "ok",
        "version": "2.0.0",
        "service": "DeepSeek Tool Calling Proxy",
        "upstream": config.upstream_base_url,
    }


# ==================== OpenAI Chat Completions Protocol ====================

def _build_openai_model_entry(mid: str) -> Dict[str, Any]:
    ctx_len = int(getattr(config, "context_length", 1048576) or 1048576)
    max_out = int(getattr(config, "max_output_tokens", 393216) or 393216)
    return {
        "id": mid,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "local-deepseek",
        "context_length": ctx_len,
        "context_window": ctx_len,
        "max_model_len": ctx_len,
        "max_context_length": ctx_len,
        "max_input_tokens": ctx_len,
        "max_tokens": max_out,
        "max_output_tokens": max_out,
        "max_completion_tokens": max_out,
        "limits": {
            "context": ctx_len,
            "output": max_out,
        },
        "capabilities": {
            "tool_calling": True,
            "function_calling": True,
            "reasoning": True,
            "extended_thinking": True,
            "long_context": True,
            "context_compression": bool(getattr(config, "enable_context_compression", True)),
            "auto_continue": bool(getattr(config, "enable_auto_continue", True)),
            "auto_repair": bool(getattr(config, "enable_auto_repair", True)),
            "streaming": True,
            "vision": True,
        },
        "supported_parameters": [
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "max_tokens",
            "max_completion_tokens",
            "reasoning_effort",
            "reasoning",
            "enable_thinking",
            "thinking",
            "verbosity",
            "temperature",
            "top_p",
            "stop",
            "stream",
            "stream_options",
            "response_format",
            "seed",
        ],
    }


@app.get("/v1/models")
@app.get("/models")
def list_models():
    model_ids = list(dict.fromkeys([
        config.default_model,
        "deepseek-v4-flash",
        "deepseek-flash",
        "dsv4",
        "deepseek-chat",
        "deepseek-reasoner",
        "deepseek-ai/DeepSeek-V3",
        "deepseek-ai/DeepSeek-R1",
    ]))
    return {
        "object": "list",
        "data": [_build_openai_model_entry(mid) for mid in model_ids],
    }


@app.get("/v1/models/{model_id:path}")
@app.get("/models/{model_id:path}")
def retrieve_model(model_id: str):
    return _build_openai_model_entry(model_id)


@app.post("/v1/chat/completions")
@app.post("/chat/completions")
async def chat_completions(
    request_data: ChatCompletionRequest,
    req: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key, api_key=api_key)
    auth_hdr = authorization or (f"Bearer {x_api_key or api_key}" if (x_api_key or api_key) else None)
    result = await handle_chat_completion(request_data, auth_header=auth_hdr)

    if request_data.stream:
        return StreamingResponse(
            result,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        return JSONResponse(content=result)


# ==================== OpenAI Responses API Protocol ====================

@app.post("/v1/responses/input_tokens")
@app.post("/responses/input_tokens")
async def responses_input_tokens(
    req: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key, api_key=api_key)
    body = await req.json()
    return JSONResponse(content=handle_responses_input_tokens(body))


@app.post("/v1/responses")
@app.post("/responses")
async def create_response(
    req: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key, api_key=api_key)
    body = await req.json()
    auth_hdr = authorization or (f"Bearer {x_api_key or api_key}" if (x_api_key or api_key) else None)
    result = await handle_responses_create(body, auth_header=auth_hdr)

    if body.get("stream", False):
        return StreamingResponse(
            result,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        return JSONResponse(content=result)


@app.get("/v1/responses/{response_id}/input_items")
@app.get("/responses/{response_id}/input_items")
def read_response_input_items(
    response_id: str,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key, api_key=api_key)
    return get_stored_input_items(response_id)


@app.get("/v1/responses/{response_id}")
@app.get("/responses/{response_id}")
def read_response(
    response_id: str,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key, api_key=api_key)
    return get_stored_response(response_id)


@app.delete("/v1/responses/{response_id}")
@app.delete("/responses/{response_id}")
def delete_response(
    response_id: str,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
    api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key, api_key=api_key)
    existed = response_id in RESPONSE_STORE
    RESPONSE_STORE.pop(response_id, None)
    RESPONSE_HISTORY.pop(response_id, None)
    RESPONSE_INPUT_ITEMS.pop(response_id, None)
    return {"id": response_id, "object": "response", "deleted": existed}


# ==================== Anthropic Protocol ====================

def _build_anthropic_model_entry(mid: str, display_name: Optional[str] = None, created_at: str = "2026-01-01T00:00:00Z") -> Dict[str, Any]:
    ctx_len = int(getattr(config, "context_length", 1048576) or 1048576)
    max_out = int(getattr(config, "max_output_tokens", 393216) or 393216)
    return {
        "id": mid,
        "type": "model",
        "created_at": created_at,
        "display_name": display_name or mid,
        "max_input_tokens": ctx_len,
        "context_length": ctx_len,
        "context_window": ctx_len,
        "max_tokens": max_out,
        "max_output_tokens": max_out,
    }


@app.get("/anthropic/v1/models")
def list_anthropic_models():
    return {
        "data": [
            _build_anthropic_model_entry("claude-sonnet-4-6", "Claude Sonnet 4.6 (DeepSeek V4 Flash)"),
            _build_anthropic_model_entry("claude-sonnet-4-5", "Claude Sonnet 4.5 (DeepSeek V4 Flash)"),
            _build_anthropic_model_entry("claude-haiku-4-5", "Claude Haiku 4.5 (DeepSeek V4 Flash)"),
            _build_anthropic_model_entry("claude-3-5-sonnet-latest", "Claude 3.5 Sonnet", "2024-10-22T00:00:00Z"),
            _build_anthropic_model_entry("claude-opus-4-6", "Claude Opus 4.6"),
        ]
    }


@app.get("/anthropic/v1/models/{model_id:path}")
def retrieve_anthropic_model(model_id: str):
    return _build_anthropic_model_entry(model_id)


@app.post("/anthropic/v1/messages/count_tokens")
@app.post("/v1/messages/count_tokens")
async def anthropic_count_tokens(
    req: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key)
    body = await req.json()
    return JSONResponse(content=handle_anthropic_count_tokens(body))


@app.post("/anthropic/v1/messages")
@app.post("/v1/messages")
@app.post("/messages")
async def anthropic_messages(
    req: Request,
    authorization: Optional[str] = Header(None),
    x_api_key: Optional[str] = Header(None),
):
    verify_api_key(authorization=authorization, x_api_key=x_api_key)
    body = await req.json()
    auth_header = authorization or (f"Bearer {x_api_key}" if x_api_key else None)
    result = await handle_anthropic_messages(body, auth_header=auth_header)

    if body.get("stream", False):
        return StreamingResponse(
            result,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )
    else:
        return JSONResponse(content=result)


if __name__ == "__main__":
    proxy_log(f"Starting Tool Calling Proxy v2.0 on {config.proxy_host}:{config.proxy_port}")
    proxy_log(f"Upstream Base URL: {config.upstream_base_url}")
    proxy_log("Protocols: OpenAI /v1/chat/completions, OpenAI /v1/responses, Anthropic /anthropic/v1/messages")
    uvicorn.run(app, host=config.proxy_host, port=config.proxy_port)
