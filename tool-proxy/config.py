import os
import sys
import json
from pathlib import Path
from pydantic import BaseModel
from typing import List, Optional

if getattr(sys, 'frozen', False):
    BASE_DIR = Path(sys.executable).parent
else:
    BASE_DIR = Path(__file__).parent

CONFIG_FILE = BASE_DIR / "config.json"

# DeepSeek-V4-Flash default specifications (1M context window, 384K max output)
DEEPSEEK_V4_FLASH_CONTEXT_LENGTH = 1048576
DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS = 393216


class ProxyConfig(BaseModel):
    upstream_base_url: str = "http://127.0.0.1:8000"
    upstream_api_key: str = ""
    upstream_proxy: Optional[str] = None
    proxy_port: int = 5002
    proxy_host: str = "0.0.0.0"
    proxy_api_keys: List[str] = ["sk-tool-proxy-secret"]
    default_model: str = "deepseek-chat"
    force_default_model: bool = False
    enable_auto_repair: bool = True
    max_repair_attempts: int = 2
    enable_builtin_websearch: bool = False
    thinking_mode: str = "auto"  # "auto" | "always" | "off"
    default_reasoning_effort: str = "high"  # "low" | "medium" | "high" | "max"
    enable_context_compression: bool = True
    enable_auto_continue: bool = True
    max_continue_rounds: int = 3
    enable_sse_keepalive: bool = True
    context_length: int = DEEPSEEK_V4_FLASH_CONTEXT_LENGTH
    max_output_tokens: int = DEEPSEEK_V4_FLASH_MAX_OUTPUT_TOKENS
    timeout_seconds: int = 600


def _parse_bool_env(val: str) -> bool:
    return val.strip().lower() in ("1", "true", "yes", "on")


def load_config() -> ProxyConfig:
    data = {}
    if CONFIG_FILE.exists():
        try:
            with open(CONFIG_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as e:
            print(f"[Warning] Failed to load config.json: {e}")

    # Environment variable overrides
    if os.environ.get("UPSTREAM_BASE_URL"):
        data["upstream_base_url"] = os.environ["UPSTREAM_BASE_URL"]
    if os.environ.get("UPSTREAM_API_KEY"):
        data["upstream_api_key"] = os.environ["UPSTREAM_API_KEY"]
    if os.environ.get("UPSTREAM_PROXY"):
        data["upstream_proxy"] = os.environ["UPSTREAM_PROXY"].strip() or None
    if os.environ.get("PROXY_PORT"):
        data["proxy_port"] = int(os.environ["PROXY_PORT"])
    if os.environ.get("PROXY_HOST"):
        data["proxy_host"] = os.environ["PROXY_HOST"]
    if os.environ.get("PROXY_API_KEYS"):
        data["proxy_api_keys"] = [k.strip() for k in os.environ["PROXY_API_KEYS"].split(",") if k.strip()]
    if os.environ.get("FORCE_DEFAULT_MODEL"):
        data["force_default_model"] = _parse_bool_env(os.environ["FORCE_DEFAULT_MODEL"])
    if os.environ.get("ENABLE_AUTO_REPAIR"):
        data["enable_auto_repair"] = _parse_bool_env(os.environ["ENABLE_AUTO_REPAIR"])
    if os.environ.get("MAX_REPAIR_ATTEMPTS"):
        data["max_repair_attempts"] = max(0, min(5, int(os.environ["MAX_REPAIR_ATTEMPTS"])))
    if os.environ.get("ENABLE_BUILTIN_WEBSEARCH"):
        data["enable_builtin_websearch"] = _parse_bool_env(os.environ["ENABLE_BUILTIN_WEBSEARCH"])
    if os.environ.get("THINKING_MODE"):
        tm = os.environ["THINKING_MODE"].strip().lower()
        if tm in ("auto", "always", "off"):
            data["thinking_mode"] = tm
    if os.environ.get("DEFAULT_REASONING_EFFORT"):
        eff = os.environ["DEFAULT_REASONING_EFFORT"].strip().lower()
        if eff in ("low", "medium", "high", "max"):
            data["default_reasoning_effort"] = eff
    if os.environ.get("ENABLE_CONTEXT_COMPRESSION"):
        data["enable_context_compression"] = _parse_bool_env(os.environ["ENABLE_CONTEXT_COMPRESSION"])
    if os.environ.get("ENABLE_AUTO_CONTINUE"):
        data["enable_auto_continue"] = _parse_bool_env(os.environ["ENABLE_AUTO_CONTINUE"])
    if os.environ.get("MAX_CONTINUE_ROUNDS"):
        data["max_continue_rounds"] = max(0, min(10, int(os.environ["MAX_CONTINUE_ROUNDS"])))
    if os.environ.get("ENABLE_SSE_KEEPALIVE"):
        data["enable_sse_keepalive"] = _parse_bool_env(os.environ["ENABLE_SSE_KEEPALIVE"])
    if os.environ.get("CONTEXT_LENGTH"):
        data["context_length"] = int(os.environ["CONTEXT_LENGTH"])
    if os.environ.get("MAX_OUTPUT_TOKENS"):
        data["max_output_tokens"] = int(os.environ["MAX_OUTPUT_TOKENS"])

    # Guard against accidentally tiny context sizes (< 8K)
    if data.get("context_length") is not None and int(data["context_length"]) < 8192:
        data["context_length"] = DEEPSEEK_V4_FLASH_CONTEXT_LENGTH

    if data.get("thinking_mode") not in (None, "auto", "always", "off"):
        data["thinking_mode"] = "auto"
    if data.get("default_reasoning_effort") not in (None, "low", "medium", "high", "max"):
        data["default_reasoning_effort"] = "high"

    return ProxyConfig(**data)


def save_config(new_data: dict) -> ProxyConfig:
    global config
    current_dict = config.model_dump()
    current_dict.update(new_data)
    if current_dict.get("thinking_mode") not in ("auto", "always", "off"):
        current_dict["thinking_mode"] = "auto"
    if current_dict.get("default_reasoning_effort") not in ("low", "medium", "high", "max"):
        current_dict["default_reasoning_effort"] = "high"
    current_dict["max_repair_attempts"] = max(0, min(5, int(current_dict.get("max_repair_attempts", 2))))
    current_dict["max_continue_rounds"] = max(0, min(10, int(current_dict.get("max_continue_rounds", 3))))

    validated = ProxyConfig(**current_dict)

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(validated.model_dump(), f, indent=2, ensure_ascii=False)

    # Update global in-memory object
    for k, v in validated.model_dump().items():
        setattr(config, k, v)

    return config


config = load_config()
