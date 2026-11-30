import html
import json
import re
from typing import List, Dict, Any, Optional
import httpx
from config import config
from models import Tool, ToolFunction, ToolCall

BUILTIN_WEBSEARCH_TOOLS: List[Tool] = [
    Tool(
        type="function",
        function=ToolFunction(
            name="websearch",
            description=(
                "Search the internet for real-time news, facts, documentation, prices, or current events. "
                "Use this whenever up-to-date information or verification is needed."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Concise search query keywords"},
                    "max_results": {"type": "integer", "description": "Maximum number of results to return (default 6)"},
                },
                "required": ["query"],
            },
        ),
    ),
    Tool(
        type="function",
        function=ToolFunction(
            name="webfetch",
            description="Fetch and extract readable plain text from a specific HTTP/HTTPS webpage URL.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Target webpage URL starting with http:// or https://"},
                },
                "required": ["url"],
            },
        ),
    ),
]

BUILTIN_TOOL_NAMES = {"websearch", "webfetch"}

_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
}


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<(script|style|noscript|svg)[^>]*>[\s\S]*?</\1>", " ", raw, flags=re.IGNORECASE)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = html.unescape(txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _parse_ddg_lite(html_body: str, max_results: int) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    links = list(re.finditer(r'<a[^>]+class=["\'][^"\']*result-link[^"\']*["\'][^>]+href=["\']([^"\']+)["\'][^>]*>([\s\S]*?)</a>', html_body, flags=re.IGNORECASE))
    snippets = list(re.finditer(r'<td[^>]+class=["\'][^"\']*result-snippet[^"\']*["\'][^>]*>([\s\S]*?)</td>', html_body, flags=re.IGNORECASE))
    for i, lm in enumerate(links[:max_results]):
        url = html.unescape(lm.group(1)).strip()
        title = _strip_html(lm.group(2))
        snippet = _strip_html(snippets[i].group(1)) if i < len(snippets) else ""
        if url and title:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


def _parse_ddg_html(html_body: str, max_results: int) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    blocks = re.split(r'<div[^>]+class=["\'][^"\']*result__body[^"\']*["\']', html_body, flags=re.IGNORECASE)
    for b in blocks[1:]:
        lm = re.search(r'<a[^>]+class=["\'][^"\']*result__a[^"\']*["\'][^>]+href=["\']([^"\']+)["\'][^>]*>([\s\S]*?)</a>', b, flags=re.IGNORECASE)
        if not lm:
            continue
        url = html.unescape(lm.group(1)).strip()
        title = _strip_html(lm.group(2))
        sm = re.search(r'class=["\'][^"\']*result__snippet[^"\']*["\'][^>]*>([\s\S]*?)</(?:a|div|span)>', b, flags=re.IGNORECASE)
        snippet = _strip_html(sm.group(1)) if sm else ""
        if url and title:
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _parse_bing_html(html_body: str, max_results: int) -> List[Dict[str, str]]:
    results: List[Dict[str, str]] = []
    for bm in re.finditer(r'<li[^>]+class=["\'][^"\']*b_algo[^"\']*["\'][^>]*>([\s\S]*?)</li>', html_body, flags=re.IGNORECASE):
        block = bm.group(1)
        lm = re.search(r'<h2[^>]*>\s*<a[^>]+href=["\']([^"\']+)["\'][^>]*>([\s\S]*?)</a>', block, flags=re.IGNORECASE)
        if not lm:
            continue
        url = html.unescape(lm.group(1)).strip()
        title = _strip_html(lm.group(2))
        sm = re.search(r'<div[^>]+class=["\'][^"\']*b_caption[^"\']*["\'][^>]*>([\s\S]*?)</div>', block, flags=re.IGNORECASE)
        snippet = _strip_html(sm.group(1)) if sm else ""
        if url and title and url.startswith("http"):
            results.append({"title": title, "url": url, "snippet": snippet})
        if len(results) >= max_results:
            break
    return results


def _get_search_client_kwargs() -> Dict[str, Any]:
    kwargs: Dict[str, Any] = {
        "timeout": httpx.Timeout(12.0, connect=6.0),
        "follow_redirects": True,
        "verify": False,
        "headers": _HEADERS,
    }
    if config.upstream_proxy and config.upstream_proxy.strip():
        kwargs["proxy"] = config.upstream_proxy.strip()
        kwargs["trust_env"] = False
    else:
        kwargs["trust_env"] = True
    return kwargs


async def execute_websearch(query: str, max_results: int = 6) -> str:
    q = (query or "").strip()
    if not q:
        return json.dumps({"error": "Empty search query"}, ensure_ascii=False)

    limit = max(1, min(int(max_results or 6), 10))
    kwargs = _get_search_client_kwargs()

    try:
        async with httpx.AsyncClient(**kwargs) as client:
            # Try Bing first (works reliably globally & in mainland CN), then DuckDuckGo Lite/HTML
            backends = [
                ("bing", "GET", "https://cn.bing.com/search", {"q": q, "count": str(limit)}, _parse_bing_html),
                ("ddg_lite", "POST", "https://lite.duckduckgo.com/lite/", {"q": q}, _parse_ddg_lite),
                ("ddg_html", "GET", "https://html.duckduckgo.com/html/", {"q": q}, _parse_ddg_html),
            ]
            for name, method, url, params_or_data, parser_fn in backends:
                try:
                    if method == "POST":
                        resp = await client.post(url, data=params_or_data)
                    else:
                        resp = await client.get(url, params=params_or_data)
                    if resp.status_code == 200 and resp.text:
                        parsed = parser_fn(resp.text, limit)
                        if parsed:
                            return json.dumps({"engine": name, "query": q, "results": parsed}, ensure_ascii=False)
                except Exception:
                    continue
    except Exception as e:
        return json.dumps({"query": q, "error": f"Search failed: {e}", "results": []}, ensure_ascii=False)

    return json.dumps({"query": q, "results": [], "note": "No search results parsed from upstream search engines."}, ensure_ascii=False)


async def execute_webfetch(url: str, max_chars: int = 10000) -> str:
    target = (url or "").strip()
    if not target.startswith(("http://", "https://")):
        return json.dumps({"error": "Invalid URL: must start with http:// or https://"}, ensure_ascii=False)

    kwargs = _get_search_client_kwargs()
    try:
        async with httpx.AsyncClient(**kwargs) as client:
            resp = await client.get(target)
            if not resp.is_success:
                return json.dumps({"url": target, "error": f"HTTP {resp.status_code}"}, ensure_ascii=False)
            text = _strip_html(resp.text)
            if len(text) > max_chars:
                text = text[:max_chars] + "\n...[truncated]"
            return json.dumps({"url": target, "content": text}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"url": target, "error": str(e)}, ensure_ascii=False)


async def execute_builtin_tool_call(tc: ToolCall) -> str:
    fn_name = tc.function.name
    try:
        args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else (tc.function.arguments or {})
    except Exception:
        args = {}
    if not isinstance(args, dict):
        args = {}

    if fn_name == "websearch":
        return await execute_websearch(str(args.get("query", "")), int(args.get("max_results") or 6))
    elif fn_name == "webfetch":
        return await execute_webfetch(str(args.get("url", "")))
    return json.dumps({"error": f"Unknown built-in tool: {fn_name}"}, ensure_ascii=False)
