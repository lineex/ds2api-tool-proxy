import ast
import difflib
import re
import json
import uuid
from typing import Tuple, List, Optional, Dict, Any
from models import Tool, ToolCall, FunctionCall


def generate_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:12]}"


def extract_reasoning_and_content(text: str) -> Tuple[Optional[str], str]:
    """
    Extracts reasoning/thinking blocks (<think>, <reasoning>, <thought>, <|thought|>).
    Returns (reasoning_content, remaining_text).
    """
    if not text:
        return None, ""

    reasoning_parts = []
    pattern = r"<(?:think|reasoning|thought|[|｜]thought[|｜])>([\s\S]*?)(?:</(?:think|reasoning|thought|[|｜]thought[|｜])>|$)"

    for match in re.finditer(pattern, text, flags=re.IGNORECASE):
        r_text = match.group(1).strip()
        if r_text:
            reasoning_parts.append(r_text)

    clean_text = re.sub(pattern, "", text, flags=re.IGNORECASE).strip()
    reasoning_content = "\n\n".join(reasoning_parts) if reasoning_parts else None
    return reasoning_content, clean_text


def sanitize_xml_entities(xml_str: str) -> str:
    """Replace unescaped & with &amp; if not already an entity."""
    return re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;|#\d+;|#x[0-9a-fA-F]+;)", "&amp;", xml_str)


def _escape_control_chars_in_json_strings(s: str) -> str:
    """Escapes raw newlines, tabs, and carriage returns inside JSON string literals."""
    out = []
    in_str = False
    escaped = False
    for ch in s:
        if escaped:
            out.append(ch)
            escaped = False
            continue
        if ch == "\\" and in_str:
            out.append(ch)
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            continue
        if in_str:
            if ch == "\n":
                out.append("\\n")
                continue
            elif ch == "\r":
                out.append("\\r")
                continue
            elif ch == "\t":
                out.append("\\t")
                continue
        out.append(ch)
    return "".join(out)


def _strip_trailing_commas_json(s: str) -> str:
    """Removes trailing commas before } or ] outside JSON string literals."""
    out = []
    in_str = False
    escaped = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if escaped:
            out.append(ch)
            escaped = False
            i += 1
            continue
        if ch == "\\" and in_str:
            out.append(ch)
            escaped = True
            i += 1
            continue
        if ch == '"':
            in_str = not in_str
            out.append(ch)
            i += 1
            continue
        if not in_str and ch == ",":
            j = i + 1
            while j < n and s[j] in " \t\r\n":
                j += 1
            if j < n and s[j] in ("}", "]"):
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _close_truncated_json(s: str) -> str:
    """Best-effort closure of truncated JSON object/array strings."""
    s = s.rstrip()
    if not s:
        return s

    stack = []
    in_str = False
    escaped = False
    for ch in s:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_str:
            escaped = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch in ("{", "["):
                stack.append("}" if ch == "{" else "]")
            elif ch in ("}", "]"):
                if stack and stack[-1] == ch:
                    stack.pop()

    repaired = s
    if escaped:
        repaired = repaired[:-1]
    if in_str:
        repaired += '"'

    # Remove dangling comma or colon at the end (outside strings)
    repaired = repaired.rstrip()
    if repaired.endswith(":"):
        repaired += " null"
    elif repaired.endswith(","):
        repaired = repaired[:-1]
    else:
        # Handle truncated key inside object like `{"a": 1, "b"` -> remove `,"b"`
        m = re.search(r'(?:,|\{)\s*"[^"]*"\s*$', repaired)
        if m and stack and stack[-1] == "}":
            prefix = m.group(0)
            if prefix.lstrip().startswith(","):
                repaired = repaired[: m.start()]
            else:
                repaired = repaired[: m.start() + 1]

    repaired = _strip_trailing_commas_json(repaired)
    while stack:
        repaired += stack.pop()
    return repaired


def repair_and_parse_json(raw_str: str, allow_incomplete: bool = True) -> Optional[Any]:
    """Tries strict JSON first, then repairs common LLM formatting quirks & truncation."""
    if not raw_str or not isinstance(raw_str, str):
        return None
    s = raw_str.strip()
    if not s:
        return None

    # Strip optional ```json ... ``` wrapper
    fence_m = re.match(r"^```(?:json)?\s*([\s\S]*?)(?:\s*```)?$", s, flags=re.IGNORECASE)
    if fence_m and s.startswith("```"):
        s = fence_m.group(1).strip()

    try:
        return json.loads(s)
    except Exception:
        pass

    # Repair raw control chars inside strings + trailing commas
    s_escaped = _strip_trailing_commas_json(_escape_control_chars_in_json_strings(s))
    try:
        return json.loads(s_escaped)
    except Exception:
        pass

    # Try Python literal dict/list (single quotes, True/False/None)
    if s.startswith(("{", "[")):
        try:
            lit = ast.literal_eval(s)
            if isinstance(lit, (dict, list)):
                return lit
        except Exception:
            pass

    if allow_incomplete and s.startswith(("{", "[")):
        closed = _close_truncated_json(s_escaped)
        try:
            return json.loads(closed)
        except Exception:
            pass

    return None


def parse_parameter_value(raw_val: str) -> Any:
    """Parse XML parameter string into appropriate Python type (schema-agnostic fallback)."""
    val = raw_val.strip()
    if not val:
        return ""

    if val.lower() == "true":
        return True
    if val.lower() == "false":
        return False
    if val.lower() in ("null", "none"):
        return None

    # Try JSON decode for numbers, objects, arrays, quoted strings
    if val[0] in ('"', '{', '[', '-', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'):
        try:
            return json.loads(val)
        except Exception:
            if val[0] in ('{', '['):
                repaired = repair_and_parse_json(val, allow_incomplete=False)
                if repaired is not None:
                    return repaired

    return raw_val


def _find_json_objects(text: str, allow_incomplete: bool = False) -> List[Any]:
    """
    Find top-level JSON objects or arrays inside text using JSONDecoder,
    with truncated/repaired JSON fallback at EOF if nothing matched cleanly.
    """
    results = []
    decoder = json.JSONDecoder()
    idx = 0
    length = len(text)

    while idx < length:
        next_obj = text.find("{", idx)
        next_arr = text.find("[", idx)
        starts = [p for p in (next_obj, next_arr) if p != -1]
        if not starts:
            break

        pos = min(starts)
        try:
            obj, end = decoder.raw_decode(text[pos:])
            results.append(obj)
            idx = pos + end
        except json.JSONDecodeError:
            idx = pos + 1

    if not results and allow_incomplete:
        next_obj = text.find("{")
        next_arr = text.find("[")
        starts = [p for p in (next_obj, next_arr) if p != -1]
        if starts:
            pos = min(starts)
            repaired = repair_and_parse_json(text[pos:], allow_incomplete=True)
            if repaired is not None:
                results.append(repaired)

    return results


# ==================== Normalization & Tag Stripping ====================

def _normalize_tool_tags(text: str) -> str:
    """Normalizes DSML, Anthropic legacy, and variant tags into canonical <tool_calls>/<invoke>/<parameter>."""
    n = text
    # DSML with half-width | or full-width ｜, function_calls or tool_calls
    n = re.sub(r"<[|｜]DSML[|｜](?:function_calls?|tool_calls?)>", "<tool_calls>", n, flags=re.IGNORECASE)
    n = re.sub(r"</[|｜]DSML[|｜](?:function_calls?|tool_calls?)>", "</tool_calls>", n, flags=re.IGNORECASE)
    n = re.sub(r"<[|｜]DSML[|｜]invoke", "<invoke", n, flags=re.IGNORECASE)
    n = re.sub(r"</[|｜]DSML[|｜]invoke>", "</invoke>", n, flags=re.IGNORECASE)
    n = re.sub(r"<[|｜]DSML[|｜](?:parameter|param|arg)", "<parameter", n, flags=re.IGNORECASE)
    n = re.sub(r"</[|｜]DSML[|｜](?:parameter|param|arg)>", "</parameter>", n, flags=re.IGNORECASE)

    # Anthropic legacy / antml / minimax prefixes
    n = re.sub(r"<(?:antml:)?function_calls?>", "<tool_calls>", n, flags=re.IGNORECASE)
    n = re.sub(r"</(?:antml:)?function_calls?>", "</tool_calls>", n, flags=re.IGNORECASE)
    n = re.sub(r"<minimax:tool_call>", "<tool_calls>", n, flags=re.IGNORECASE)
    n = re.sub(r"</minimax:tool_call>", "</tool_calls>", n, flags=re.IGNORECASE)
    n = re.sub(r"<antml:invoke", "<invoke", n, flags=re.IGNORECASE)
    n = re.sub(r"</antml:invoke>", "</invoke>", n, flags=re.IGNORECASE)
    n = re.sub(r"<antml:parameter", "<parameter", n, flags=re.IGNORECASE)
    n = re.sub(r"</antml:parameter>", "</parameter>", n, flags=re.IGNORECASE)
    return n


def _scan_xml_envelope_spans(text: str, tag_names: Tuple[str, ...]) -> List[Tuple[int, int, int, int, bool]]:
    """
    Parameter-aware envelope scanner.
    Finds outer <tag>...</tag> (and unclosed <tag>...EOF) spans without being fooled by
    literal </tool_calls> or </invoke> appearing inside <parameter>...</parameter> values.

    Returns list of tuples: (full_start, inner_start, inner_end, full_end, is_closed)
    """
    spans = []
    open_pat = re.compile(r"<(" + "|".join(tag_names) + r")\b[^>]*>", re.IGNORECASE)
    tag_pat = re.compile(
        r"<(/?)(" + "|".join(tag_names) + r"|invoke|parameter|param|arg)\b([^>]*)>",
        re.IGNORECASE,
    )

    pos = 0
    length = len(text)
    while pos < length:
        m_open = open_pat.search(text, pos)
        if not m_open:
            break

        tag_used = m_open.group(1).lower()
        full_start = m_open.start()
        inner_start = m_open.end()

        if m_open.group(0).rstrip().endswith("/>"):
            spans.append((full_start, inner_start, inner_start, inner_start, True))
            pos = inner_start
            continue

        depth = 1
        in_param = False
        found_close = False

        for tm in tag_pat.finditer(text, inner_start):
            is_close = tm.group(1) == "/"
            tname = tm.group(2).lower()
            tattrs = tm.group(3)
            is_self_close = tattrs.rstrip().endswith("/")

            if tname in ("parameter", "param", "arg"):
                if not is_close and not is_self_close:
                    in_param = True
                elif is_close and in_param:
                    # Peek ahead past whitespace: a real </parameter> is followed by another XML tag or EOF
                    after = text[tm.end():].lstrip()
                    if not after or re.match(r"^<(?:parameter|param|arg|/invoke|/" + re.escape(tag_used) + r"|<invoke)\b", after, flags=re.IGNORECASE) or after.startswith("</"):
                        in_param = False
                continue

            if tname == tag_used:
                if not is_close and not is_self_close and not in_param:
                    depth += 1
                elif is_close:
                    if not in_param:
                        depth -= 1
                        if depth <= 0:
                            spans.append((full_start, inner_start, tm.start(), tm.end(), True))
                            pos = tm.end()
                            found_close = True
                            break
                    else:
                        # Handle LLM forgetting </parameter> right before </invoke></tool_calls>
                        before = text[inner_start:tm.start()].rstrip()
                        after = text[tm.end():].lstrip()
                        if before.lower().endswith("</invoke>") and (
                            not after
                            or after.startswith("```")
                            or after.lower().startswith(("<tool_response", "<function_response", "<" + tag_used))
                        ):
                            spans.append((full_start, inner_start, tm.start(), tm.end(), True))
                            pos = tm.end()
                            found_close = True
                            break

        if not found_close:
            spans.append((full_start, inner_start, length, length, False))
            break

    return spans


def strip_all_tool_tags(text: str) -> str:
    """
    Unconditionally removes all tool calling XML tags, DeepSeek native markers,
    fenced tool call blocks, hallucinated <tool_response> blocks, and stray fragments.
    """
    if not text:
        return ""

    clean = _normalize_tool_tags(text)

    # 1. Remove DeepSeek native markers (complete or unclosed at EOF)
    ds_calls_pat = r"<[|｜]\s*tool[\s_▁]*calls?[\s_▁]*begin\s*[|｜]>[\s\S]*?(?:<[|｜]\s*tool[\s_▁]*calls?[\s_▁]*end\s*[|｜]>|$)"
    ds_call_pat = r"<[|｜]\s*tool[\s_▁]*call[\s_▁]*begin\s*[|｜]>[\s\S]*?(?:<[|｜]\s*tool[\s_▁]*call[\s_▁]*end\s*[|｜]>|$)"
    clean = re.sub(ds_calls_pat, "", clean, flags=re.IGNORECASE)
    clean = re.sub(ds_call_pat, "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"<[|｜]\s*tool[\s_▁\w]*?[|｜]>", "", clean, flags=re.IGNORECASE)

    # 2. Remove parameter-aware <tool_calls> and <tool_call> spans (complete or truncated)
    for tag in ("tool_calls", "tool_call"):
        spans = _scan_xml_envelope_spans(clean, (tag,))
        if spans:
            pieces = []
            last = 0
            for fs, _, _, fe, is_closed in spans:
                # Also swallow immediately surrounding ```xml / ``` if present
                prefix_slice = clean[last:fs]
                suffix_slice_start = fe
                m_pre = re.search(r"```(?:xml|json|tool_call|tool_calls|text)?\s*$", prefix_slice, flags=re.IGNORECASE)
                if m_pre:
                    prefix_slice = prefix_slice[: m_pre.start()]
                    if clean[fe:].lstrip().startswith("```"):
                        m_suf = re.match(r"^\s*```", clean[fe:])
                        if m_suf:
                            suffix_slice_start = fe + m_suf.end()
                pieces.append(prefix_slice)
                last = suffix_slice_start
            pieces.append(clean[last:])
            clean = "".join(pieces)

    # 3. Remove bare <invoke ...>...</invoke> or trailing unclosed <invoke ...>
    clean = re.sub(r"```(?:xml|json|text)?\s*<invoke\s+[\s\S]*?(?:</invoke>|/>)\s*```", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"<invoke\s+[^>]*/>", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"<invoke\s+[^>]*name=[\s\S]*?(?:</invoke>|$)", "", clean, flags=re.IGNORECASE)

    # 4. Remove Qwen <function=...>...</function> and Mistral [TOOL_CALLS]...
    clean = re.sub(r"<function=[^>]+>[\s\S]*?(?:</function>|$)", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\[TOOL_CALLS\][\s\S]*$", "", clean, flags=re.IGNORECASE)

    # 5. Remove hallucinated <tool_response>...</tool_response>
    clean = re.sub(r"<tool_response[^>]*>[\s\S]*?(?:</tool_response>|$)", "", clean, flags=re.IGNORECASE)

    # 6. Strip stray / orphaned tags or partial cut remnants
    clean = re.sub(r"</?(?:tool_calls?|function_calls?|invoke|parameter|param|arg)\b[^>]*>", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"</?[|｜]DSML[|｜][^>]*>", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"^/?tool_calls?>", "", clean, flags=re.IGNORECASE)
    clean = re.sub(r"</?$", "", clean)

    # 7. Clean empty code fences left behind
    clean = re.sub(r"```(?:xml|json|tool_call|tool_calls|text)?\s*```", "", clean, flags=re.IGNORECASE)
    return clean.strip()


# ==================== Schema-Guided Name & Parameter Resolution ====================

def _build_tool_lookup(tools: Optional[List[Tool]]) -> Tuple[Dict[str, Tuple[str, Dict[str, Any]]], Dict[str, List[Tuple[str, Dict[str, Any]]]]]:
    exact_map: Dict[str, Tuple[str, Dict[str, Any]]] = {}
    norm_map: Dict[str, List[Tuple[str, Dict[str, Any]]]] = {}

    if not tools:
        return exact_map, norm_map

    for t in tools:
        fn = t.get_function() if hasattr(t, "get_function") else t.function
        if not fn or not fn.name:
            continue
        params = fn.parameters or {}
        exact_map[fn.name] = (fn.name, params)
        norm_key = re.sub(r"[-_\s]+", "", fn.name.lower())
        norm_map.setdefault(norm_key, []).append((fn.name, params))

    return exact_map, norm_map


def _split_identifier_tokens(name: str) -> List[str]:
    # Split on separators and camelCase transitions
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [t.lower() for t in re.split(r"[-_.\s:]+", s) if t]


def _resolve_tool_schema(
    raw_name: str,
    exact_map: Dict[str, Tuple[str, Dict[str, Any]]],
    norm_map: Dict[str, List[Tuple[str, Dict[str, Any]]]],
) -> Tuple[str, Dict[str, Any]]:
    name = raw_name.strip()
    if name.endswith("()"):
        name = name[:-2].strip()

    if name in exact_map:
        return exact_map[name]

    # Strip namespace prefixes like functions.websearch / default_api:websearch / tool.websearch
    stripped = re.sub(r"^(?:functions?|tools?|default_api|call)[.:/]+", "", name, flags=re.IGNORECASE)
    if stripped in exact_map:
        return exact_map[stripped]

    # Case-insensitive exact match
    for k, val in exact_map.items():
        if k.lower() == stripped.lower():
            return val

    # Unique normalized match (ignoring _ and -)
    norm_key = re.sub(r"[-_\s]+", "", stripped.lower())
    matches = norm_map.get(norm_key, [])
    if len(matches) == 1:
        return matches[0]

    # Token-reordered match (e.g. search_web -> websearch, file_read -> read_file)
    tokens = _split_identifier_tokens(stripped)
    if len(tokens) >= 2:
        rev_key = "".join(reversed(tokens))
        rev_matches = norm_map.get(rev_key, [])
        if len(rev_matches) == 1:
            return rev_matches[0]
        sorted_tokens = sorted(tokens)
        token_candidates = []
        for k, val in exact_map.items():
            if sorted(_split_identifier_tokens(k)) == sorted_tokens:
                token_candidates.append(val)
        if len(token_candidates) == 1:
            return token_candidates[0]

    # High-confidence fuzzy typo match against declared tool names
    if exact_map:
        lower_to_key = {k.lower(): k for k in exact_map}
        close = difflib.get_close_matches(stripped.lower(), list(lower_to_key.keys()), n=1, cutoff=0.80)
        if close:
            return exact_map[lower_to_key[close[0]]]

    return stripped or name, {}


def _extract_schema_type(prop_schema: Optional[Dict[str, Any]]) -> Optional[str]:
    if not isinstance(prop_schema, dict):
        return None
    t = prop_schema.get("type")
    if isinstance(t, str):
        return t.lower()
    if isinstance(t, list):
        non_null = [str(x).lower() for x in t if str(x).lower() != "null"]
        if len(non_null) == 1:
            return non_null[0]
    for union_key in ("anyOf", "oneOf"):
        branches = prop_schema.get(union_key)
        if isinstance(branches, list):
            types = [b.get("type").lower() for b in branches if isinstance(b, dict) and isinstance(b.get("type"), str) and b.get("type").lower() != "null"]
            if len(types) == 1:
                return types[0]
    return None


def _snap_to_enum(val: Any, prop_schema: Optional[Dict[str, Any]]) -> Any:
    if not isinstance(prop_schema, dict):
        return val
    enum_vals = prop_schema.get("enum")
    if not isinstance(enum_vals, list) or not enum_vals:
        return val
    if val in enum_vals:
        return val
    if isinstance(val, str):
        v_strip = val.strip()
        for ev in enum_vals:
            if isinstance(ev, str) and ev.lower() == v_strip.lower():
                return ev
        v_norm = re.sub(r"[-_\s]+", "", v_strip.lower())
        norm_matches = [ev for ev in enum_vals if isinstance(ev, str) and re.sub(r"[-_\s]+", "", ev.lower()) == v_norm]
        if len(norm_matches) == 1:
            return norm_matches[0]
        str_enums = {ev.lower(): ev for ev in enum_vals if isinstance(ev, str)}
        close = difflib.get_close_matches(v_strip.lower(), list(str_enums.keys()), n=1, cutoff=0.82)
        if close:
            return str_enums[close[0]]
    return val


def _coerce_value_with_schema(raw_val: Any, prop_schema: Optional[Dict[str, Any]]) -> Any:
    if not isinstance(raw_val, str):
        return _snap_to_enum(raw_val, prop_schema)

    target_type = _extract_schema_type(prop_schema)
    if target_type is None:
        return _snap_to_enum(parse_parameter_value(raw_val), prop_schema)

    trimmed = raw_val.strip()

    if target_type == "string":
        # CRITICAL: Never coerce numeric/bool-looking strings like "12345" or "true" into non-strings!
        return _snap_to_enum(raw_val, prop_schema)

    if target_type == "integer":
        if not trimmed:
            return 0
        try:
            return _snap_to_enum(int(trimmed), prop_schema)
        except Exception:
            try:
                f = float(trimmed)
                return _snap_to_enum(int(f), prop_schema)
            except Exception:
                return _snap_to_enum(raw_val, prop_schema)

    if target_type == "number":
        if not trimmed:
            return 0.0
        try:
            val = float(trimmed)
            coerced = int(val) if val.is_integer() and "." not in trimmed else val
            return _snap_to_enum(coerced, prop_schema)
        except Exception:
            return _snap_to_enum(raw_val, prop_schema)

    if target_type == "boolean":
        low = trimmed.lower()
        if low in ("true", "yes", "1", "on"):
            return True
        if low in ("false", "no", "0", "off"):
            return False
        return raw_val

    if target_type in ("object", "array"):
        parsed = repair_and_parse_json(trimmed, allow_incomplete=True)
        if parsed is not None:
            return parsed
        if target_type == "array" and trimmed:
            if "," in trimmed:
                return [item.strip() for item in trimmed.split(",") if item.strip()]
            return [trimmed]
        return raw_val

    return _snap_to_enum(parse_parameter_value(raw_val), prop_schema)


def _normalize_args_with_schema(args: Dict[str, Any], schema: Dict[str, Any]) -> Dict[str, Any]:
    if not isinstance(args, dict):
        return {}

    props = schema.get("properties") if isinstance(schema, dict) else None
    if not isinstance(props, dict) or not props:
        return {k: parse_parameter_value(v) if isinstance(v, str) else v for k, v in args.items()}

    # Build normalized prop name lookup for typo resilience (camelCase <-> snake_case)
    norm_prop_map: Dict[str, str] = {}
    lower_prop_map: Dict[str, str] = {}
    for pk in props:
        norm_prop_map.setdefault(re.sub(r"[-_\s]+", "", pk.lower()), pk)
        lower_prop_map.setdefault(pk.lower(), pk)

    result: Dict[str, Any] = {}
    for k, v in args.items():
        target_k = k
        if target_k not in props:
            nk = re.sub(r"[-_\s]+", "", k.lower())
            if nk in norm_prop_map:
                target_k = norm_prop_map[nk]
            else:
                unused_lowers = [lk for lk, orig in lower_prop_map.items() if orig not in result and orig not in args]
                close = difflib.get_close_matches(k.lower(), unused_lowers, n=1, cutoff=0.82)
                if close:
                    target_k = lower_prop_map[close[0]]
        prop_schema = props.get(target_k)
        result[target_k] = _coerce_value_with_schema(v, prop_schema)

    return result


# ==================== XML Invoke & Parameter Extraction ====================

_XML_ENTITY_MAP = {
    "lt": "<",
    "gt": ">",
    "quot": '"',
    "apos": "'",
    "amp": "&",
}
_RE_XML_ENTITIES = re.compile(r"&(lt|gt|quot|apos|amp);")


def _unwrap_param_text(raw_val: str) -> str:
    """Unwraps CDATA, strips XML-framing newline on open/close, and decodes standard XML entities."""
    val = raw_val
    cdata_m = re.match(r"^\s*<!\[CDATA\[([\s\S]*?)\]\]>\s*$", val)
    if cdata_m:
        return cdata_m.group(1)

    if val in ("\n", "\r\n"):
        return val

    # Strip at most one leading \r?\n and one trailing \r?\n added by XML tag formatting
    if val.startswith("\r\n"):
        val = val[2:]
    elif val.startswith("\n"):
        val = val[1:]

    if val.endswith("\r\n"):
        val = val[:-2]
    elif val.endswith("\n"):
        val = val[:-1]

    if "&" in val:
        val = _RE_XML_ENTITIES.sub(lambda m: _XML_ENTITY_MAP[m.group(1)], val)

    return val


def _extract_attrs(attr_str: str) -> Dict[str, str]:
    attrs: Dict[str, str] = {}
    for m in re.finditer(r'([a-zA-Z_][\w\-:]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^\s"\'=<>`]+))', attr_str):
        key = m.group(1)
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else (m.group(4) or ""))
        attrs[key] = val
    return attrs


def _extract_parameters_from_invoke_body(
    inv_body: str,
    inv_attrs: Dict[str, str],
    schema: Dict[str, Any],
    allow_incomplete: bool = True,
    truncated_by_length: bool = False,
) -> Tuple[Optional[Dict[str, str]], bool]:
    """
    Extracts raw parameter string/value dict from an <invoke> body.
    Returns (raw_args_dict_or_None_if_aborted, had_unclosed_param).
    """
    raw_args: Dict[str, Any] = {}
    had_unclosed = False

    # Strategy 1: Standard <parameter name="...">...</parameter> (plus <param>/<arg> & <parameter=key>)
    param_open_pat = re.compile(
        r"<(?:parameter|param|arg)(?:\s+([^>]*?)|=([a-zA-Z0-9_\-\.]+))(/?)>",
        re.IGNORECASE,
    )
    param_close_pat = re.compile(r"</(?:parameter|param|arg)\s*>", re.IGNORECASE)

    matches = list(param_open_pat.finditer(inv_body))
    if matches:
        pos = 0
        while pos < len(inv_body):
            m_open = param_open_pat.search(inv_body, pos)
            if not m_open:
                break

            eq_name = m_open.group(2)
            attr_str = m_open.group(1) or ""
            is_self_close = m_open.group(3) == "/"
            p_attrs = _extract_attrs(attr_str)
            p_name = eq_name or p_attrs.get("name") or p_attrs.get("key")

            if is_self_close:
                if p_name:
                    raw_args[p_name] = p_attrs.get("value", "")
                pos = m_open.end()
                continue

            val_start = m_open.end()
            close_pos = -1
            next_pos = -1

            # Find real closing </parameter> whose following token is <parameter/<param/<arg or EOF
            for cm in param_close_pat.finditer(inv_body, val_start):
                after = inv_body[cm.end():].lstrip()
                if not after or param_open_pat.match(after) or after.lower().startswith(("</invoke", "</tool_call", "<invoke")):
                    close_pos = cm.start()
                    next_pos = cm.end()
                    break

            if close_pos != -1:
                if p_name:
                    raw_args[p_name] = _unwrap_param_text(inv_body[val_start:close_pos])
                pos = next_pos
            else:
                # Unclosed parameter: stop before next parameter open tag or EOF
                had_unclosed = True
                next_open = param_open_pat.search(inv_body, val_start)
                end_pos = next_open.start() if next_open else len(inv_body)
                if not allow_incomplete or (truncated_by_length and not next_open):
                    return None, True
                if p_name:
                    raw_args[p_name] = _unwrap_param_text(inv_body[val_start:end_pos])
                pos = end_pos

        return raw_args, had_unclosed

    # Strategy 2: JSON body directly inside <invoke name="foo">{"query": "..."}</invoke>
    body_stripped = inv_body.strip()
    if body_stripped.startswith(("{", "[")) or "```" in body_stripped:
        json_objs = _find_json_objects(body_stripped, allow_incomplete=allow_incomplete and not truncated_by_length)
        if json_objs and isinstance(json_objs[0], dict):
            return json_objs[0], False

    # Strategy 3: Tag-as-parameter-name inside <invoke>, e.g. <query>hello</query>
    props = schema.get("properties") if isinstance(schema, dict) else {}
    tag_params = list(re.finditer(r"<([a-zA-Z_][\w\-]*)\b[^>]*>([\s\S]*?)</\1>", inv_body))
    if tag_params:
        for tp in tag_params:
            tname = tp.group(1)
            if tname.lower() in ("invoke", "tool_calls", "tool_call", "parameter", "param", "arg"):
                continue
            if not props or tname in props or tname.lower() in {k.lower() for k in props}:
                raw_args[tname] = _unwrap_param_text(tp.group(2))
        if raw_args:
            return raw_args, False

    # Strategy 4: Attributes directly on <invoke name="websearch" query="hello" />
    extra_attrs = {k: v for k, v in inv_attrs.items() if k.lower() not in ("name", "id", "type", "string")}
    if extra_attrs:
        return extra_attrs, False

    return raw_args, had_unclosed


def _extract_invokes_from_block(
    block_content: str,
    block_closed: bool,
    exact_map: Dict[str, Tuple[str, Dict[str, Any]]],
    norm_map: Dict[str, List[Tuple[str, Dict[str, Any]]]],
    allow_incomplete: bool = True,
    truncated_by_length: bool = False,
) -> List[ToolCall]:
    calls: List[ToolCall] = []
    invoke_open_pat = re.compile(r"<invoke\s+([^>]*?)(/?)>", re.IGNORECASE)
    tag_pat = re.compile(r"<(/?)(invoke|parameter|param|arg)\b([^>]*)>", re.IGNORECASE)

    pos = 0
    length = len(block_content)
    while pos < length:
        m_inv = invoke_open_pat.search(block_content, pos)
        if not m_inv:
            break

        inv_attrs = _extract_attrs(m_inv.group(1))
        raw_fn_name = inv_attrs.get("name", "").strip()
        is_self_close = m_inv.group(2) == "/"

        if not raw_fn_name:
            pos = m_inv.end()
            continue

        resolved_name, schema = _resolve_tool_schema(raw_fn_name, exact_map, norm_map)

        if is_self_close:
            norm_args = _normalize_args_with_schema(
                {k: v for k, v in inv_attrs.items() if k.lower() not in ("name", "id", "type", "string")},
                schema,
            )
            calls.append(ToolCall(
                id=generate_call_id(),
                type="function",
                function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
            ))
            pos = m_inv.end()
            continue

        body_start = m_inv.end()
        in_param = False
        close_start = -1
        close_end = -1

        for tm in tag_pat.finditer(block_content, body_start):
            is_close = tm.group(1) == "/"
            tname = tm.group(2).lower()
            tattrs = tm.group(3)
            t_self_close = tattrs.rstrip().endswith("/")

            if tname in ("parameter", "param", "arg"):
                if not is_close and not t_self_close:
                    in_param = True
                elif is_close and in_param:
                    after = block_content[tm.end():].lstrip()
                    if not after or re.match(r"^<(?:parameter|param|arg|/invoke|<invoke)\b", after, flags=re.IGNORECASE):
                        in_param = False
                continue

            if tname == "invoke":
                if is_close:
                    if not in_param:
                        close_start = tm.start()
                        close_end = tm.end()
                        break
                    else:
                        after = block_content[tm.end():].lstrip()
                        if not after or re.match(r"^(?:<invoke|</tool_calls?|$)", after, flags=re.IGNORECASE):
                            close_start = tm.start()
                            close_end = tm.end()
                            break
                elif not is_close and not in_param:
                    # LLM forgot </invoke> before starting next <invoke>
                    close_start = tm.start()
                    close_end = tm.start()
                    break

        is_closed_invoke = close_start != -1
        if close_start == -1:
            if not allow_incomplete:
                break
            inv_body = block_content[body_start:]
            pos = length
        else:
            inv_body = block_content[body_start:close_start]
            pos = close_end

        raw_args, had_unclosed_param = _extract_parameters_from_invoke_body(
            inv_body,
            inv_attrs,
            schema,
            allow_incomplete=allow_incomplete,
            truncated_by_length=truncated_by_length,
        )
        if raw_args is None:
            # Truncated mid-parameter on explicit length limit; stop adding incomplete invoke
            continue

        # If truncated by length and invoke itself wasn't closed AND has no complete params, skip
        if truncated_by_length and not is_closed_invoke and (had_unclosed_param or not raw_args):
            continue

        norm_args = _normalize_args_with_schema(raw_args, schema)
        calls.append(ToolCall(
            id=generate_call_id(),
            type="function",
            function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
        ))

    return calls


def _resolve_forced_tool_name(tool_choice: Any, tools: Optional[List[Tool]]) -> Optional[str]:
    if isinstance(tool_choice, dict):
        tc_type = str(tool_choice.get("type", "")).strip().lower()
        if tc_type == "function":
            fn = tool_choice.get("function")
            if isinstance(fn, dict) and fn.get("name"):
                return str(fn["name"])
            if tool_choice.get("name"):
                return str(tool_choice["name"])
        elif tc_type == "tool" and tool_choice.get("name"):
            return str(tool_choice["name"])
    if tools and len(tools) == 1:
        fn = tools[0].get_function() if hasattr(tools[0], "get_function") else tools[0].function
        if fn and fn.name:
            return fn.name
    return None


def _append_json_tool_calls(
    obj: Any,
    tool_calls: List[ToolCall],
    exact_map: Dict[str, Tuple[str, Dict[str, Any]]],
    norm_map: Dict[str, List[Tuple[str, Dict[str, Any]]]],
    require_known_tool: bool = False,
    fallback_tool_name: Optional[str] = None,
):
    items = obj if isinstance(obj, list) else [obj]
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_fn = item.get("name") or item.get("function") or item.get("tool")
        if isinstance(raw_fn, dict):
            raw_fn = raw_fn.get("name")
        if not raw_fn or not isinstance(raw_fn, str):
            # Salvage argument-only JSON dict when target tool is unambiguous (tool_choice or single tool)
            if fallback_tool_name and fallback_tool_name in exact_map:
                _, schema = exact_map[fallback_tool_name]
                props = schema.get("properties") if isinstance(schema, dict) else {}
                if not props or any(k in props for k in item.keys()):
                    norm_args = _normalize_args_with_schema(item, schema)
                    tool_calls.append(ToolCall(
                        id=generate_call_id(),
                        type="function",
                        function=FunctionCall(name=fallback_tool_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
                    ))
            continue

        resolved_name, schema = _resolve_tool_schema(raw_fn, exact_map, norm_map)
        if require_known_tool and exact_map and resolved_name not in exact_map:
            continue

        has_args_key = any(k in item for k in ("arguments", "parameters", "args", "input"))
        if require_known_tool and not has_args_key:
            continue

        args = item.get("arguments")
        if args is None:
            args = item.get("parameters")
        if args is None:
            args = item.get("args")
        if args is None:
            args = item.get("input")
        if args is None:
            args = {}

        if isinstance(args, str):
            parsed = repair_and_parse_json(args, allow_incomplete=True)
            args = parsed if parsed is not None else ({"_raw": args} if args.strip() else {})
        if not isinstance(args, dict):
            args = {"value": args} if args is not None else {}

        norm_args = _normalize_args_with_schema(args, schema)
        tool_calls.append(ToolCall(
            id=generate_call_id(),
            type="function",
            function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
        ))


# ==================== Main Parser Entry Point ====================

def parse_xml_tool_calls(
    text: str,
    tools: Optional[List[Tool]] = None,
    allow_incomplete: bool = True,
    truncated_by_length: bool = False,
    tool_choice: Any = None,
) -> Tuple[str, List[ToolCall]]:
    """
    Ultra-resilient multi-format tool call parser.
    Supports:
    - Standard XML <tool_calls><invoke name="...">...</invoke></tool_calls> (parameter-aware!)
    - Truncated/unclosed XML recovery (missing </tool_calls>, </invoke>, </parameter>)
    - Self-closing <invoke name="..." />, JSON inside <invoke>, tag-as-param, attributes-as-param
    - DeepSeek Native format (<｜tool▁calls▁begin｜>, spaces or underscores or ▁)
    - DeepSeek DSML (<｜DSML｜function_calls>, <|DSML|tool_calls>)
    - Qwen XML (<function=name><parameter=key>val</parameter></function>)
    - Mistral ([TOOL_CALLS]) & Llama (<function=name>{...}</function>)
    - JSON inside <tool_call> or markdown ```json fences (validated against declared tools)
    - Schema-guided tool name resolution & parameter type coercion
    """
    if not text:
        return text, []

    exact_map, norm_map = _build_tool_lookup(tools)
    fallback_tool_name = _resolve_forced_tool_name(tool_choice, tools)
    tool_calls: List[ToolCall] = []

    # 1. DeepSeek Native Tool Call Format (supports space, _, and Unicode ▁ separators)
    ds_pat = (
        r"<[|｜]\s*tool[\s_▁]*call[\s_▁]*begin\s*[|｜]>?"
        r"(?:function)?(?:<[|｜]\s*tool[\s_▁]*sep\s*[|｜]>|\s+)?"
        r"([a-zA-Z0-9_\-\.]+)\s*([\s\S]*?)"
        r"(?:<[|｜]\s*tool[\s_▁]*call[\s_▁]*end\s*[|｜]>|(?=<[|｜]\s*tool[\s_▁]*call[\s_▁]*begin)|<[|｜]\s*tool[\s_▁]*calls[\s_▁]*end\s*[|｜]>|$)"
    )
    if re.search(r"<[|｜]\s*tool[\s_▁]*call[\s_▁]*begin\s*[|｜]>", text, flags=re.IGNORECASE):
        for match in re.finditer(ds_pat, text, flags=re.IGNORECASE):
            raw_fn = match.group(1).strip()
            body = match.group(2).strip()
            resolved_name, schema = _resolve_tool_schema(raw_fn, exact_map, norm_map)
            json_objs = _find_json_objects(body, allow_incomplete=allow_incomplete and not truncated_by_length)
            args_dict = json_objs[0] if (json_objs and isinstance(json_objs[0], dict)) else {}
            norm_args = _normalize_args_with_schema(args_dict, schema)
            tool_calls.append(ToolCall(
                id=generate_call_id(),
                type="function",
                function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
            ))

    normalized = _normalize_tool_tags(text)

    # 2. Qwen XML Format: <function=name><parameter=key>val</parameter></function>
    if not tool_calls and re.search(r"<function\s*=", normalized, flags=re.IGNORECASE):
        for fm in re.finditer(r"<function\s*=\s*([^>\s]+)\s*>([\s\S]*?)(?:</function>|(?=<function\s*=)|$)", normalized, flags=re.IGNORECASE):
            raw_fn = fm.group(1).strip().strip('"\'')
            body = fm.group(2)
            # Distinguish Qwen XML params (<parameter=...>) vs Llama JSON body
            if re.search(r"<parameter\s*=", body, flags=re.IGNORECASE):
                resolved_name, schema = _resolve_tool_schema(raw_fn, exact_map, norm_map)
                raw_args: Dict[str, Any] = {}
                for pm in re.finditer(r"<parameter\s*=\s*([^>\s]+)\s*>([\s\S]*?)(?:</parameter>|(?=<parameter\s*=)|$)", body, flags=re.IGNORECASE):
                    pk = pm.group(1).strip().strip('"\'')
                    pv = _unwrap_param_text(pm.group(2))
                    raw_args[pk] = pv
                norm_args = _normalize_args_with_schema(raw_args, schema)
                tool_calls.append(ToolCall(
                    id=generate_call_id(),
                    type="function",
                    function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
                ))
            else:
                json_objs = _find_json_objects(body, allow_incomplete=allow_incomplete and not truncated_by_length)
                if json_objs and isinstance(json_objs[0], dict):
                    resolved_name, schema = _resolve_tool_schema(raw_fn, exact_map, norm_map)
                    norm_args = _normalize_args_with_schema(json_objs[0], schema)
                    tool_calls.append(ToolCall(
                        id=generate_call_id(),
                        type="function",
                        function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
                    ))

    # 3. Parameter-aware XML <tool_calls> / <tool_call> blocks
    if not tool_calls:
        tc_spans = _scan_xml_envelope_spans(normalized, ("tool_calls", "tool_call"))
        for _, ins, ine, _, is_closed in tc_spans:
            if not is_closed and not allow_incomplete:
                continue
            block_str = normalized[ins:ine].strip()
            if not block_str:
                continue
            if "<invoke" in block_str.lower():
                parsed_xml = _extract_invokes_from_block(
                    block_str,
                    is_closed,
                    exact_map,
                    norm_map,
                    allow_incomplete=allow_incomplete,
                    truncated_by_length=truncated_by_length,
                )
                tool_calls.extend(parsed_xml)
            else:
                json_objs = _find_json_objects(block_str, allow_incomplete=allow_incomplete and not truncated_by_length)
                for obj in json_objs:
                    _append_json_tool_calls(
                        obj,
                        tool_calls,
                        exact_map,
                        norm_map,
                        require_known_tool=False,
                        fallback_tool_name=fallback_tool_name,
                    )

    # 4. Bare <invoke ...>...</invoke> (or truncated bare <invoke ...>) outside <tool_calls>
    if not tool_calls and re.search(r"<invoke\s+[^>]*name=", normalized, flags=re.IGNORECASE):
        tool_calls.extend(
            _extract_invokes_from_block(
                normalized,
                True,
                exact_map,
                norm_map,
                allow_incomplete=allow_incomplete,
                truncated_by_length=truncated_by_length,
            )
        )

    # 5. Mistral [TOOL_CALLS] format
    if not tool_calls and "[TOOL_CALLS]" in normalized.upper():
        idx = normalized.upper().find("[TOOL_CALLS]")
        tail = normalized[idx + len("[TOOL_CALLS]"):].strip()
        m_args = re.match(r"^([a-zA-Z0-9_\-\.]+)\s*\[ARGS\]\s*([\s\S]*)$", tail, flags=re.IGNORECASE)
        if m_args:
            resolved_name, schema = _resolve_tool_schema(m_args.group(1), exact_map, norm_map)
            json_objs = _find_json_objects(m_args.group(2), allow_incomplete=allow_incomplete and not truncated_by_length)
            args_dict = json_objs[0] if (json_objs and isinstance(json_objs[0], dict)) else {}
            norm_args = _normalize_args_with_schema(args_dict, schema)
            tool_calls.append(ToolCall(
                id=generate_call_id(),
                type="function",
                function=FunctionCall(name=resolved_name, arguments=json.dumps(norm_args, ensure_ascii=False)),
            ))
        else:
            json_objs = _find_json_objects(tail, allow_incomplete=allow_incomplete and not truncated_by_length)
            for obj in json_objs:
                _append_json_tool_calls(obj, tool_calls, exact_map, norm_map, require_known_tool=False)

    # 6. Fallback check for ```json / ```tool_call blocks OR standalone JSON tool call objects
    parsed_code_block_spans: List[Tuple[int, int]] = []
    if not tool_calls:
        fence_pat = re.compile(r"```(?:json|tool_call|tool_calls)?\s*([\s\S]*?)(?:\s*```|$)", flags=re.IGNORECASE)
        for cm in fence_pat.finditer(text):
            full_match = cm.group(0)
            is_closed_fence = full_match.rstrip().endswith("```")
            if not is_closed_fence and not (allow_incomplete and not truncated_by_length):
                continue
            cb = cm.group(1)
            before_count = len(tool_calls)
            json_objs = _find_json_objects(cb, allow_incomplete=allow_incomplete and not truncated_by_length)
            for obj in json_objs:
                _append_json_tool_calls(
                    obj,
                    tool_calls,
                    exact_map,
                    norm_map,
                    require_known_tool=bool(exact_map),
                    fallback_tool_name=fallback_tool_name if cm.group(0).lower().lstrip().startswith("```tool_call") else None,
                )
            if len(tool_calls) > before_count:
                parsed_code_block_spans.append((cm.start(), cm.end()))

        # Check standalone raw JSON if entire response is essentially a JSON tool call
        if not tool_calls and text.lstrip().startswith(("{", "[")):
            json_objs = _find_json_objects(text.lstrip(), allow_incomplete=allow_incomplete and not truncated_by_length)
            for obj in json_objs:
                _append_json_tool_calls(obj, tool_calls, exact_map, norm_map, require_known_tool=True)

    # 7. Clean text: remove all tool call tags, fences, parsed JSON tool blocks, and hallucinations
    text_for_clean = text
    if parsed_code_block_spans:
        pieces = []
        last = 0
        for s_pos, e_pos in parsed_code_block_spans:
            pieces.append(text_for_clean[last:s_pos])
            last = e_pos
        pieces.append(text_for_clean[last:])
        text_for_clean = "".join(pieces)

    clean_text = strip_all_tool_tags(text_for_clean)
    if tool_calls and clean_text.lstrip().startswith(("{", "[")):
        # If raw JSON tool call was the entire text, don't duplicate it as prose
        stripped = clean_text.strip()
        if stripped.startswith(("{", "[")):
            parsed = repair_and_parse_json(stripped, allow_incomplete=True)
            if parsed is not None:
                clean_text = ""

    return clean_text, tool_calls


def normalize_tool_calls_with_schema(
    tool_calls: List[ToolCall],
    tools: Optional[List[Tool]] = None,
) -> List[ToolCall]:
    """Normalizes tool names, repairs malformed/truncated JSON arguments, and coerces parameter types."""
    if not tool_calls:
        return []
    exact_map, norm_map = _build_tool_lookup(tools)
    normalized_list: List[ToolCall] = []
    for tc in tool_calls:
        raw_name = tc.function.name or ""
        resolved_name, schema = _resolve_tool_schema(raw_name, exact_map, norm_map)
        raw_args = tc.function.arguments
        if isinstance(raw_args, dict):
            args_dict = raw_args
        elif isinstance(raw_args, str):
            parsed = repair_and_parse_json(raw_args, allow_incomplete=True)
            args_dict = parsed if isinstance(parsed, dict) else ({"_raw": raw_args} if raw_args.strip() else {})
        else:
            args_dict = {}

        norm_args = _normalize_args_with_schema(args_dict, schema)
        normalized_list.append(ToolCall(
            id=tc.id or generate_call_id(),
            type=tc.type or "function",
            function=FunctionCall(
                name=resolved_name,
                arguments=json.dumps(norm_args, ensure_ascii=False),
            ),
        ))
    return normalized_list
