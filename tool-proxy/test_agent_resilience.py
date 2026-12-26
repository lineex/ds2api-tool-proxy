import unittest
import asyncio
import json
from models import ChatMessage, Tool, ToolFunction, ChatCompletionRequest
from tool_parser import parse_xml_tool_calls, strip_all_tool_tags
from stream_parser import UnifiedStreamParser
from message_converter import convert_messages
from prompt_injector import format_tools_as_xml_prompt
from proxy import stream_chat_completion, assemble_non_stream_response, map_model_name, compute_effective_max_tokens
from http_client import adjust_payload_for_token_limit_error
from anthropic_handler import stream_anthropic_messages, convert_anthropic_messages, handle_anthropic_count_tokens
from responses_handler import stream_responses_create, parse_responses_input, RESPONSE_STORE, RESPONSE_HISTORY


def make_search_tools():
    return [
        Tool(
            type="function",
            function=ToolFunction(
                name="websearch",
                description="Search the web",
                parameters={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "include_domains": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["query"],
                },
            ),
        ),
        Tool(
            type="function",
            function=ToolFunction(
                name="write_file",
                description="Write content to file",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                    },
                    "required": ["path", "content"],
                },
            ),
        ),
        Tool(
            type="function",
            function=ToolFunction(
                name="get_time",
                description="Get current time",
                parameters={"type": "object", "properties": {}},
            ),
        ),
    ]


async def fake_sse_stream(chunks, finish_reason="stop", include_native_tc=None):
    for c in chunks:
        data = {"id": "chatcmpl-test", "choices": [{"index": 0, "delta": {"content": c}, "finish_reason": None}]}
        yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    if include_native_tc:
        for tc in include_native_tc:
            data = {"id": "chatcmpl-test", "choices": [{"index": 0, "delta": {"tool_calls": [tc]}, "finish_reason": None}]}
            yield f"data: {json.dumps(data, ensure_ascii=False)}\n\n"
    if finish_reason:
        end_data = {"id": "chatcmpl-test", "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
        yield f"data: {json.dumps(end_data, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


class TestAgentResilience(unittest.TestCase):
    def test_multi_invoke_no_premature_truncation_all_protocols(self):
        tools = make_search_tools()
        chunks = [
            "好的，我同时查三个内容。\n",
            "<tool_ca", "lls>\n",
            "<invoke name=\"websearch\"><parameter name=\"query\">news 1</parameter></invoke>\n",
            "<invoke name=\"websearch\"><parameter name=\"query\">news 2</parameter></invoke>\n",
            "<invoke name=\"get_time\"></invoke>\n",
            "</tool_calls>",
        ]

        # 1. OpenAI Chat Completions stream
        async def run_openai():
            req_events = []
            async for sse in stream_chat_completion(fake_sse_stream(chunks), True, "dsv4", tools=tools, include_usage=True):
                for line in sse.splitlines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        req_events.append(json.loads(line[5:].strip()))
            return req_events

        oai_evts = asyncio.run(run_openai())
        tc_evts = [e for e in oai_evts if e.get("choices") and e["choices"][0].get("delta", {}).get("tool_calls")]
        self.assertEqual(len(tc_evts), 1)
        self.assertEqual(len(tc_evts[0]["choices"][0]["delta"]["tool_calls"]), 3)
        self.assertIsNone(tc_evts[0]["choices"][0]["finish_reason"])
        finish_evts = [e for e in oai_evts if e.get("choices") and e["choices"][0].get("finish_reason")]
        self.assertEqual(finish_evts[-1]["choices"][0]["finish_reason"], "tool_calls")
        # Ensure no tool tag leaked into content
        all_text = "".join(e["choices"][0]["delta"].get("content", "") for e in oai_evts if e.get("choices"))
        self.assertEqual(all_text.strip(), "好的，我同时查三个内容。")

        # 2. Anthropic stream
        async def run_anthropic():
            evts = []
            async for sse in stream_anthropic_messages(fake_sse_stream(chunks), "claude-opus-4-6", True, tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:"):
                        evts.append(json.loads(line[5:].strip()))
            return evts

        ant_evts = asyncio.run(run_anthropic())
        tool_uses = [e for e in ant_evts if e.get("type") == "content_block_start" and e["content_block"]["type"] == "tool_use"]
        self.assertEqual(len(tool_uses), 3)
        msg_delta = [e for e in ant_evts if e.get("type") == "message_delta"][-1]
        self.assertEqual(msg_delta["delta"]["stop_reason"], "tool_use")

        # 3. Responses API stream
        req = ChatCompletionRequest(model="gpt-5", messages=[ChatMessage(role="user", content="test")], tools=tools)

        async def run_responses():
            evts = []
            async for sse in stream_responses_create(fake_sse_stream(chunks), req, "gpt-5"):
                for line in sse.splitlines():
                    if line.startswith("data:"):
                        evts.append(json.loads(line[5:].strip()))
            return evts

        resp_evts = asyncio.run(run_responses())
        completed = [e for e in resp_evts if e.get("type") == "response.completed"][0]
        fc_items = [x for x in completed["response"]["output"] if x["type"] == "function_call"]
        self.assertEqual(len(fc_items), 3)

    def test_backticks_html_and_nested_tags_inside_parameter(self):
        tools = make_search_tools()
        code_content = (
            "# Title\n"
            "```python\n"
            "html = '<div class=\"box\">a < b & c > d</div>'\n"
            "marker = '</tool_calls></invoke><think>'\n"
            "```\n"
        )
        chunks = [
            "<tool_calls>\n",
            "<invoke name=\"write_file\">\n",
            "<parameter name=\"path\">demo.md</parameter>\n",
            "<parameter name=\"content\">\n",
            "# Title\n```python\n",
            "html = '<div class=\"box\">a < b & c > d</div>'\n",
            "marker = '</tool_calls></invoke><think>'\n",
            "```\n",
            "</parameter>\n",
            "</invoke>\n",
            "</tool_calls>",
        ]

        async def run():
            evts = []
            async for sse in stream_chat_completion(fake_sse_stream(chunks), True, "dsv4", tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        evts.append(json.loads(line[5:].strip()))
            return evts

        evts = asyncio.run(run())
        tc_evts = [e for e in evts if e.get("choices") and e["choices"][0].get("delta", {}).get("tool_calls")]
        self.assertEqual(len(tc_evts), 1)
        tc = tc_evts[0]["choices"][0]["delta"]["tool_calls"][0]
        args = json.loads(tc["function"]["arguments"])
        self.assertEqual(args["path"], "demo.md")
        self.assertIn("<div class=\"box\">a < b & c > d</div>", args["content"])
        self.assertIn("</tool_calls></invoke><think>", args["content"])
        self.assertIn("```python", args["content"])

    def test_fenced_tool_call_no_fence_leakage(self):
        tools = make_search_tools()
        chunks = [
            "```", "xml\n",
            "<tool_calls>\n",
            "<invoke name=\"websearch\"><parameter name=\"query\">AI 2026</parameter></invoke>\n",
            "</tool_calls>\n",
            "```",
        ]

        async def run():
            evts = []
            async for sse in stream_anthropic_messages(fake_sse_stream(chunks), "claude-3-5-sonnet-latest", True, tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:"):
                        evts.append(json.loads(line[5:].strip()))
            return evts

        evts = asyncio.run(run())
        text_deltas = "".join(e["delta"].get("text", "") for e in evts if e.get("type") == "content_block_delta" and e["delta"]["type"] == "text_delta")
        self.assertEqual(text_deltas, "")
        tool_uses = [e for e in evts if e.get("type") == "content_block_start" and e["content_block"]["type"] == "tool_use"]
        self.assertEqual(len(tool_uses), 1)
        self.assertEqual(tool_uses[0]["content_block"]["name"], "websearch")

    def test_normal_markdown_and_json_not_blocked(self):
        tools = make_search_tools()
        chunks = [
            "Here is code:\n",
            "```python\n",
            "print([1, 2])\n",
            "```\n",
            "And example JSON:\n",
            "```json\n",
            "{\"name\": \"Alice\", \"age\": 30}\n",
            "```",
        ]

        async def run():
            evts = []
            async for sse in stream_chat_completion(fake_sse_stream(chunks), True, "dsv4", tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        evts.append(json.loads(line[5:].strip()))
            return evts

        evts = asyncio.run(run())
        tc_evts = [e for e in evts if e.get("choices") and e["choices"][0].get("delta", {}).get("tool_calls")]
        self.assertEqual(tc_evts, [])
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in evts if e.get("choices"))
        self.assertIn("Alice", content)
        self.assertIn("print([1, 2])", content)

    def test_truncated_tool_call_recovery_and_length_handling(self):
        tools = make_search_tools()
        # 1. Missing closing tags on normal stop -> salvaged!
        truncated_xml = '<tool_calls>\n<invoke name="websearch">\n<parameter name="query">2026 Nobel'
        clean, tcs = parse_xml_tool_calls(truncated_xml, tools=tools, allow_incomplete=True, truncated_by_length=False)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "websearch")
        self.assertEqual(json.loads(tcs[0].function.arguments)["query"], "2026 Nobel")
        self.assertEqual(clean, "")

        # 2. Truncated JSON inside <tool_call> -> salvaged via JSON repair!
        truncated_json = '<tool_call>{"name": "websearch", "arguments": {"query": "Python 3.14", "limit": 5'
        clean2, tcs2 = parse_xml_tool_calls(truncated_json, tools=tools, allow_incomplete=True, truncated_by_length=False)
        self.assertEqual(len(tcs2), 1)
        self.assertEqual(json.loads(tcs2[0].function.arguments), {"query": "Python 3.14", "limit": 5})

        # 3. Explicit length cutoff mid-parameter -> do not fabricate broken write_file, report finish_reason="length"!
        async def run_length_cutoff():
            chunks = ['<tool_calls><invoke name="write_file"><parameter name="path">x.py</parameter><parameter name="content">half_code']
            evts = []
            async for sse in stream_chat_completion(fake_sse_stream(chunks, finish_reason="length"), True, "dsv4", tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        evts.append(json.loads(line[5:].strip()))
            return evts

        len_evts = asyncio.run(run_length_cutoff())
        tc_evts = [e for e in len_evts if e.get("choices") and e["choices"][0].get("delta", {}).get("tool_calls")]
        self.assertEqual(tc_evts, [])
        fin = [e for e in len_evts if e.get("choices") and e["choices"][0].get("finish_reason")][-1]
        self.assertEqual(fin["choices"][0]["finish_reason"], "length")

    def test_exotic_formats_and_schema_coercion(self):
        tools = make_search_tools()

        # DeepSeek native with Unicode U+2581 (▁)
        ds_u2581 = '<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>websearch\n```json\n{"query": "12345", "limit": "8"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>'
        _, tcs1 = parse_xml_tool_calls(ds_u2581, tools=tools)
        self.assertEqual(len(tcs1), 1)
        args1 = json.loads(tcs1[0].function.arguments)
        # query MUST remain string "12345", limit MUST become integer 8!
        self.assertIsInstance(args1["query"], str)
        self.assertEqual(args1["query"], "12345")
        self.assertEqual(args1["limit"], 8)

        # Full-width DSML function_calls
        dsml = '<｜DSML｜function_calls>\n<｜DSML｜invoke name="functions.WebSearch">\n<｜DSML｜parameter name="query" string="true">true</｜DSML｜parameter>\n<｜DSML｜parameter name="include_domains">[\'a.com\', \'b.com\']</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>'
        _, tcs2 = parse_xml_tool_calls(dsml, tools=tools)
        self.assertEqual(len(tcs2), 1)
        self.assertEqual(tcs2[0].function.name, "websearch")
        args2 = json.loads(tcs2[0].function.arguments)
        # "true" must remain string "true" because schema type is string!
        self.assertIs(args2["query"], args2["query"])
        self.assertEqual(args2["query"], "true")
        self.assertIsInstance(args2["query"], str)
        self.assertEqual(args2["include_domains"], ["a.com", "b.com"])

        # Qwen <function=...>
        qwen = '<tool_call>\n<function=websearch>\n<parameter=query>\nlatest LLM\n</parameter>\n</function>\n</tool_call>'
        _, tcs3 = parse_xml_tool_calls(qwen, tools=tools)
        self.assertEqual(len(tcs3), 1)
        self.assertEqual(json.loads(tcs3[0].function.arguments)["query"], "latest LLM")

        # Self-closing <invoke name="get_time" />
        _, tcs4 = parse_xml_tool_calls('<tool_calls><invoke name="get_time" /></tool_calls>', tools=tools)
        self.assertEqual(len(tcs4), 1)
        self.assertEqual(tcs4[0].function.name, "get_time")

        # JSON directly inside <invoke>
        _, tcs5 = parse_xml_tool_calls('<tool_calls><invoke name="websearch">{"query": "hello"}</invoke></tool_calls>', tools=tools)
        self.assertEqual(len(tcs5), 1)
        self.assertEqual(json.loads(tcs5[0].function.arguments)["query"], "hello")

    def test_post_tool_hallucination_stopped(self):
        tools = make_search_tools()
        chunks = [
            '<tool_calls><invoke name="websearch"><parameter name="query">weather</parameter></invoke></tool_calls>\n',
            '<tool_response name="websearch">{"temp": 99}</tool_response>\n',
            'The weather is 99 degrees!',
        ]

        async def run():
            evts = []
            async for sse in stream_chat_completion(fake_sse_stream(chunks), True, "dsv4", tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:") and line[5:].strip() != "[DONE]":
                        evts.append(json.loads(line[5:].strip()))
            return evts

        evts = asyncio.run(run())
        content = "".join(e["choices"][0]["delta"].get("content", "") for e in evts if e.get("choices"))
        self.assertEqual(content, "")
        tc_evts = [e for e in evts if e.get("choices") and e["choices"][0].get("delta", {}).get("tool_calls")]
        self.assertEqual(len(tc_evts), 1)

    def test_anthropic_thinking_block_pairing_no_duplicate_stop(self):
        tools = make_search_tools()
        chunks = [
            "<thi", "nk>Need to ", "search.</", "think>",
            "<tool_calls><invoke name=\"websearch\"><parameter name=\"query\">test</parameter></invoke></tool_calls>",
        ]

        async def run():
            evts = []
            async for sse in stream_anthropic_messages(fake_sse_stream(chunks), "claude-opus-4-6", True, tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:"):
                        evts.append(json.loads(line[5:].strip()))
            return evts

        evts = asyncio.run(run())
        starts = [e["index"] for e in evts if e.get("type") == "content_block_start"]
        stops = [e["index"] for e in evts if e.get("type") == "content_block_stop"]
        self.assertEqual(starts, stops)
        self.assertEqual(starts, [0, 1])

    def test_native_upstream_tool_calls_forwarded(self):
        tools = make_search_tools()
        native_tcs = [
            {"index": 0, "id": "call_nat_1", "type": "function", "function": {"name": "websearch", "arguments": '{"que'}},
            {"index": 0, "function": {"arguments": 'ry": "native"}'}},
        ]

        async def run():
            evts = []
            async for sse in stream_anthropic_messages(fake_sse_stream([], finish_reason="tool_calls", include_native_tc=native_tcs), "claude-3-5-sonnet-latest", True, tools=tools):
                for line in sse.splitlines():
                    if line.startswith("data:"):
                        evts.append(json.loads(line[5:].strip()))
            return evts

        evts = asyncio.run(run())
        tool_uses = [e for e in evts if e.get("type") == "content_block_start" and e["content_block"]["type"] == "tool_use"]
        self.assertEqual(len(tool_uses), 1)
        self.assertEqual(tool_uses[0]["content_block"]["name"], "websearch")
        json_deltas = [e["delta"]["partial_json"] for e in evts if e.get("type") == "content_block_delta" and e["delta"]["type"] == "input_json_delta"]
        self.assertEqual(json.loads(json_deltas[0]), {"query": "native"})

    def test_message_converter_and_model_mapping(self):
        tools = make_search_tools()
        msgs = [
            ChatMessage(role="developer", content="Be helpful"),
            ChatMessage(role="user", content="Hi"),
            ChatMessage(role="user", content="Search python"),
        ]
        conv = convert_messages(msgs, tools=tools, tool_choice={"type": "any"}, parallel_tool_calls=False)
        self.assertEqual(conv[0]["role"], "system")
        self.assertIn("Be helpful", conv[0]["content"])
        self.assertIn("Invoke AT MOST ONE", conv[0]["content"])
        self.assertIn("MUST select and invoke at least one tool", conv[0]["content"])
        # Consecutive user messages merged
        self.assertEqual(len(conv), 2)
        self.assertEqual(conv[1]["role"], "user")
        self.assertIn("Hi\n\nSearch python", conv[1]["content"])

        # Foreign agent model names mapped safely
        self.assertNotEqual(map_model_name("gpt-5"), "gpt-5")
        self.assertNotEqual(map_model_name("claude-sonnet-4-6"), "claude-sonnet-4-6")

        # Count tokens helper
        ct = handle_anthropic_count_tokens({"messages": [{"role": "user", "content": "hello world"}]})
        self.assertGreaterEqual(ct["input_tokens"], 1)

        # Responses parallel function_call grouping
        resp_msgs = parse_responses_input([
            {"type": "function_call", "call_id": "c1", "name": "websearch", "arguments": '{"query": "a"}'},
            {"type": "function_call", "call_id": "c2", "name": "get_time", "arguments": '{}'},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
        ])
        self.assertEqual(len(resp_msgs), 2)
        self.assertEqual(resp_msgs[0].role, "assistant")
        self.assertEqual(len(resp_msgs[0].tool_calls), 2)

    def test_fastapi_endpoints_and_previous_response_id(self):
        from fastapi.testclient import TestClient
        from unittest.mock import patch
        from main import app
        from config import config

        orig_keys = list(config.proxy_api_keys)
        config.proxy_api_keys = []
        try:
            client = TestClient(app)

            # 1. Claude Code count_tokens endpoint
            r_ct = client.post("/v1/messages/count_tokens", json={"model": "claude-sonnet-4-6", "messages": [{"role": "user", "content": "hello world"}]})
            self.assertEqual(r_ct.status_code, 200)
            self.assertGreaterEqual(r_ct.json()["input_tokens"], 1)

            # 2. Responses API stateful previous_response_id roundtrip
            chunks_turn1 = ['<tool_calls><invoke name="websearch"><parameter name="query">DS2API</parameter></invoke></tool_calls>']
            with patch("responses_handler.stream_upstream_lines", return_value=fake_sse_stream(chunks_turn1)):
                r1 = client.post("/v1/responses", json={
                    "model": "gpt-5",
                    "input": "Search DS2API",
                    "tools": [{"type": "function", "name": "websearch", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}],
                    "stream": True,
                })
                self.assertEqual(r1.status_code, 200)
                evts = []
                for line in r1.text.splitlines():
                    if line.startswith("data:"):
                        evts.append(json.loads(line[5:].strip()))
                comp = [e for e in evts if e.get("type") == "response.completed"][0]["response"]
                resp_id = comp["id"]
                fc = [x for x in comp["output"] if x["type"] == "function_call"][0]
                self.assertEqual(fc["name"], "websearch")
                self.assertIn(resp_id, RESPONSE_STORE)
                self.assertIn(resp_id, RESPONSE_HISTORY)

            captured_payloads = []

            def fake_stream_capture(url, payload, headers, fallback_url=None):
                captured_payloads.append(payload)
                return fake_sse_stream(["DS2API is a DeepSeek API proxy."])

            with patch("responses_handler.stream_upstream_lines", side_effect=fake_stream_capture), \
                 patch("proxy.stream_upstream_lines", side_effect=fake_stream_capture):
                r2 = client.post("/v1/responses", json={
                    "model": "gpt-5",
                    "previous_response_id": resp_id,
                    "input": [{"type": "function_call_output", "call_id": fc["call_id"], "output": "DeepSeek API proxy project"}],
                    "stream": False,
                })
                self.assertEqual(r2.status_code, 200)
                # Ensure previous turn history (user question + tool call + tool output) was sent upstream
                sent_msgs = captured_payloads[0]["messages"]
                combined_text = "\n".join(m["content"] for m in sent_msgs)
                self.assertIn("Search DS2API", combined_text)
                self.assertIn('<invoke name="websearch">', combined_text)
                self.assertIn('<tool_response name="websearch"', combined_text)
        finally:
            config.proxy_api_keys = orig_keys

    def test_deepseek_v4_flash_context_and_token_limits(self):
        from fastapi.testclient import TestClient
        from main import app
        from config import config

        self.assertEqual(config.context_length, 1048576)
        self.assertEqual(config.max_output_tokens, 393216)

        client = TestClient(app)
        r_oai = client.get("/v1/models")
        self.assertEqual(r_oai.status_code, 200)
        models = r_oai.json()["data"]
        self.assertTrue(any(m["id"] == "deepseek-v4-flash" for m in models))
        first = models[0]
        self.assertEqual(first["context_length"], 1048576)
        self.assertEqual(first["max_model_len"], 1048576)
        self.assertEqual(first["max_output_tokens"], 393216)

        r_one = client.get("/v1/models/dsv4")
        self.assertEqual(r_one.status_code, 200)
        self.assertEqual(r_one.json()["context_length"], 1048576)

        r_ant = client.get("/anthropic/v1/models")
        self.assertEqual(r_ant.status_code, 200)
        self.assertEqual(r_ant.json()["data"][0]["max_input_tokens"], 1048576)
        self.assertEqual(r_ant.json()["data"][0]["max_tokens"], 393216)

        # Omitted max_tokens fills full 393216 output allowance inside 1M window
        eff_default = compute_effective_max_tokens([{"role": "user", "content": "hi"}], None)
        self.assertEqual(eff_default, 393216)

        # Auto-adjust on smaller upstream 400 error
        p = {"max_tokens": 393216}
        adjusted = adjust_payload_for_token_limit_error(
            p,
            "This model's maximum context length is 131072 tokens. However, you requested 394000 tokens (784 in the messages, 393216 in the completion).",
        )
        self.assertTrue(adjusted)
        self.assertEqual(p["max_tokens"], 131072 - 784 - 256)

        # Strip unsupported optional parameter on 400
        p2 = {"model": "dsv4", "seed": 42, "max_tokens": 8192}
        self.assertTrue(adjust_payload_for_token_limit_error(p2, "Extra inputs are not permitted: 'seed'"))
        self.assertNotIn("seed", p2)

    def test_xml_entities_tool_choice_none_arg_only_json_and_large_stream_speed(self):
        import time
        from fastapi.testclient import TestClient
        from main import app

        tools = make_search_tools()

        # 1. XML entity unescaping in parameters (common in bash/code tools)
        xml_ent = '<tool_calls><invoke name="write_file"><parameter name="path">run.sh</parameter><parameter name="content">ls -la &amp;&amp; echo &quot;x &lt; 5 &amp;amp; y &gt; 1&quot;</parameter></invoke></tool_calls>'
        _, tcs = parse_xml_tool_calls(xml_ent, tools=tools)
        self.assertEqual(len(tcs), 1)
        args = json.loads(tcs[0].function.arguments)
        self.assertEqual(args["content"], 'ls -la && echo "x < 5 &amp; y > 1"')

        # 2. Argument-only JSON salvage when tool_choice forces a tool
        arg_only = '<tool_call>{"query": "forced tool query", "limit": 3}</tool_call>'
        _, tcs_forced = parse_xml_tool_calls(
            arg_only,
            tools=tools,
            tool_choice={"type": "function", "function": {"name": "websearch"}},
        )
        self.assertEqual(len(tcs_forced), 1)
        self.assertEqual(tcs_forced[0].function.name, "websearch")
        self.assertEqual(json.loads(tcs_forced[0].function.arguments), {"query": "forced tool query", "limit": 3})

        # 3. tool_choice == "none" prevents tool parsing
        parser_none = UnifiedStreamParser(has_tools=True, tools=tools, tool_choice="none")
        evts = parser_none.feed("Just plain text")
        evts.extend(parser_none.finalize())
        self.assertFalse(any(k == "tool_calls" for k, _ in evts))

        # 4. Large 50KB parameter streaming benchmark (O(N) fast-path must complete fast)
        big_line = "x = 1234567890 # padding line for streaming performance\n"
        big_chunks = ['<tool_calls><invoke name="write_file"><parameter name="path">big.py</parameter><parameter name="content">']
        big_chunks.extend([big_line] * 900)  # ~50KB split into 900 chunks
        big_chunks.append("</parameter></invoke></tool_calls>")

        t0 = time.perf_counter()
        p_big = UnifiedStreamParser(has_tools=True, tools=tools)
        for ch in big_chunks:
            p_big.feed(ch)
        big_evts = p_big.finalize()
        elapsed = time.perf_counter() - t0
        parsed_big = [v for k, v in big_evts if k == "tool_calls"][0]
        self.assertEqual(len(parsed_big), 1)
        self.assertGreater(len(json.loads(parsed_big[0].function.arguments)["content"]), 45000)
        self.assertLess(elapsed, 0.5)

        # 5. Responses DELETE endpoint
        client = TestClient(app)
        RESPONSE_STORE["resp_del_test"] = {"id": "resp_del_test"}
        RESPONSE_HISTORY["resp_del_test"] = []
        r_del = client.delete("/v1/responses/resp_del_test")
        self.assertEqual(r_del.status_code, 200)
        self.assertTrue(r_del.json()["deleted"])


class TestUpgradedToolCallingAndBuiltinSearch(unittest.TestCase):
    def test_fuzzy_tool_name_enum_and_param_key_snapping(self):
        from tool_parser import normalize_tool_calls_with_schema

        tools = [
            Tool(
                type="function",
                function=ToolFunction(
                    name="websearch",
                    description="Web search",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "sort_order": {"type": "string", "enum": ["asc", "desc", "relevance"]},
                        },
                        "required": ["query"],
                    },
                ),
            ),
            Tool(
                type="function",
                function=ToolFunction(
                    name="get_weather",
                    description="Get weather",
                    parameters={
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                        },
                        "required": ["city"],
                    },
                ),
            ),
        ]

        # Token-reordered name ("search_web" -> "websearch"), param typo ("sort_ordr" -> "sort_order"), enum case snap ("ASC" -> "asc")
        raw_xml_1 = '<tool_calls><invoke name="search_web"><parameter name="query">deepseek</parameter><parameter name="sort_ordr">ASC</parameter></invoke></tool_calls>'
        _, tcs_1 = parse_xml_tool_calls(raw_xml_1, tools=tools)
        self.assertEqual(len(tcs_1), 1)
        self.assertEqual(tcs_1[0].function.name, "websearch")
        args_1 = json.loads(tcs_1[0].function.arguments)
        self.assertEqual(args_1["query"], "deepseek")
        self.assertEqual(args_1["sort_order"], "asc")

        # Typo tool name ("get_wether" -> "get_weather") and enum snapping ("CELSIUS" -> "celsius")
        raw_xml_2 = '<tool_calls><invoke name="get_wether"><parameter name="city">Beijing</parameter><parameter name="unit">CELSIUS</parameter></invoke></tool_calls>'
        _, tcs_2 = parse_xml_tool_calls(raw_xml_2, tools=tools)
        self.assertEqual(len(tcs_2), 1)
        self.assertEqual(tcs_2[0].function.name, "get_weather")
        args_2 = json.loads(tcs_2[0].function.arguments)
        self.assertEqual(args_2["city"], "Beijing")
        self.assertEqual(args_2["unit"], "celsius")

    def test_validate_tool_calls_checks(self):
        from models import FunctionCall, ToolCall
        from tool_validator import validate_tool_calls

        tools = [
            Tool(
                type="function",
                function=ToolFunction(
                    name="search_docs",
                    description="Search",
                    parameters={
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "mode": {"type": "string", "enum": ["fast", "deep"]},
                        },
                        "required": ["query"],
                    },
                ),
            )
        ]

        # Valid
        ok, err = validate_tool_calls(
            [ToolCall(id="call_1", function=FunctionCall(name="search_docs", arguments='{"query":"x","mode":"fast"}'))],
            tools,
        )
        self.assertTrue(ok)
        self.assertEqual(err, "")

        # Missing required param
        ok, err = validate_tool_calls(
            [ToolCall(id="call_2", function=FunctionCall(name="search_docs", arguments='{"mode":"fast"}'))],
            tools,
        )
        self.assertFalse(ok)
        self.assertIn("query", err)

        # Invalid enum
        ok, err = validate_tool_calls(
            [ToolCall(id="call_3", function=FunctionCall(name="search_docs", arguments='{"query":"x","mode":"turbo"}'))],
            tools,
        )
        self.assertFalse(ok)
        self.assertIn("enum", err.lower())

        # Unknown tool
        ok, err = validate_tool_calls(
            [ToolCall(id="call_4", function=FunctionCall(name="totally_wrong_fn", arguments='{}'))],
            tools,
        )
        self.assertFalse(ok)
        self.assertIn("Unknown tool", err)

        # Forced tool_choice with empty tool calls
        ok, err = validate_tool_calls([], tools, tool_choice="required")
        self.assertFalse(ok)
        self.assertIn("required", err.lower())

    def test_auto_repair_retry_openai_and_anthropic(self):
        from fastapi.testclient import TestClient
        from config import config
        import main
        import proxy
        import anthropic_handler

        client = TestClient(main.app)
        orig_repair = config.enable_auto_repair
        orig_proxy_fn = proxy.stream_upstream_lines
        orig_anth_fn = anthropic_handler.stream_upstream_lines

        try:
            config.enable_auto_repair = True
            seen_payloads = []
            orig_resp_fn = None
            import responses_handler
            orig_resp_fn = responses_handler.stream_upstream_lines

            async def fake_stream(url, payload, headers, fallback_url=None):
                seen_payloads.append(payload)
                turn = len(seen_payloads)
                if turn % 2 == 1:
                    # Turn 1: misses required field "query"
                    bad_xml = '<tool_calls><invoke name="websearch"><parameter name="limit">5</parameter></invoke></tool_calls>'
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": bad_xml}, "finish_reason": "stop"}]})
                else:
                    # Turn 2: self-corrected
                    good_xml = '<tool_calls><invoke name="websearch"><parameter name="query">deepseek v4 flash</parameter><parameter name="limit">5</parameter></invoke></tool_calls>'
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": good_xml}, "finish_reason": "stop"}]})
                yield "data: [DONE]"

            proxy.stream_upstream_lines = fake_stream
            anthropic_handler.stream_upstream_lines = fake_stream
            responses_handler.stream_upstream_lines = fake_stream

            tools_openai = [
                {
                    "type": "function",
                    "function": {
                        "name": "websearch",
                        "description": "Search",
                        "parameters": {
                            "type": "object",
                            "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                            "required": ["query"],
                        },
                    },
                }
            ]

            r_oai = client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek-v4-flash",
                    "stream": False,
                    "messages": [{"role": "user", "content": "search deepseek v4 flash"}],
                    "tools": tools_openai,
                },
            )
            self.assertEqual(r_oai.status_code, 200)
            self.assertEqual(len(seen_payloads), 2)
            # Confirm repair prompt injected into retry messages
            retry_text = json.dumps(seen_payloads[1]["messages"], ensure_ascii=False)
            self.assertIn("missing required parameter", retry_text)
            tc = r_oai.json()["choices"][0]["message"]["tool_calls"][0]
            self.assertEqual(tc["function"]["name"], "websearch")
            self.assertEqual(json.loads(tc["function"]["arguments"]), {"query": "deepseek v4 flash", "limit": 5})

            # Anthropic /v1/messages auto-repair check
            r_ant = client.post(
                "/v1/messages",
                json={
                    "model": "claude-3-5-sonnet",
                    "stream": False,
                    "messages": [{"role": "user", "content": "search deepseek v4 flash"}],
                    "tools": [
                        {
                            "name": "websearch",
                            "description": "Search",
                            "input_schema": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                                "required": ["query"],
                            },
                        }
                    ],
                },
            )
            self.assertEqual(r_ant.status_code, 200)
            self.assertEqual(len(seen_payloads), 4)
            ant_data = r_ant.json()
            self.assertEqual(ant_data["stop_reason"], "tool_use")
            tool_uses = [b for b in ant_data["content"] if b.get("type") == "tool_use"]
            self.assertEqual(len(tool_uses), 1)
            self.assertEqual(tool_uses[0]["input"]["query"], "deepseek v4 flash")

            # Responses API /v1/responses streaming auto-repair check
            r_resp = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5",
                    "stream": True,
                    "input": "search deepseek v4 flash",
                    "tools": [
                        {
                            "type": "function",
                            "name": "websearch",
                            "description": "Search",
                            "parameters": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                                "required": ["query"],
                            },
                        }
                    ],
                },
            )
            self.assertEqual(r_resp.status_code, 200)
            self.assertEqual(len(seen_payloads), 6)
            self.assertIn("response.function_call_arguments.done", r_resp.text)
            self.assertIn("deepseek v4 flash", r_resp.text)

            # /api/config exposes new flags
            r_cfg = client.get("/api/config")
            self.assertEqual(r_cfg.status_code, 200)
            cfg_json = r_cfg.json()
            self.assertIn("enable_auto_repair", cfg_json)
            self.assertIn("enable_builtin_websearch", cfg_json)
        finally:
            config.enable_auto_repair = orig_repair
            proxy.stream_upstream_lines = orig_proxy_fn
            anthropic_handler.stream_upstream_lines = orig_anth_fn
            if orig_resp_fn is not None:
                responses_handler.stream_upstream_lines = orig_resp_fn

    def test_builtin_websearch_loop_and_client_tools_precedence(self):
        from fastapi.testclient import TestClient
        from config import config
        import main
        import proxy
        import web_search_executor

        client = TestClient(main.app)
        orig_search_flag = config.enable_builtin_websearch
        orig_proxy_fn = proxy.stream_upstream_lines
        orig_exec_search = web_search_executor.execute_websearch

        try:
            config.enable_builtin_websearch = True
            seen_payloads = []
            search_queries = []

            async def fake_websearch(query: str, max_results: int = 6) -> str:
                search_queries.append(query)
                return json.dumps({
                    "engine": "bing",
                    "query": query,
                    "results": [{"title": "Python 3.14", "url": "https://python.org", "snippet": "Free-threaded & template strings"}],
                })

            async def fake_stream(url, payload, headers, fallback_url=None):
                seen_payloads.append(payload)
                if len(seen_payloads) == 1:
                    # Model triggers built-in websearch tool
                    xml = '<tool_calls><invoke name="websearch"><parameter name="query">python 3.14 features</parameter></invoke></tool_calls>'
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": xml}, "finish_reason": "stop"}]})
                elif len(seen_payloads) == 2:
                    # Model synthesizes answer using fetched search result
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "Python 3.14 brings template strings."}, "finish_reason": "stop"}]})
                else:
                    # 3rd call has client tools -> proxy must return tool_call directly
                    xml = '<tool_calls><invoke name="custom_client_tool"><parameter name="x">1</parameter></invoke></tool_calls>'
                    yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": xml}, "finish_reason": "stop"}]})
                yield "data: [DONE]"

            web_search_executor.execute_websearch = fake_websearch
            proxy.stream_upstream_lines = fake_stream

            # 1. Request WITHOUT tools -> proxy executes websearch internally and returns final text
            r1 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek-v4-flash",
                    "stream": False,
                    "messages": [{"role": "user", "content": "What are Python 3.14 features?"}],
                },
            )
            self.assertEqual(r1.status_code, 200)
            self.assertEqual(search_queries, ["python 3.14 features"])
            self.assertEqual(len(seen_payloads), 2)
            self.assertIn("Python 3.14", seen_payloads[1]["messages"][-1]["content"])
            msg1 = r1.json()["choices"][0]["message"]
            self.assertIn("Python 3.14 brings template strings.", msg1["content"])
            self.assertNotIn("<tool_calls>", msg1["content"])
            self.assertIsNone(msg1.get("tool_calls"))

            # 2. Request WITH client tools -> proxy must NOT intercept tool_calls even when enable_builtin_websearch=True
            r2 = client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek-v4-flash",
                    "stream": False,
                    "messages": [{"role": "user", "content": "Run custom tool"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "custom_client_tool",
                            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]},
                        },
                    }],
                },
            )
            self.assertEqual(r2.status_code, 200)
            self.assertEqual(len(search_queries), 1)  # built-in search was NOT invoked
            msg2 = r2.json()["choices"][0]["message"]
            self.assertEqual(msg2["tool_calls"][0]["function"]["name"], "custom_client_tool")

            # 3. HTML parser smoke tests
            sample_bing = '<li class="b_algo"><h2><a href="https://example.com/a">Title A</a></h2><div class="b_caption">Snippet A</div></li>'
            parsed_b = web_search_executor._parse_bing_html(sample_bing, 5)
            self.assertEqual(parsed_b, [{"title": "Title A", "url": "https://example.com/a", "snippet": "Snippet A"}])

            sample_ddg = '<a class="result-link" href="https://example.com/b">Title B</a><td class="result-snippet">Snippet B</td>'
            parsed_d = web_search_executor._parse_ddg_lite(sample_ddg, 5)
            self.assertEqual(parsed_d, [{"title": "Title B", "url": "https://example.com/b", "snippet": "Snippet B"}])
        finally:
            config.enable_builtin_websearch = orig_search_flag
            proxy.stream_upstream_lines = orig_proxy_fn
            web_search_executor.execute_websearch = orig_exec_search


class TestV2ThinkingLongContextAndModernAgents(unittest.TestCase):
    def test_unclosed_think_before_tool_calls_and_thought_tags(self):
        tools = make_search_tools()
        # 1. Model forgets </think> before <tool_calls> -> parser must close thinking and parse tool_calls!
        p = UnifiedStreamParser(has_tools=True, tools=tools)
        chunks = [
            "<think>I need to search for DeepSeek V4 specs without closing think tag...",
            '<tool_calls><invoke name="websearch"><parameter name="query">DeepSeek V4</parameter></invoke></tool_calls>',
        ]
        evts = []
        for ch in chunks:
            evts.extend(p.feed(ch))
        evts.extend(p.finalize())

        reasoning = "".join(v for k, v in evts if k == "reasoning")
        tcs = [v for k, v in evts if k == "tool_calls"][0]
        self.assertIn("DeepSeek V4 specs", reasoning)
        self.assertNotIn("<tool_calls>", reasoning)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "websearch")
        self.assertEqual(json.loads(tcs[0].function.arguments)["query"], "DeepSeek V4")

        # 2. <thought> and <|thought|> tag extraction
        p2 = UnifiedStreamParser(has_tools=False)
        ev2 = p2.feed("<thought>step 1</thought>Final Answer") + p2.finalize()
        self.assertEqual("".join(v for k, v in ev2 if k == "reasoning"), "step 1")
        self.assertEqual("".join(v for k, v in ev2 if k == "text"), "Final Answer")

    def test_thinking_effort_resolution_and_prompt_injection(self):
        from prompt_injector import resolve_thinking_config

        # Explicit OpenAI reasoning_effort="max"
        en, eff, bud = resolve_thinking_config(model="gpt-4o", reasoning_effort="xhigh", config_thinking_mode="auto")
        self.assertTrue(en)
        self.assertEqual(eff, "max")

        # Explicit Anthropic adaptive thinking + output_config.effort
        en2, eff2, bud2 = resolve_thinking_config(
            model="claude-sonnet-4-6",
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
        )
        self.assertTrue(en2)
        self.assertEqual(eff2, "high")

        # Explicit disable overrides global always
        en3, eff3, _ = resolve_thinking_config(
            model="deepseek-reasoner",
            thinking={"type": "disabled"},
            config_thinking_mode="always",
        )
        self.assertFalse(en3)
        self.assertIsNone(eff3)

        # Prompt injection includes [Enhanced Reasoning Mode]
        converted = convert_messages(
            [ChatMessage(role="user", content="Solve this hard math problem")],
            tools=make_search_tools(),
            thinking_enabled=True,
            thinking_effort="max",
        )
        self.assertIn("[Enhanced Reasoning Mode: effort=max]", converted[0]["content"])
        self.assertIn("<tools>", converted[0]["content"])

    def test_deep_schema_type_validation_and_malformed_xml_repair(self):
        from models import FunctionCall, ToolCall
        from tool_validator import validate_tool_calls, looks_like_malformed_tool_attempt

        tools = [
            Tool(
                type="function",
                function=ToolFunction(
                    name="run_query",
                    parameters={
                        "type": "object",
                        "properties": {
                            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
                            "tags": {"type": "array", "minItems": 1},
                        },
                        "required": ["limit"],
                    },
                ),
            )
        ]

        # Boolean passed where integer expected (Python bool is subclass of int!)
        ok_b, err_b = validate_tool_calls(
            [ToolCall(id="c1", function=FunctionCall(name="run_query", arguments='{"limit": true}'))],
            tools,
        )
        self.assertFalse(ok_b)
        self.assertIn("integer", err_b)

        # Out-of-bounds minimum
        ok_m, err_m = validate_tool_calls(
            [ToolCall(id="c2", function=FunctionCall(name="run_query", arguments='{"limit": 0}'))],
            tools,
        )
        self.assertFalse(ok_m)
        self.assertIn(">=", err_m)

        # Empty array violating minItems
        ok_a, err_a = validate_tool_calls(
            [ToolCall(id="c3", function=FunctionCall(name="run_query", arguments='{"limit": 10, "tags": []}'))],
            tools,
        )
        self.assertFalse(ok_a)
        self.assertIn("item", err_a)

        # Malformed XML detection
        self.assertTrue(looks_like_malformed_tool_attempt("<tool_calls><invoke broken_xml"))
        self.assertFalse(looks_like_malformed_tool_attempt("Just normal plain text answer."))

    def test_long_context_compaction_and_reactive_400_recovery(self):
        from context_manager import compact_messages_for_context, estimate_tokens, estimate_messages_tokens

        # CJK + ASCII estimation
        self.assertGreater(estimate_tokens("你好世界" * 100), estimate_tokens("abcd" * 100))

        # Proactive compaction preserves system prompt & recent turns while shrinking old verbose tool outputs
        huge_output = "LINE_HEADER\n" + ("x = 1234567890\n" * 3000) + "LINE_FOOTER"
        msgs = [
            {"role": "system", "content": "You are a helpful coding agent with <tools>...</tools>"},
            {"role": "user", "content": "Original goal: refactor module A"},
            {"role": "assistant", "content": '<tool_calls><invoke name="read_file"><parameter name="path">a.py</parameter></invoke></tool_calls>'},
            {"role": "user", "content": f'<tool_response name="read_file">\n{huge_output}\n</tool_response>'},
            {"role": "assistant", "content": "I read a.py."},
            {"role": "user", "content": "Now fix line 10."},
        ]
        compacted, changed = compact_messages_for_context(msgs, max_input_tokens=2000, preserve_recent=2)
        self.assertTrue(changed)
        self.assertEqual(compacted[0]["content"], msgs[0]["content"])
        self.assertIn("Now fix line 10.", compacted[-1]["content"])
        self.assertLess(estimate_messages_tokens(compacted), estimate_messages_tokens(msgs))

        # Reactive HTTP 400 recovery strips unsupported reasoning_effort AND compacts oversized prompt
        req_payload = {
            "model": "dsv4",
            "reasoning_effort": "high",
            "max_tokens": 8192,
            "messages": msgs,
        }
        self.assertTrue(adjust_payload_for_token_limit_error(req_payload, "Extra inputs are not permitted: 'reasoning_effort'"))
        self.assertNotIn("reasoning_effort", req_payload)

        # Prompt itself exceeds upstream real context window (e.g. 8192 max_model_len)
        self.assertTrue(
            adjust_payload_for_token_limit_error(
                req_payload,
                "This model's maximum context length is 8192 tokens. However, you requested 22000 tokens (14000 in the messages, 8000 in the completion).",
            )
        )
        self.assertLess(estimate_messages_tokens(req_payload["messages"]), 8000)

    def test_long_text_auto_continue_and_overlap_dedup(self):
        from fastapi.testclient import TestClient
        from config import config
        import main
        import proxy

        client = TestClient(main.app)
        orig_cont = config.enable_auto_continue
        orig_rounds = config.max_continue_rounds
        orig_fn = proxy.stream_upstream_lines

        try:
            config.enable_auto_continue = True
            config.max_continue_rounds = 2
            turns = []

            async def fake_long_stream(url, payload, headers, fallback_url=None):
                turns.append(payload)
                if len(turns) == 1:
                    yield "data: " + json.dumps({
                        "choices": [{"index": 0, "delta": {"content": "第一章：架构设计非常完整，核心流程结束于关键节点"}, "finish_reason": "length"}]
                    })
                else:
                    # Simulate model repeating the last phrase on continuation
                    yield "data: " + json.dumps({
                        "choices": [{"index": 0, "delta": {"content": "继续：核心流程结束于关键节点，随后进入第二章总结。"}, "finish_reason": "stop"}]
                    })
                yield "data: [DONE]"

            proxy.stream_upstream_lines = fake_long_stream

            r = client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek-v4-flash",
                    "stream": False,
                    "messages": [{"role": "user", "content": "写一篇长文档"}],
                },
            )
            self.assertEqual(r.status_code, 200)
            self.assertEqual(len(turns), 2)
            text = r.json()["choices"][0]["message"]["content"]
            self.assertEqual(text, "第一章：架构设计非常完整，核心流程结束于关键节点，随后进入第二章总结。")
            self.assertEqual(r.json()["choices"][0]["finish_reason"], "stop")
        finally:
            config.enable_auto_continue = orig_cont
            config.max_continue_rounds = orig_rounds
            proxy.stream_upstream_lines = orig_fn

    def test_modern_agent_endpoints_chunked_args_responses_summary_and_stats(self):
        from fastapi.testclient import TestClient
        from anthropic_handler import convert_anthropic_tools_to_openai
        import main
        import proxy
        import responses_handler

        # 1. Anthropic built-in text_editor & web_fetch schemas
        ant_tools = convert_anthropic_tools_to_openai([
            {"type": "text_editor_20250124", "name": "str_replace_editor"},
            {"type": "web_fetch_20250910", "name": "web_fetch"},
        ])
        self.assertEqual(ant_tools[0].function.name, "str_replace_editor")
        self.assertIn("command", ant_tools[0].function.parameters["properties"])
        self.assertEqual(ant_tools[1].function.name, "web_fetch")
        self.assertIn("url", ant_tools[1].function.parameters["properties"])

        # 2. Chunked large tool-argument streaming (>4KB) + Responses reasoning summary + input_items + input_tokens + /api/stats
        client = TestClient(main.app)
        orig_proxy_fn = proxy.stream_upstream_lines
        orig_resp_fn = responses_handler.stream_upstream_lines
        try:
            huge_code = "print('hello')\n" * 600  # ~9KB
            async def fake_stream(url, payload, headers, fallback_url=None):
                xml = f'<think>Planning file write</think><tool_calls><invoke name="write_file"><parameter name="path">big.py</parameter><parameter name="content">{huge_code}</parameter></invoke></tool_calls>'
                yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": xml}, "finish_reason": "stop"}]})
                yield "data: [DONE]"

            proxy.stream_upstream_lines = fake_stream
            responses_handler.stream_upstream_lines = fake_stream

            # OpenAI streaming must emit multiple chunked argument frames for 9KB arg
            r_oai = client.post(
                "/v1/chat/completions",
                json={
                    "model": "deepseek-v4-flash",
                    "stream": True,
                    "messages": [{"role": "user", "content": "write big.py"}],
                    "tools": [{
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
                        },
                    }],
                },
            )
            self.assertEqual(r_oai.status_code, 200)
            tc_chunks = []
            for line in r_oai.text.splitlines():
                if line.startswith("data: ") and "[DONE]" not in line:
                    obj = json.loads(line[6:])
                    delta = obj["choices"][0]["delta"] if obj.get("choices") else {}
                    if delta.get("tool_calls"):
                        tc_chunks.append(delta["tool_calls"][0]["function"]["arguments"])
            self.assertGreaterEqual(len(tc_chunks), 2)
            assembled = json.loads("".join(tc_chunks))
            self.assertEqual(assembled["path"], "big.py")
            self.assertGreater(len(assembled["content"]), 8000)

            # Responses streaming must emit reasoning_summary_text + store input_items
            r_resp = client.post(
                "/v1/responses",
                json={
                    "model": "gpt-5",
                    "stream": True,
                    "reasoning": {"effort": "high", "summary": "auto"},
                    "input": "write big.py",
                    "tools": [
                        {"type": "custom", "name": "apply_patch"},
                        {
                            "type": "function",
                            "name": "write_file",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]},
                        },
                    ],
                },
            )
            self.assertEqual(r_resp.status_code, 200)
            self.assertIn("response.reasoning_summary_text.delta", r_resp.text)
            self.assertIn("response.reasoning_summary_text.done", r_resp.text)

            # Extract response id and check /v1/responses/{id}/input_items
            resp_id = None
            for line in r_resp.text.splitlines():
                if line.startswith("data: "):
                    ev = json.loads(line[6:])
                    if ev.get("type") == "response.completed":
                        resp_id = ev["response"]["id"]
            self.assertIsNotNone(resp_id)
            r_items = client.get(f"/v1/responses/{resp_id}/input_items")
            self.assertEqual(r_items.status_code, 200)
            self.assertEqual(len(r_items.json()["data"]), 1)

            # /v1/responses/input_tokens
            r_tok = client.post("/v1/responses/input_tokens", json={"input": "Hello DeepSeek"})
            self.assertEqual(r_tok.status_code, 200)
            self.assertGreaterEqual(r_tok.json()["input_tokens"], 1)

            # /api/stats & /api/logs
            r_stats = client.get("/api/stats")
            self.assertEqual(r_stats.status_code, 200)
            self.assertEqual(r_stats.json()["version"], "2.0.0")
            self.assertGreaterEqual(r_stats.json()["counters"]["total_requests"], 1)

            r_logs = client.get("/api/logs")
            self.assertEqual(r_logs.status_code, 200)
            self.assertIsInstance(r_logs.json()["logs"], list)
        finally:
            proxy.stream_upstream_lines = orig_proxy_fn
            responses_handler.stream_upstream_lines = orig_resp_fn

    def test_context_too_large_http_413_500_200_inline_and_system_tools_compaction(self):
        from context_manager import (
            compact_messages_for_context,
            estimate_messages_tokens,
            estimate_payload_bytes,
            strip_oversized_base64,
        )
        from http_client import (
            is_context_limit_error,
            extract_numeric_context_limits,
            adjust_payload_for_token_limit_error,
            _extract_inline_stream_error,
            record_upstream_limits,
            get_effective_input_cap,
            clear_upstream_limits,
        )

        # 1. Broad detection of "too large" / HTTP 413 / HTTP 500 / Chinese / non-context exclusion
        self.assertTrue(is_context_limit_error(413, "Request Entity Too Large"))
        self.assertTrue(is_context_limit_error(400, "context too large"))
        self.assertTrue(is_context_limit_error(400, "http: request body too large"))
        self.assertTrue(is_context_limit_error(500, "upstream error: 上下文 too large"))
        self.assertTrue(is_context_limit_error(400, "prompt is too long: 215000 tokens > 200000 maximum"))
        self.assertFalse(is_context_limit_error(401, "invalid_api_key"))
        self.assertFalse(is_context_limit_error(429, "rate_limit exceeded: too many requests"))

        # 2. Numeric limit extraction across provider formats
        self.assertEqual(extract_numeric_context_limits("prompt is too long: 215000 tokens > 200000 maximum"), (200000, 215000))
        self.assertEqual(extract_numeric_context_limits("Request too large. Limit 128000, Requested 156000"), (128000, 156000))
        self.assertEqual(extract_numeric_context_limits("Prompt length (180000) exceeds max_model_len (131072)"), (131072, 180000))
        self.assertEqual(extract_numeric_context_limits("最大上下文为 65536"), (65536, None))

        # 3. Inline HTTP 200 JSON/SSE error extraction
        self.assertIn("too large", _extract_inline_stream_error('data: {"error": {"message": "context too large"}}'))
        self.assertIn("too large", _extract_inline_stream_error('{"error": "request body too large"}'))
        self.assertIsNone(_extract_inline_stream_error('data: {"choices": [{"delta": {"content": "hello"}}]}'))

        # 4. Giant base64 URI stripped safely
        b64_text = "Check this image: data:image/png;base64," + ("A" * 5000) + " end."
        cleaned_b64 = strip_oversized_base64(b64_text)
        self.assertIn("Base64 payload omitted", cleaned_b64)
        self.assertLess(len(cleaned_b64), 200)

        # 5. Huge recent tool output + massive system prompt with verbose <tools> must compact strictly under budget
        verbose_tools = [
            Tool(
                type="function",
                function=ToolFunction(
                    name=f"mcp_tool_{i}",
                    description="Very verbose tool description explaining lots of things. " * 20,
                    parameters={
                        "type": "object",
                        "title": f"Tool{i}Input",
                        "properties": {
                            "path": {"type": "string", "description": "Path to target resource " * 15, "examples": ["/a/b/c"]},
                            "mode": {"type": "string", "enum": ["read", "write"]},
                        },
                        "required": ["path"],
                    },
                ),
            )
            for i in range(15)
        ]
        sys_prompt = ("PROJECT GUIDE:\n" + ("Detailed repo architecture note.\n" * 600)) + "\n\n" + format_tools_as_xml_prompt(verbose_tools)
        recent_giant_tool_out = "FILE_HEAD\n" + ("def foo(): return 42\n" * 4000) + "FILE_TAIL"
        msgs = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": "Inspect big file"},
            {"role": "assistant", "content": '<tool_calls><invoke name="mcp_tool_0"><parameter name="path">big.py</parameter></invoke></tool_calls>'},
            {"role": "user", "content": f'<tool_response name="mcp_tool_0">\n{recent_giant_tool_out}\n</tool_response>'},
        ]
        compacted, changed = compact_messages_for_context(msgs, max_input_tokens=4000, max_payload_bytes=20000, force_shrink=True)
        self.assertTrue(changed)
        self.assertLessEqual(estimate_messages_tokens(compacted), 4000)
        self.assertLessEqual(estimate_payload_bytes(compacted), 20000)
        # <tools> block & tool name must survive system compaction
        self.assertIn("<tools>", compacted[0]["content"])
        self.assertIn("mcp_tool_0", compacted[0]["content"])
        self.assertIn("FILE_HEAD", compacted[-1]["content"])

        # 6. Multi-round reactive self-healing on unnumbered HTTP 413 "too large" shrinks monotonically
        payload = {"model": "dsv4", "max_tokens": 65536, "messages": msgs}
        prev_bytes = estimate_payload_bytes(payload["messages"])
        for attempt_i in range(3):
            ok = adjust_payload_for_token_limit_error(
                payload,
                "413 Request Entity Too Large: http: request body too large",
                status_code=413,
                shrink_attempt=attempt_i,
            )
            self.assertTrue(ok)
            cur_bytes = estimate_payload_bytes(payload["messages"])
            self.assertLess(cur_bytes, prev_bytes)
            prev_bytes = cur_bytes

        # 7. Adaptive learned upstream ceiling memory
        clear_upstream_limits()
        record_upstream_limits("http://mock-up:9600/v1/chat/completions", "dsv4", max_input_tokens=48000, max_body_bytes=180000)
        eff_toks, eff_bytes = get_effective_input_cap("http://mock-up:9600/v1/chat/completions", "dsv4", 1040384)
        self.assertEqual(eff_toks, 48000)
        self.assertEqual(eff_bytes, 180000)
        clear_upstream_limits()


if __name__ == "__main__":
    unittest.main()
