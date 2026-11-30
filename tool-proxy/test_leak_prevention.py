import unittest
import asyncio
from tool_parser import parse_xml_tool_calls, strip_all_tool_tags
from responses_handler import stream_responses_create
from models import ChatCompletionRequest, ChatMessage, Tool, ToolFunction
import json

class TestLeakPrevention(unittest.TestCase):
    def test_empty_tool_tags_stripping(self):
        text = "<tool_calls></tool_calls>你好，我是DeepSeek模型。"
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(tcs, [])
        self.assertEqual(clean, "你好，我是DeepSeek模型。")

    def test_empty_tool_tags_with_newlines(self):
        text = "<tool_calls>\n\n</tool_calls>\n今天天气真好。"
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(tcs, [])
        self.assertEqual(clean, "今天天气真好。")

    def test_pre_tool_text_and_invoke(self):
        text = '好的，我来查一下今天的日期。\n\n<tool_calls>\n<invoke name="get_current_date">\n<parameter name="timezone">Asia/Shanghai</parameter>\n</invoke>\n</tool_calls>'
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "get_current_date")
        self.assertEqual(clean, "好的，我来查一下今天的日期。")

    def test_strip_stray_tags(self):
        self.assertEqual(strip_all_tool_tags("</tool_calls>"), "")
        self.assertEqual(strip_all_tool_tags("<tool_calls>"), "")
        self.assertEqual(strip_all_tool_tags("tool_calls>"), "")
        self.assertEqual(strip_all_tool_tags("</"), "")
        self.assertEqual(strip_all_tool_tags("<invoke name='foo'></invoke>"), "")

    def test_responses_streaming_no_leaks(self):
        async def fake_upstream():
            chunks = [
                '好的', '，我来', '帮您', '查询', '今天的', '日期。\n\n',
                '<tool_calls>\n',
                '<invoke name="get_current_date">\n',
                '<parameter name="timezone">Asia/Shanghai</parameter>\n',
                '</invoke>\n',
                '</tool_calls>'
            ]
            for c in chunks:
                data = {"choices": [{"delta": {"content": c}}]}
                yield f"data: {json.dumps(data)}\n\n"
            yield "data: [DONE]\n\n"

        req = ChatCompletionRequest(
            model="dsv4",
            messages=[ChatMessage(role="user", content="今日日期")],
            tools=[Tool(type="function", function=ToolFunction(name="get_current_date", description="date", parameters={}))]
        )

        async def run_test():
            events = []
            async for sse in stream_responses_create(fake_upstream(), req, "dsv4"):
                for line in sse.splitlines():
                    if line.startswith("data:"):
                        events.append(json.loads(line[5:].strip()))
            return events

        events = asyncio.run(run_test())
        
        # Verify that NO delta contains <tool_calls>
        for evt in events:
            if evt.get("type") == "response.output_text.delta":
                delta = evt.get("delta", "")
                self.assertNotIn("<tool_calls", delta)
                self.assertNotIn("tool_calls>", delta)
                self.assertNotIn("<invoke", delta)
                self.assertNotIn("invoke>", delta)
                self.assertNotIn("<parameter", delta)

        # Verify completed output
        completed_evt = [e for e in events if e.get("type") == "response.completed"][0]
        output = completed_evt["response"]["output"]
        self.assertTrue(any(item.get("type") == "function_call" for item in output))
        fc = [item for item in output if item.get("type") == "function_call"][0]
        self.assertEqual(fc["name"], "get_current_date")
        self.assertTrue(fc["id"].startswith("fc_"))

if __name__ == "__main__":
    unittest.main()

