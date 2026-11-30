import unittest
import json
import asyncio
from models import ChatMessage, Tool, ToolFunction, ToolCall, FunctionCall, ChatCompletionRequest
from tool_parser import parse_xml_tool_calls, extract_reasoning_and_content, parse_parameter_value
from message_converter import convert_messages, serialize_param_value
from responses_handler import parse_responses_input
from anthropic_handler import convert_anthropic_tools_to_openai, convert_anthropic_messages

class TestToolParser(unittest.TestCase):
    def test_basic_xml(self):
        text = '''Here is the weather:
<tool_calls>
<invoke name="get_weather">
<parameter name="city">Beijing</parameter>
</invoke>
</tool_calls>'''
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "get_weather")
        args = json.loads(tcs[0].function.arguments)
        self.assertEqual(args["city"], "Beijing")
        self.assertIn("Here is the weather:", clean)
        self.assertNotIn("<tool_calls>", clean)

    def test_types_in_xml_parameters(self):
        text = '''<tool_calls>
<invoke name="calculate">
<parameter name="a">10</parameter>
<parameter name="b">-3.5</parameter>
<parameter name="flag">true</parameter>
<parameter name="options">{"detailed": true, "tags": [1, 2]}</parameter>
</invoke>
</tool_calls>'''
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(len(tcs), 1)
        args = json.loads(tcs[0].function.arguments)
        self.assertEqual(args["a"], 10)
        self.assertEqual(args["b"], -3.5)
        self.assertEqual(args["flag"], True)
        self.assertEqual(args["options"], {"detailed": True, "tags": [1, 2]})

    def test_multiple_invokes(self):
        text = '''<tool_calls>
<invoke name="get_weather">
<parameter name="city">Beijing</parameter>
</invoke>
<invoke name="get_weather">
<parameter name="city">Shanghai</parameter>
</invoke>
</tool_calls>'''
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(len(tcs), 2)
        self.assertEqual(tcs[0].function.name, "get_weather")
        self.assertEqual(tcs[1].function.name, "get_weather")
        self.assertEqual(json.loads(tcs[0].function.arguments)["city"], "Beijing")
        self.assertEqual(json.loads(tcs[1].function.arguments)["city"], "Shanghai")

    def test_json_in_tool_call_tag(self):
        text = '''<tool_call>
{"name": "search_db", "arguments": {"query": "deepseek", "nested": {"top_k": 5}}}
</tool_call>'''
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "search_db")
        args = json.loads(tcs[0].function.arguments)
        self.assertEqual(args["query"], "deepseek")
        self.assertEqual(args["nested"]["top_k"], 5)

    def test_deepseek_native_format(self):
        text = '''<｜tool calls begin｜><｜tool call begin｜>function<｜tool sep｜>get_stock\n```json\n{"ticker": "NVDA"}\n```<｜tool call end｜><｜tool calls end｜>'''
        clean, tcs = parse_xml_tool_calls(text)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "get_stock")
        args = json.loads(tcs[0].function.arguments)
        self.assertEqual(args["ticker"], "NVDA")

    def test_thinking_with_tool_call(self):
        text = '''<think>
User wants Beijing weather. I will invoke get_weather.
</think>
<tool_calls>
<invoke name="get_weather">
<parameter name="city">Beijing</parameter>
</invoke>
</tool_calls>'''
        reasoning, remaining = extract_reasoning_and_content(text)
        self.assertEqual(reasoning, "User wants Beijing weather. I will invoke get_weather.")
        clean, tcs = parse_xml_tool_calls(remaining)
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0].function.name, "get_weather")

class TestMessageConverter(unittest.TestCase):
    def test_multi_turn_tool_conversion(self):
        tools = [Tool(type="function", function=ToolFunction(name="get_weather", description="weather", parameters={"type": "object", "properties": {"city": {"type": "string"}}}))]
        messages = [
            ChatMessage(role="user", content="Weather in Beijing?"),
            ChatMessage(role="assistant", content=None, tool_calls=[
                ToolCall(id="call_1", type="function", function=FunctionCall(name="get_weather", arguments='{"city": "Beijing", "detailed": true}'))
            ]),
            ChatMessage(role="tool", tool_call_id="call_1", content='{"temp": 25, "condition": "Sunny"}'),
        ]
        converted = convert_messages(messages, tools=tools)
        self.assertEqual(converted[0]["role"], "system")
        self.assertIn("get_weather", converted[0]["content"])
        self.assertEqual(converted[2]["role"], "assistant")
        self.assertIn('<invoke name="get_weather">', converted[2]["content"])
        self.assertIn('<parameter name="city">Beijing</parameter>', converted[2]["content"])
        self.assertIn('<parameter name="detailed">true</parameter>', converted[2]["content"])
        self.assertEqual(converted[3]["role"], "user")
        self.assertIn('name="get_weather"', converted[3]["content"])

    def test_consecutive_tools_merged(self):
        tools = [Tool(type="function", function=ToolFunction(name="tool_a")), Tool(type="function", function=ToolFunction(name="tool_b"))]
        messages = [
            ChatMessage(role="user", content="Execute both"),
            ChatMessage(role="assistant", content=None, tool_calls=[
                ToolCall(id="call_a", type="function", function=FunctionCall(name="tool_a", arguments='{}')),
                ToolCall(id="call_b", type="function", function=FunctionCall(name="tool_b", arguments='{}')),
            ]),
            ChatMessage(role="tool", tool_call_id="call_a", content="result_a"),
            ChatMessage(role="tool", tool_call_id="call_b", content="result_b"),
        ]
        converted = convert_messages(messages, tools=tools)
        # Verify that the two tool results were merged into a single user message:
        # system (0), user (1), assistant (2), user (3)
        self.assertEqual(len(converted), 4)
        self.assertEqual(converted[3]["role"], "user")
        self.assertIn('tool_a', converted[3]["content"])
        self.assertIn('tool_b', converted[3]["content"])
        self.assertIn('result_a', converted[3]["content"])
        self.assertIn('result_b', converted[3]["content"])

class TestResponsesHandler(unittest.TestCase):
    def test_parse_responses_input_with_function_output(self):
        input_data = [
            {"type": "message", "role": "user", "content": "What is the price of BTC?"},
            {"type": "function_call", "call_id": "call_99", "name": "get_crypto_price", "arguments": '{"symbol": "BTC"}'},
            {"type": "function_call_output", "call_id": "call_99", "output": '{"price": 95000}'}
        ]
        msgs = parse_responses_input(input_data, instructions="You are financial assistant")
        self.assertEqual(len(msgs), 4)
        self.assertEqual(msgs[0].role, "system")
        self.assertEqual(msgs[0].content, "You are financial assistant")
        self.assertEqual(msgs[1].role, "user")
        self.assertEqual(msgs[1].content, "What is the price of BTC?")
        self.assertEqual(msgs[2].role, "assistant")
        self.assertEqual(msgs[2].tool_calls[0].function.name, "get_crypto_price")
        self.assertEqual(msgs[3].role, "tool")
        self.assertEqual(msgs[3].tool_call_id, "call_99")
        self.assertIn("95000", msgs[3].content)

class TestAnthropicHandler(unittest.TestCase):
    def test_convert_anthropic_messages_roundtrip(self):
        anthropic_tools = [
            {"name": "fetch_data", "description": "Fetch data", "input_schema": {"type": "object", "properties": {"id": {"type": "integer"}}}}
        ]
        openai_tools = convert_anthropic_tools_to_openai(anthropic_tools)
        self.assertEqual(len(openai_tools), 1)
        self.assertEqual(openai_tools[0].function.name, "fetch_data")

        anthropic_msgs = [
            {"role": "user", "content": "Fetch record 123"},
            {"role": "assistant", "content": [
                {"type": "text", "text": "Fetching record"},
                {"type": "tool_use", "id": "toolu_01", "name": "fetch_data", "input": {"id": 123}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "toolu_01", "content": "Record 123: Active"}
            ]}
        ]
        converted, tool_map = convert_anthropic_messages(anthropic_msgs, system="System info")
        self.assertEqual(len(converted), 4) # system, user, assistant, user
        self.assertEqual(converted[0]["role"], "system")
        self.assertEqual(converted[1]["role"], "user")
        self.assertEqual(converted[2]["role"], "assistant")
        self.assertIn('<invoke name="fetch_data">', converted[2]["content"])
        self.assertIn('<parameter name="id">123</parameter>', converted[2]["content"])
        self.assertEqual(converted[3]["role"], "user")
        self.assertIn('<tool_response name="fetch_data"', converted[3]["content"])

if __name__ == "__main__":
    unittest.main()
