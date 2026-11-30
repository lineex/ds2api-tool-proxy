import asyncio
import json
import httpx
from models import ChatCompletionRequest, ChatMessage, Tool, ToolFunction
from proxy import handle_chat_completion
from anthropic_handler import handle_anthropic_messages
from responses_handler import handle_responses_create

async def main():
    print("==================================================")
    print("LIVE INTEGRATION TEST WITH DEEPSEEK UPSTREAM (dsv4)")
    print("==================================================")

    weather_tool = Tool(
        type="function",
        function=ToolFunction(
            name="get_current_weather",
            description="获取指定城市的实时天气预报",
            parameters={
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名称，例如北京、上海"
                    }
                },
                "required": ["city"]
            }
        )
    )

    # 1. Test OpenAI Chat Completions (Tool Call)
    print("\n[Test 1] Testing OpenAI Chat Completions (Non-stream tool calling)...")
    req1 = ChatCompletionRequest(
        model="dsv4",
        messages=[
            ChatMessage(role="user", content="请调用工具查询北京当前的天气")
        ],
        tools=[weather_tool],
        stream=False
    )
    res1 = await handle_chat_completion(req1)
    msg1 = res1["choices"][0]["message"]
    print("Response message content:", msg1.get("content"))
    print("Tool calls:", msg1.get("tool_calls"))
    print("Finish reason:", res1["choices"][0].get("finish_reason"))
    assert msg1.get("tool_calls"), "Expected tool_calls to be parsed!"
    assert res1["choices"][0].get("finish_reason") == "tool_calls", "Expected finish_reason == 'tool_calls'"
    tc = msg1["tool_calls"][0]
    print(">>> Test 1 SUCCESS! Tool name:", tc["function"]["name"], "Arguments:", tc["function"]["arguments"])

    # 2. Test Multi-turn Dialog (Returning tool result back to model)
    print("\n[Test 2] Testing OpenAI Chat Completions (Multi-turn Tool Loop)...")
    req2 = ChatCompletionRequest(
        model="dsv4",
        messages=[
            ChatMessage(role="user", content="请调用工具查询北京当前的天气"),
            ChatMessage(role="assistant", content=None, tool_calls=[tc]),
            ChatMessage(role="tool", tool_call_id=tc["id"], content='{"temperature": "24°C", "condition": "晴朗舒适", "humidity": "45%"}')
        ],
        tools=[weather_tool],
        stream=False
    )
    res2 = await handle_chat_completion(req2)
    msg2 = res2["choices"][0]["message"]
    print("Assistant reply after tool result:\n", msg2.get("content"))
    assert msg2.get("content"), "Expected final assistant response text"
    print(">>> Test 2 SUCCESS!")

    # 3. Test OpenAI Chat Completions (Streaming)
    print("\n[Test 3] Testing OpenAI Chat Completions (Streaming tool calling)...")
    req3 = ChatCompletionRequest(
        model="dsv4",
        messages=[
            ChatMessage(role="user", content="请查询上海的天气")
        ],
        tools=[weather_tool],
        stream=True
    )
    stream_gen = await handle_chat_completion(req3)
    stream_tool_calls = []
    async for line in stream_gen:
        if line.startswith("data: "):
            payload = line[6:].strip()
            if payload != "[DONE]":
                c = json.loads(payload)
                delta = c["choices"][0].get("delta", {})
                if "tool_calls" in delta and delta["tool_calls"]:
                    stream_tool_calls.extend(delta["tool_calls"])
                    # Check index exists!
                    for item in delta["tool_calls"]:
                        assert "index" in item, "Missing index in delta.tool_calls!"
    print(f"Parsed {len(stream_tool_calls)} tool call(s) from stream. First call index:", stream_tool_calls[0].get("index"))
    print(">>> Test 3 SUCCESS!")

    # 4. Test Anthropic Claude Protocol
    print("\n[Test 4] Testing Anthropic Claude Protocol (/v1/messages)...")
    anthropic_req = {
        "model": "claude-3-5-sonnet-latest",
        "messages": [
            {"role": "user", "content": "请调用工具获取广州的天气"}
        ],
        "tools": [
            {
                "name": "get_current_weather",
                "description": "获取指定城市的实时天气预报",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "城市名称"}
                    },
                    "required": ["city"]
                }
            }
        ],
        "stream": False
    }
    anthropic_res = await handle_anthropic_messages(anthropic_req)
    print("Anthropic response stop_reason:", anthropic_res.get("stop_reason"))
    print("Anthropic content blocks:", anthropic_res.get("content"))
    assert anthropic_res.get("stop_reason") == "tool_use", "Expected stop_reason == 'tool_use'"
    has_tool_use = any(b.get("type") == "tool_use" for b in anthropic_res.get("content", []))
    assert has_tool_use, "Expected tool_use block in Anthropic content"
    print(">>> Test 4 SUCCESS!")

    # 5. Test OpenAI Responses API Protocol
    print("\n[Test 5] Testing OpenAI Responses API Protocol (/v1/responses)...")
    responses_req = {
        "model": "dsv4",
        "input": "请帮我查一下深圳现在的天气",
        "tools": [
            {
                "type": "function",
                "name": "get_current_weather",
                "description": "获取指定城市的实时天气预报",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"}
                    },
                    "required": ["city"]
                }
            }
        ],
        "stream": False
    }
    responses_res = await handle_responses_create(responses_req)
    print("Responses API status:", responses_res.get("status"))
    print("Responses API output items:", responses_res.get("output"))
    assert responses_res.get("status") == "completed"
    has_fc = any(item.get("type") == "function_call" for item in responses_res.get("output", []))
    assert has_fc, "Expected function_call in Responses API output"
    print(">>> Test 5 SUCCESS!")

    print("\n==================================================")
    print("ALL 5 LIVE INTEGRATION TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    asyncio.run(main())

