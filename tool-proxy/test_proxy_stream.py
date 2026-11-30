import asyncio
from proxy import stream_chat_completion

async def fake_lines():
    yield 'data: {"id":"chatcmpl-b9c7fe651059674d","object":"chat.completion.chunk","created":1793551921,"model":"dsv4","choices":[{"index":0,"delta":{"role":"assistant","content":"","reasoning_content":null},"logprobs":null,"finish_reason":null}],"prompt_token_ids":null}'
    yield 'data: {"id":"chatcmpl-b9c7fe651059674d","object":"chat.completion.chunk","created":1793551921,"model":"dsv4","choices":[{"index":0,"delta":{"content":"1","reasoning_content":null},"logprobs":null,"finish_reason":null,"token_ids":null}]}'
    yield 'data: {"id":"chatcmpl-b9c7fe651059674d","object":"chat.completion.chunk","created":1793551921,"model":"dsv4","choices":[{"index":0,"delta":{"content":"+1","reasoning_content":null},"logprobs":null,"finish_reason":null,"token_ids":null}]}'
    yield 'data: {"id":"chatcmpl-b9c7fe651059674d","object":"chat.completion.chunk","created":1793551921,"model":"dsv4","choices":[{"index":0,"delta":{"content":"等于2","reasoning_content":null},"logprobs":null,"finish_reason":null,"token_ids":null}]}'
    yield 'data: {"id":"chatcmpl-b9c7fe651059674d","object":"chat.completion.chunk","created":1793551921,"model":"dsv4","choices":[{"index":0,"delta":{"content":"。","reasoning_content":null},"logprobs":null,"finish_reason":"stop","stop_reason":null,"token_ids":null}]}'
    yield 'data: [DONE]'

async def run():
    async for chunk in stream_chat_completion(fake_lines(), has_tools=False, model_name="dsv4"):
        print("OUT:", repr(chunk))

asyncio.run(run())

