package com.ds2api.toolproxy

import com.ds2api.toolproxy.config.ConfigManager
import com.ds2api.toolproxy.core.AgentLoop
import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.ProxyConfig
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolFunction
import com.ds2api.toolproxy.server.OpenAiHandler
import com.ds2api.toolproxy.server.ResponsesHandler
import kotlinx.coroutines.flow.flow
import kotlinx.coroutines.flow.toList
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class AgentLoopAndHandlerTest {

    @Test
    fun autoRepairRetriesOnceOnMissingRequiredParameter() = runBlocking {
        ConfigManager.setInMemoryForTests(
            ProxyConfig(enableAutoRepair = true, enableBuiltinWebsearch = false),
        )
        val tools = listOf(
            Tool(
                type = "function",
                function = ToolFunction(
                    name = "websearch",
                    description = "Search",
                    parameters = JSONObject(
                        """
                        {
                          "type": "object",
                          "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                          "required": ["query"]
                        }
                        """.trimIndent(),
                    ),
                ),
            ),
        )

        val seenPayloads = ArrayList<JSONObject>()
        val payload = JSONObject()
            .put("model", "dsv4")
            .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", "search v4")))
            .put("stream", true)

        val events = AgentLoop.iterAgentEvents(
            upstreamUrl = "http://mock/v1/chat/completions",
            fallbackUrl = null,
            payload = payload,
            headers = emptyMap(),
            streamFn = { _, reqPayload, _, _ ->
                flow {
                    seenPayloads.add(reqPayload)
                    if (seenPayloads.size == 1) {
                        val bad = """<tool_calls><invoke name="websearch"><parameter name="limit">5</parameter></invoke></tool_calls>"""
                        emit("data: " + JSONObject().put("choices", JSONArray().put(JSONObject().put("delta", JSONObject().put("content", bad)).put("finish_reason", "stop"))))
                    } else {
                        val good = """<tool_calls><invoke name="websearch"><parameter name="query">deepseek v4</parameter><parameter name="limit">5</parameter></invoke></tool_calls>"""
                        emit("data: " + JSONObject().put("choices", JSONArray().put(JSONObject().put("delta", JSONObject().put("content", good)).put("finish_reason", "stop"))))
                    }
                    emit("data: [DONE]")
                }
            },
            extractChunkFn = OpenAiHandler::extractChunkFields,
            computeMaxTokensFn = OpenAiHandler::computeEffectiveMaxTokens,
            hasClientTools = true,
            tools = tools,
        ).toList()

        assertEquals(2, seenPayloads.size)
        val retryMsgs = seenPayloads[1].getJSONArray("messages").toString()
        assertTrue("missing required parameter" in retryMsgs)

        val calls = events.filterIsInstance<AgentEvent.ToolCalls>().flatMap { it.calls }
        assertEquals(1, calls.size)
        assertEquals("websearch", calls[0].function.name)
        assertEquals("deepseek v4", JSONObject(calls[0].function.arguments).getString("query"))
    }

    @Test
    fun modelMappingAndResponsesInputConversion() {
        assertEquals("dsv4", OpenAiHandler.mapModelName("claude-3-5-sonnet"))
        assertEquals("dsv4", OpenAiHandler.mapModelName("deepseek-v4-flash"))
        assertEquals(393216, OpenAiHandler.computeEffectiveMaxTokens(emptyList(), null))

        val inputArr = JSONArray()
            .put(JSONObject().put("role", "user").put("content", "hi"))
            .put(JSONObject().put("type", "function_call").put("call_id", "c1").put("name", "ping").put("arguments", "{}"))
            .put(JSONObject().put("type", "function_call_output").put("call_id", "c1").put("output", "pong"))
        val parsed = ResponsesHandler.parseResponsesInput(inputArr, instructions = "sys")
        assertEquals(4, parsed.size)
        assertEquals("system", parsed[0].role)
        assertEquals("assistant", parsed[2].role)
        assertEquals("tool", parsed[3].role)
    }
}
