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

    @Test
    fun unclosedThinkBeforeToolCallAndAutoContinueAndCompaction() = runBlocking {
        // 1. Unclosed <think> followed directly by <tool_calls> must still parse tool call cleanly
        val parser = com.ds2api.toolproxy.core.UnifiedStreamParser(
            hasTools = true,
            tools = listOf(
                Tool(
                    type = "function",
                    function = ToolFunction(
                        name = "websearch",
                        parameters = JSONObject("""{"type":"object","properties":{"query":{"type":"string"}},"required":["query"]}"""),
                    ),
                ),
            ),
        )
        val evts = ArrayList<AgentEvent>()
        evts.addAll(parser.feed("<think>Analyzing user query without closing tag..."))
        evts.addAll(parser.feed("""<tool_calls><invoke name="websearch"><parameter name="query">deepseek</parameter></invoke></tool_calls>"""))
        evts.addAll(parser.finalize())
        val calls = evts.filterIsInstance<AgentEvent.ToolCalls>().flatMap { it.calls }
        assertEquals(1, calls.size)
        assertEquals("websearch", calls[0].function.name)

        // 2. ContextManager compaction shrinks oversized history while preserving system + latest turn
        val bigToolOut = "A".repeat(20000)
        val msgs = listOf(
            JSONObject().put("role", "system").put("content", "sys prompt"),
            JSONObject().put("role", "user").put("content", "initial goal"),
            JSONObject().put("role", "assistant").put("content", "<tool_calls><invoke name=\"read_file\"></invoke></tool_calls>"),
            JSONObject().put("role", "user").put("content", "<tool_response name=\"read_file\">\n$bigToolOut\n</tool_response>"),
            JSONObject().put("role", "assistant").put("content", "noted"),
            JSONObject().put("role", "user").put("content", "final question"),
        )
        val (compacted, changed) = com.ds2api.toolproxy.core.ContextManager.compactMessagesForContext(msgs, maxInputTokens = 1500, preserveRecent = 2)
        assertTrue(changed)
        assertEquals("sys prompt", compacted[0].getString("content"))
        assertTrue(compacted.last().getString("content").contains("final question"))

        // 3. Auto-continue on finish_reason == "length" with overlap deduplication
        ConfigManager.setInMemoryForTests(
            ProxyConfig(enableAutoContinue = true, maxContinueRounds = 2),
        )
        var turn = 0
        val contPayload = JSONObject()
            .put("model", "dsv4")
            .put("messages", JSONArray().put(JSONObject().put("role", "user").put("content", "write long essay")))
            .put("stream", true)
        val contEvts = AgentLoop.iterAgentEvents(
            upstreamUrl = "http://mock/v1/chat/completions",
            fallbackUrl = null,
            payload = contPayload,
            headers = emptyMap(),
            streamFn = { _, _, _, _ ->
                flow {
                    turn++
                    if (turn == 1) {
                        emit("data: " + JSONObject().put("choices", JSONArray().put(JSONObject().put("delta", JSONObject().put("content", "Part one ends with hello world")).put("finish_reason", "length"))))
                    } else {
                        emit("data: " + JSONObject().put("choices", JSONArray().put(JSONObject().put("delta", JSONObject().put("content", "hello world and part two finishes.")).put("finish_reason", "stop"))))
                    }
                    emit("data: [DONE]")
                }
            },
            extractChunkFn = OpenAiHandler::extractChunkFields,
            computeMaxTokensFn = OpenAiHandler::computeEffectiveMaxTokens,
            hasClientTools = false,
            tools = null,
        ).toList()
        val combined = contEvts.filterIsInstance<AgentEvent.Text>().joinToString("") { it.text }
        assertEquals(2, turn)
        assertEquals("Part one ends with hello world and part two finishes.", combined)
    }

    @Test
    fun contextTooLargeHttp413SystemToolsSlimmingAndLearnedCeiling() {
        val client = com.ds2api.toolproxy.core.UpstreamHttpClient
        val cm = com.ds2api.toolproxy.core.ContextManager

        assertTrue(client.isContextLimitError(413, "Request Entity Too Large"))
        assertTrue(client.isContextLimitError(400, "context too large"))
        assertTrue(client.isContextLimitError(500, "upstream: 上下文 too large"))
        assertTrue(!client.isContextLimitError(401, "invalid_api_key"))

        val (lim1, req1) = client.extractNumericContextLimits("prompt is too long: 215000 tokens > 200000 maximum")
        assertEquals(200000, lim1)
        assertEquals(215000, req1)
        assertTrue(client.extractInlineStreamError("""data: {"error":{"message":"context too large"}}""")?.contains("too large") == true)

        val giantRecent = "HEAD_MARK\n" + "val x = 123456789\n".repeat(3500) + "TAIL_MARK"
        val bigSys = "ARCH_NOTES\n".repeat(800) + "\nYou have access to the following tools:\n<tools>\n" +
            """{"name":"read_file","description":"${"Very long desc ".repeat(40)}","parameters":{"type":"object","properties":{"path":{"type":"string","description":"${"path desc ".repeat(25)}"}},"required":["path"]}}""" +
            "\n</tools>"
        val msgs = listOf(
            JSONObject().put("role", "system").put("content", bigSys),
            JSONObject().put("role", "user").put("content", "read huge file"),
            JSONObject().put("role", "assistant").put("content", """<tool_calls><invoke name="read_file"><parameter name="path">a.kt</parameter></invoke></tool_calls>"""),
            JSONObject().put("role", "user").put("content", "<tool_response name=\"read_file\">\n$giantRecent\n</tool_response>"),
        )
        val (compacted, changed) = cm.compactMessagesForContext(msgs, maxInputTokens = 3000, maxPayloadBytes = 16000, forceShrink = true)
        assertTrue(changed)
        assertTrue(cm.estimateMessagesTokens(compacted) <= 3000)
        assertTrue(cm.estimatePayloadBytes(compacted) <= 16000)
        assertTrue(compacted[0].getString("content").contains("<tools>"))
        assertTrue(compacted[0].getString("content").contains("read_file"))

        val reqPayload = JSONObject()
            .put("model", "dsv4")
            .put("max_tokens", 65536)
            .put("messages", JSONArray().apply { msgs.forEach { put(it) } })
        val beforeBytes = cm.estimatePayloadBytes(msgs)
        assertTrue(client.adjustPayloadForTokenLimitError(reqPayload, "http: request body too large", statusCode = 413, shrinkAttempt = 0))
        val afterArr = reqPayload.getJSONArray("messages")
        val afterList = (0 until afterArr.length()).map { afterArr.getJSONObject(it) }
        assertTrue(cm.estimatePayloadBytes(afterList) < beforeBytes)

        client.clearUpstreamLimits()
        client.recordUpstreamLimits("http://mock:9600/v1/chat/completions", "dsv4", maxInputTokens = 48000, maxBodyBytes = 180000)
        val (effT, effB) = client.getEffectiveInputCap("http://mock:9600/v1/chat/completions", "dsv4", 1040384)
        assertEquals(48000, effT)
        assertEquals(180000, effB)
        client.clearUpstreamLimits()
    }
}
