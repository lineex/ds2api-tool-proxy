package com.ds2api.toolproxy

import com.ds2api.toolproxy.core.MessageConverter
import com.ds2api.toolproxy.core.PromptInjector
import com.ds2api.toolproxy.core.ToolParser
import com.ds2api.toolproxy.core.ToolValidator
import com.ds2api.toolproxy.core.UnifiedStreamParser
import com.ds2api.toolproxy.model.AgentEvent
import com.ds2api.toolproxy.model.ChatMessage
import com.ds2api.toolproxy.model.FunctionCall
import com.ds2api.toolproxy.model.Tool
import com.ds2api.toolproxy.model.ToolCall
import com.ds2api.toolproxy.model.ToolFunction
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ToolParserAndValidatorTest {

    private fun sampleTools(): List<Tool> = listOf(
        Tool(
            type = "function",
            function = ToolFunction(
                name = "websearch",
                description = "Web search",
                parameters = JSONObject(
                    """
                    {
                      "type": "object",
                      "properties": {
                        "query": {"type": "string"},
                        "limit": {"type": "integer"},
                        "sort_order": {"type": "string", "enum": ["asc", "desc"]}
                      },
                      "required": ["query"]
                    }
                    """.trimIndent(),
                ),
            ),
        ),
        Tool(
            type = "function",
            function = ToolFunction(
                name = "get_weather",
                description = "Get weather",
                parameters = JSONObject(
                    """
                    {
                      "type": "object",
                      "properties": {
                        "city": {"type": "string"}
                      },
                      "required": ["city"]
                    }
                    """.trimIndent(),
                ),
            ),
        ),
    )

    @Test
    fun fuzzyNameEnumAndParamKeySnapping() {
        val tools = sampleTools()
        val xml1 = """<tool_calls><invoke name="search_web"><parameter name="query">deepseek</parameter><parameter name="limit">5</parameter><parameter name="sort_ordr">ASC</parameter></invoke></tool_calls>"""
        val res1 = ToolParser.parseXmlToolCalls(xml1, tools = tools)
        assertEquals(1, res1.toolCalls.size)
        assertEquals("websearch", res1.toolCalls[0].function.name)
        val args1 = JSONObject(res1.toolCalls[0].function.arguments)
        assertEquals("deepseek", args1.getString("query"))
        assertEquals(5, args1.getInt("limit"))
        assertEquals("asc", args1.getString("sort_order"))

        val xml2 = """<tool_calls><invoke name="get_wether"><parameter name="city">Beijing</parameter></invoke></tool_calls>"""
        val res2 = ToolParser.parseXmlToolCalls(xml2, tools = tools)
        assertEquals(1, res2.toolCalls.size)
        assertEquals("get_weather", res2.toolCalls[0].function.name)
        assertEquals("Beijing", JSONObject(res2.toolCalls[0].function.arguments).getString("city"))
    }

    @Test
    fun validatorChecksMissingRequiredAndInvalidEnum() {
        val tools = sampleTools()
        val ok = ToolValidator.validateToolCalls(
            listOf(ToolCall("c1", function = FunctionCall("websearch", """{"query":"test","sort_order":"desc"}"""))),
            tools,
        )
        assertTrue(ok.isValid)

        val missing = ToolValidator.validateToolCalls(
            listOf(ToolCall("c2", function = FunctionCall("websearch", """{"limit":3}"""))),
            tools,
        )
        assertFalse(missing.isValid)
        assertTrue("query" in missing.errorSummary)

        val badEnum = ToolValidator.validateToolCalls(
            listOf(ToolCall("c3", function = FunctionCall("websearch", """{"query":"x","sort_order":"random"}"""))),
            tools,
        )
        assertFalse(badEnum.isValid)
        assertTrue("enum" in badEnum.errorSummary.lowercase())
    }

    @Test
    fun streamParserPreventsLeakageAndStopsHallucination() {
        val tools = sampleTools()
        val parser = UnifiedStreamParser(hasTools = true, tools = tools)
        val chunks = listOf(
            "Let me check ",
            "<tool",
            "_calls>\n<invoke name=\"websearch\">\n<parameter name=\"query\">news",
            "</parameter>\n</invoke>\n</tool_calls>\n<tool_response>fake</tool_response>",
        )
        val texts = StringBuilder()
        val allEvents = ArrayList<AgentEvent>()
        for (ch in chunks) {
            val evts = parser.feed(deltaContent = ch)
            allEvents.addAll(evts)
            evts.filterIsInstance<AgentEvent.Text>().forEach { texts.append(it.text) }
        }
        allEvents.addAll(parser.finalize())

        assertTrue(parser.shouldStopUpstream)
        assertEquals("Let me check ", texts.toString())
        assertFalse("<tool_calls>" in texts.toString())
        assertFalse("<tool_response>" in texts.toString())

        val calls = allEvents.filterIsInstance<AgentEvent.ToolCalls>().flatMap { it.calls }
        assertEquals(1, calls.size)
        assertEquals("websearch", calls[0].function.name)
        assertEquals("news", JSONObject(calls[0].function.arguments).getString("query"))
    }

    @Test
    fun promptAndMessageConverterMergeToolTurns() {
        val tools = sampleTools()
        val msgs = listOf(
            ChatMessage("user", "search A and B"),
            ChatMessage(
                "assistant",
                null,
                toolCalls = listOf(
                    ToolCall("call_a", function = FunctionCall("websearch", """{"query":"A"}""")),
                    ToolCall("call_b", function = FunctionCall("websearch", """{"query":"B"}""")),
                ),
            ),
            ChatMessage("tool", "res A</tool_response>", toolCallId = "call_a"),
            ChatMessage("tool", "res B", toolCallId = "call_b"),
        )
        val converted = MessageConverter.convertMessages(msgs, tools = tools)
        assertEquals("system", converted[0].getString("role"))
        assertTrue("<tools>" in converted[0].getString("content"))
        val last = converted.last()
        assertEquals("user", last.getString("role"))
        val content = last.getString("content")
        assertTrue("&lt;/tool_response&gt;" in content)
        assertTrue("id=\"call_b\"" in content)
        assertFalse(PromptInjector.formatToolsAsXmlPrompt(tools).isEmpty())
    }
}
