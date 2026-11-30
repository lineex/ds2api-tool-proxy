from typing import List, Dict, Any, Optional, Union
from pydantic import BaseModel, Field


class FunctionCall(BaseModel):
    name: str
    arguments: Union[str, Dict[str, Any]] = "{}"

    class Config:
        extra = "allow"


class ToolCall(BaseModel):
    id: Optional[str] = None
    type: str = "function"
    function: FunctionCall

    class Config:
        extra = "allow"


class ToolFunction(BaseModel):
    name: str
    description: Optional[str] = ""
    parameters: Optional[Dict[str, Any]] = None

    class Config:
        extra = "allow"


class Tool(BaseModel):
    type: str = "function"
    function: Optional[ToolFunction] = None
    name: Optional[str] = None
    description: Optional[str] = ""
    parameters: Optional[Dict[str, Any]] = None

    class Config:
        extra = "allow"

    def get_function(self) -> ToolFunction:
        if self.function is not None:
            return self.function
        return ToolFunction(
            name=self.name or self.type or "unknown_tool",
            description=self.description or "",
            parameters=self.parameters or {"type": "object", "properties": {}},
        )


class ChatMessage(BaseModel):
    role: str
    content: Optional[Union[str, List[Any]]] = ""
    name: Optional[str] = None
    tool_calls: Optional[List[ToolCall]] = None
    tool_call_id: Optional[str] = None

    class Config:
        extra = "allow"


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    tools: Optional[List[Tool]] = None
    tool_choice: Optional[Union[str, Dict[str, Any]]] = None
    parallel_tool_calls: Optional[bool] = None
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    stop: Optional[Union[str, List[str]]] = None
    presence_penalty: Optional[float] = None
    frequency_penalty: Optional[float] = None
    response_format: Optional[Dict[str, Any]] = None
    seed: Optional[int] = None
    user: Optional[str] = None

    class Config:
        extra = "allow"
