"""
Apple AI Agent — Pydantic 数据模型
"""
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime
from enum import Enum


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class ChatMessage(BaseModel):
    """聊天消息"""
    role: MessageRole
    content: str
    timestamp: Optional[datetime] = None
    tool_calls: Optional[list[dict]] = None
    tool_call_id: Optional[str] = None


class ChatRequest(BaseModel):
    """聊天请求"""
    message: str = Field(..., min_length=1, max_length=2000, description="用户消息")
    session_id: Optional[str] = Field(None, description="会话 ID，为空则创建新会话")
    stream: bool = Field(True, description="是否流式输出")


class ChatResponse(BaseModel):
    """聊天响应"""
    session_id: str
    message: str
    agent_type: str = Field(description="处理该消息的 Agent 类型")
    tool_calls: list[dict] = Field(default_factory=list, description="调用的工具列表")
    sources: list[str] = Field(default_factory=list, description="RAG 检索来源")


class ToolCallInfo(BaseModel):
    """工具调用信息"""
    tool_name: str
    tool_input: dict
    tool_output: str


class SessionInfo(BaseModel):
    """会话信息"""
    session_id: str
    title: str
    created_at: datetime
    updated_at: datetime
    message_count: int


class KnowledgeDocument(BaseModel):
    """知识库文档"""
    id: Optional[int] = None
    title: str
    content: str
    category: str
    metadata: Optional[dict] = None


class AgentState(BaseModel):
    """LangGraph Agent 状态"""
    messages: list[ChatMessage] = Field(default_factory=list)
    session_id: str = ""
    current_agent: str = "planner"
    tool_results: list[ToolCallInfo] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    final_answer: str = ""
