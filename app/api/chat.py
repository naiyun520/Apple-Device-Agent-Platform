"""
Apple AI Agent — 聊天 API（统一 iosnai 库，支持微信用户体系）
"""
import json
import uuid
from fastapi import APIRouter, Header, HTTPException
from sse_starlette.sse import EventSourceResponse
from typing import Optional

from app.models.schemas import ChatRequest, ChatResponse, SessionInfo
from app.agents.graph import run_agent, run_agent_stream
from app.memory.session import SessionManager, get_user_by_token

router = APIRouter()
session_manager = SessionManager()


async def _get_current_user(authorization: Optional[str] = None) -> Optional[object]:
    """从 Authorization header 获取当前用户"""
    if not authorization:
        return None
    token = authorization.replace("Bearer ", "").strip()
    if not token:
        return None
    return await get_user_by_token(token)


@router.post("/send", response_model=ChatResponse)
async def send_message(
    request: ChatRequest,
    authorization: Optional[str] = Header(None),
):
    """发送消息（非流式）"""
    user = await _get_current_user(authorization)
    user_id = user.id if user else None

    session_id = request.session_id or str(uuid.uuid4())

    result = await run_agent(
        message=request.message,
        session_id=session_id,
        user_id=user_id,
    )

    await session_manager.add_message(
        session_id=session_id,
        role="user",
        content=request.message,
        agent_type=result.get("agent_type", "general"),
        user_id=user_id,
        tool_calls=result.get("tool_calls"),
        sources=result.get("sources"),
    )
    await session_manager.add_message(
        session_id=session_id,
        role="assistant",
        content=result["message"],
        agent_type=result.get("agent_type", "general"),
        user_id=user_id,
        tool_calls=result.get("tool_calls"),
        sources=result.get("sources"),
    )

    return ChatResponse(
        session_id=session_id,
        message=result["message"],
        agent_type=result["agent_type"],
        tool_calls=result.get("tool_calls", []),
        sources=result.get("sources", []),
    )


@router.post("/stream")
async def stream_message(
    request: ChatRequest,
    authorization: Optional[str] = Header(None),
):
    """发送消息（SSE 流式输出）"""
    user = await _get_current_user(authorization)
    user_id = user.id if user else None

    session_id = request.session_id or str(uuid.uuid4())

    async def event_generator():
        yield {
            "event": "session",
            "data": json.dumps({"session_id": session_id}),
        }

        full_response = ""
        current_agent_type = "general"
        current_tool_calls = []
        current_sources = []

        try:
            async for chunk in run_agent_stream(
                message=request.message,
                session_id=session_id,
                user_id=user_id,
            ):
                if chunk["type"] == "token":
                    full_response += chunk["content"]
                    yield {
                        "event": "token",
                        "data": json.dumps({"content": chunk["content"]}),
                    }
                elif chunk["type"] == "tool_call":
                    current_tool_calls = chunk.get("tool_calls", [])
                    yield {
                        "event": "tool_call",
                        "data": json.dumps(chunk),
                    }
                elif chunk["type"] == "tool_call_start":
                    yield {
                        "event": "tool_call_start",
                        "data": json.dumps({"tool_name": chunk["tool_name"]}),
                    }
                elif chunk["type"] == "agent_type":
                    current_agent_type = chunk["agent_type"]
                    yield {
                        "event": "agent_type",
                        "data": json.dumps({"agent_type": chunk["agent_type"]}),
                    }
                elif chunk["type"] == "sources":
                    current_sources = chunk.get("sources", [])
                    yield {
                        "event": "sources",
                        "data": json.dumps({"sources": chunk["sources"]}),
                    }
        except Exception as e:
            print(f"[ERROR] 流式处理异常: {e}")

        try:
            await session_manager.add_message(
                session_id=session_id,
                role="user",
                content=request.message,
                agent_type=current_agent_type,
                user_id=user_id,
                tool_calls=current_tool_calls if current_tool_calls else None,
                sources=current_sources if current_sources else None,
            )
            if full_response:
                await session_manager.add_message(
                    session_id=session_id,
                    role="assistant",
                    content=full_response,
                    agent_type=current_agent_type,
                    user_id=user_id,
                    tool_calls=current_tool_calls if current_tool_calls else None,
                    sources=current_sources if current_sources else None,
                )
        except Exception as e:
            print(f"[ERROR] 保存会话失败: {e}")

        yield {"event": "done", "data": json.dumps({"done": True})}

    return EventSourceResponse(event_generator())


@router.get("/sessions", response_model=list[SessionInfo])
async def list_sessions(authorization: Optional[str] = Header(None)):
    """获取当前用户的会话列表"""
    user = await _get_current_user(authorization)
    user_id = user.id if user else None
    sessions = await session_manager.list_sessions(user_id=user_id)
    return sessions


@router.get("/history/{session_id}")
async def get_history(
    session_id: str,
    authorization: Optional[str] = Header(None),
):
    """获取会话历史（带用户权限校验）"""
    user = await _get_current_user(authorization)
    user_id = user.id if user else None
    history = await session_manager.get_history(session_id, user_id=user_id)
    return {"session_id": session_id, "messages": history}


@router.delete("/sessions/{session_id}")
async def delete_session(
    session_id: str,
    authorization: Optional[str] = Header(None),
):
    """删除会话（带用户权限校验）"""
    user = await _get_current_user(authorization)
    user_id = user.id if user else None
    await session_manager.delete_session(session_id, user_id=user_id)
    return {"status": "deleted", "session_id": session_id}
