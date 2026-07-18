"""
Apple AI Agent — 多轮对话记忆管理（MySQL 持久化，统一 iosnai 库）
"""
from typing import Optional

from sqlalchemy import select, delete, func
from langchain_core.messages import HumanMessage, AIMessage

from app.config import get_settings
from app.models.database import async_session, AiChatHistory

settings = get_settings()


async def get_chat_history(session_id: str, user_id: int = None) -> list:
    """获取会话的聊天历史（最近 N 轮）"""
    max_messages = settings.MAX_HISTORY_ROUNDS * 2

    async with async_session() as db:
        stmt = (
            select(AiChatHistory)
            .where(AiChatHistory.session_id == session_id)
        )
        if user_id is not None:
            stmt = stmt.where(AiChatHistory.user_id == user_id)
        stmt = stmt.order_by(AiChatHistory.created_at.desc()).limit(max_messages)

        result = await db.execute(stmt)
        messages = result.scalars().all()

    history = []
    for msg in reversed(messages):
        if msg.role == "user":
            history.append(HumanMessage(content=msg.content))
        elif msg.role == "assistant":
            history.append(AIMessage(content=msg.content))

    return history


async def save_chat_history(
    session_id: str,
    user_message: str,
    assistant_message: str,
    user_id: int = None,
    agent_type: str = "general",
):
    """保存聊天消息到 MySQL"""
    async with async_session() as db:
        user_msg = AiChatHistory(
            session_id=session_id,
            user_id=user_id,
            role="user",
            content=user_message,
            agent_type=agent_type,
        )
        db.add(user_msg)

        if assistant_message:
            assistant_msg = AiChatHistory(
                session_id=session_id,
                user_id=user_id,
                role="assistant",
                content=assistant_message,
                agent_type=agent_type,
            )
            db.add(assistant_msg)

        await db.commit()

    await _trim_history(session_id, user_id)


async def _trim_history(session_id: str, user_id: int = None):
    """裁剪历史到最大轮数"""
    max_messages = settings.MAX_HISTORY_ROUNDS * 2

    async with async_session() as db:
        count_stmt = select(func.count(AiChatHistory.id)).where(
            AiChatHistory.session_id == session_id
        )
        if user_id is not None:
            count_stmt = count_stmt.where(AiChatHistory.user_id == user_id)

        count_result = await db.execute(count_stmt)
        total = count_result.scalar()

        if total <= max_messages:
            return

        delete_count = total - max_messages
        oldest_stmt = (
            select(AiChatHistory.id)
            .where(AiChatHistory.session_id == session_id)
            .order_by(AiChatHistory.created_at.asc())
            .limit(delete_count)
        )
        if user_id is not None:
            oldest_stmt = oldest_stmt.where(AiChatHistory.user_id == user_id)

        oldest = await db.execute(oldest_stmt)
        oldest_ids = [row[0] for row in oldest]

        if oldest_ids:
            await db.execute(
                delete(AiChatHistory).where(
                    AiChatHistory.id.in_(oldest_ids)
                )
            )
            await db.commit()


async def clear_chat_history(session_id: str, user_id: int = None):
    """清除会话历史"""
    async with async_session() as db:
        stmt = delete(AiChatHistory).where(
            AiChatHistory.session_id == session_id
        )
        if user_id is not None:
            stmt = stmt.where(AiChatHistory.user_id == user_id)
        await db.execute(stmt)
        await db.commit()


async def get_history_summary(session_id: str, user_id: int = None) -> Optional[str]:
    """获取历史摘要（用于长对话）"""
    history = await get_chat_history(session_id, user_id)
    if not history:
        return None

    recent = history[-6:]
    summary_parts = []
    for msg in recent:
        role = "用户" if isinstance(msg, HumanMessage) else "助手"
        content = msg.content[:100] + "..." if len(msg.content) > 100 else msg.content
        summary_parts.append(f"{role}: {content}")

    return "\n".join(summary_parts)
