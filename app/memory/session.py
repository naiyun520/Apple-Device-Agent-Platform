"""
Apple AI Agent — 会话管理（MySQL 持久化，关联微信用户）
"""
import uuid
import json
from datetime import datetime
from typing import Optional

from sqlalchemy import select, delete, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.database import async_session, AiSession, AiChatHistory, WxUser
from app.models.schemas import SessionInfo


async def get_user_by_token(token: str) -> Optional[WxUser]:
    """根据 token 获取用户信息（兼容 iosnai 库 wx_users 表）"""
    if not token:
        return None
    async with async_session() as db:
        result = await db.execute(
            select(WxUser).where(
                WxUser.token == token,
                WxUser.is_active == True,
            )
        )
        user = result.scalar_one_or_none()
        if user and user.token_expire and user.token_expire < datetime.now():
            return None
        return user


class SessionManager:
    """会话管理器（MySQL 实现，关联微信用户）"""

    async def create_session(self, session_id: str = None, user_id: int = None, openid: str = None) -> str:
        """创建新会话（关联用户）"""
        session_id = session_id or str(uuid.uuid4())
        async with async_session() as db:
            db_session = AiSession(
                session_id=session_id,
                user_id=user_id,
                openid=openid,
                title="新对话",
                is_active=True,
            )
            db.add(db_session)
            await db.commit()
        return session_id

    async def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        agent_type: str = "general",
        user_id: int = None,
        tool_calls: list = None,
        tool_call_id: str = None,
        sources: list = None,
    ):
        """添加消息到会话（带用户关联）"""
        async with async_session() as db:
            # 确保会话存在
            result = await db.execute(
                select(AiSession).where(AiSession.session_id == session_id)
            )
            session = result.scalar_one_or_none()
            if not session:
                session = AiSession(
                    session_id=session_id,
                    user_id=user_id,
                    title="新对话",
                    is_active=True,
                )
                db.add(session)
                await db.flush()
            elif user_id and not session.user_id:
                session.user_id = user_id

            # 插入消息
            msg = AiChatHistory(
                session_id=session_id,
                user_id=user_id or session.user_id,
                role=role,
                content=content,
                agent_type=agent_type,
                tool_calls=json.dumps(tool_calls, ensure_ascii=False) if tool_calls else None,
                tool_call_id=tool_call_id,
                sources=json.dumps(sources, ensure_ascii=False) if sources else None,
            )
            db.add(msg)

            # 更新会话标题（使用第一条用户消息）
            if role == "user":
                msg_count_result = await db.execute(
                    select(func.count(AiChatHistory.id)).where(
                        AiChatHistory.session_id == session_id,
                        AiChatHistory.role == "user",
                    )
                )
                msg_count = msg_count_result.scalar()
                if msg_count <= 1:
                    session.title = content[:30] + ("..." if len(content) > 30 else "")

            session.updated_at = datetime.now()
            await db.commit()

    async def get_history(self, session_id: str, user_id: int = None) -> list[dict]:
        """获取会话历史（带用户权限校验）"""
        async with async_session() as db:
            stmt = select(AiChatHistory).where(AiChatHistory.session_id == session_id)
            if user_id is not None:
                stmt = stmt.where(AiChatHistory.user_id == user_id)
            stmt = stmt.order_by(AiChatHistory.created_at)

            result = await db.execute(stmt)
            messages = result.scalars().all()
            return [
                {
                    "role": msg.role,
                    "content": msg.content,
                    "timestamp": msg.created_at.isoformat() if msg.created_at else None,
                    "agent_type": msg.agent_type,
                    "tool_calls": json.loads(msg.tool_calls) if msg.tool_calls else None,
                    "sources": json.loads(msg.sources) if msg.sources else None,
                }
                for msg in messages
            ]

    async def list_sessions(self, user_id: int = None) -> list[SessionInfo]:
        """获取会话列表（按用户过滤）"""
        async with async_session() as db:
            msg_count_sub = (
                select(
                    AiChatHistory.session_id,
                    func.count(AiChatHistory.id).label("msg_count"),
                )
                .group_by(AiChatHistory.session_id)
                .subquery()
            )
            stmt = (
                select(
                    AiSession.session_id,
                    AiSession.title,
                    AiSession.created_at,
                    AiSession.updated_at,
                    func.coalesce(msg_count_sub.c.msg_count, 0).label("message_count"),
                )
                .outerjoin(msg_count_sub, AiSession.session_id == msg_count_sub.c.session_id)
                .where(AiSession.is_active == True)
            )
            if user_id is not None:
                stmt = stmt.where(AiSession.user_id == user_id)
            stmt = stmt.order_by(AiSession.updated_at.desc())

            result = await db.execute(stmt)
            return [
                SessionInfo(
                    session_id=row.session_id,
                    title=row.title,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                    message_count=row.message_count,
                )
                for row in result
            ]

    async def delete_session(self, session_id: str, user_id: int = None):
        """删除会话及其所有消息（带用户权限校验）"""
        async with async_session() as db:
            # 先查会话确认权限
            session_result = await db.execute(
                select(AiSession).where(AiSession.session_id == session_id)
            )
            session = session_result.scalar_one_or_none()
            if not session:
                return
            if user_id is not None and session.user_id and session.user_id != user_id:
                return

            # 删除消息
            await db.execute(
                delete(AiChatHistory).where(
                    AiChatHistory.session_id == session_id
                )
            )
            # 删除会话
            await db.execute(
                delete(AiSession).where(AiSession.session_id == session_id)
            )
            await db.commit()

    async def get_session_info(self, session_id: str, user_id: int = None) -> Optional[SessionInfo]:
        """获取会话信息（带用户权限校验）"""
        async with async_session() as db:
            result = await db.execute(
                select(AiSession).where(AiSession.session_id == session_id)
            )
            s = result.scalar_one_or_none()
            if not s:
                return None
            if user_id is not None and s.user_id and s.user_id != user_id:
                return None

            count_result = await db.execute(
                select(func.count(AiChatHistory.id)).where(
                    AiChatHistory.session_id == session_id
                )
            )
            msg_count = count_result.scalar()

            return SessionInfo(
                session_id=s.session_id,
                title=s.title,
                created_at=s.created_at,
                updated_at=s.updated_at,
                message_count=msg_count,
            )
