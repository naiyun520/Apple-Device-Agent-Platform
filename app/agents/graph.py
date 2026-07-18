"""
Apple AI Agent — LangGraph 多 Agent 工作流

工作流结构:
用户输入 → Planner Agent → 路由判断
                              ├─ knowledge → Knowledge Agent (RAG 检索)
                              ├─ diagnosis → Diagnosis Agent (故障诊断)
                              ├─ tools    → Tools Agent (工具调用)
                              └─ general  → 直接回复
                              ↓
                         汇总输出 → 返回用户
"""
import json
from typing import Annotated, TypedDict, AsyncGenerator
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from app.config import get_settings
from app.agents.planner import planner_node, route_intent
from app.agents.knowledge_agent import knowledge_node
from app.agents.diagnosis import diagnosis_node
from app.agents.tools_agent import tools_node
from app.memory.conversation import get_chat_history, save_chat_history

settings = get_settings()


# ── 状态定义 ──────────────────────────────────────────────
class GraphState(TypedDict):
    """LangGraph 工作流状态"""
    messages: list
    session_id: str
    user_input: str
    intent: str
    agent_type: str
    tool_calls: list
    sources: list
    final_answer: str


# ── 节点函数 ──────────────────────────────────────────────
async def planner(state: GraphState) -> dict:
    """Planner 节点: 分析用户意图并路由"""
    user_input = state["user_input"]
    history = state.get("messages", [])

    intent = await route_intent(user_input, history)

    return {
        "intent": intent,
        "agent_type": intent,
        "messages": history + [HumanMessage(content=user_input)],
    }


async def knowledge(state: GraphState) -> dict:
    """Knowledge Agent 节点: RAG 知识检索（非流式）"""
    # 获取第一个 yield 的结果（非流式模式只 yield 一次）
    async for result in knowledge_node(state["user_input"], state.get("messages", []), stream=False):
        return {
            "final_answer": result["answer"],
            "sources": result.get("sources", []),
            "tool_calls": state.get("tool_calls", []) + result.get("tool_calls", []),
        }
    return {"final_answer": "抱歉，无法生成回答", "sources": [], "tool_calls": state.get("tool_calls", [])}


async def diagnosis(state: GraphState) -> dict:
    """Diagnosis Agent 节点: 故障诊断（非流式）"""
    async for result in diagnosis_node(state["user_input"], state.get("messages", []), stream=False):
        return {
            "final_answer": result["answer"],
            "tool_calls": state.get("tool_calls", []) + result.get("tool_calls", []),
        }
    return {"final_answer": "抱歉，无法生成诊断", "tool_calls": state.get("tool_calls", [])}


async def tools_agent(state: GraphState) -> dict:
    """Tools Agent 节点: 工具调用（非流式）"""
    async for result in tools_node(state["user_input"], state.get("messages", []), stream=False):
        return {
            "final_answer": result["answer"],
            "tool_calls": state.get("tool_calls", []) + result.get("tool_calls", []),
        }
    return {"final_answer": "抱歉，无法调用工具", "tool_calls": state.get("tool_calls", [])}


async def general_agent(state: GraphState) -> dict:
    """通用回复节点"""
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        openai_api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
    )

    messages = [
        SystemMessage(content="""你是 Apple AI Agent，一个专业的苹果设备智能助手。
你可以帮助用户解决苹果设备相关问题，包括：
- 设备信息查询
- iOS 版本分析
- 故障诊断与解决方案
- 刷机/越狱指导
- 教程检索

请用友好、专业的语气回复用户。如果问题超出你的能力范围，建议用户联系 Apple 官方支持。"""),
        *state.get("messages", []),
        HumanMessage(content=state["user_input"]),
    ]

    response = await llm.ainvoke(messages)
    return {"final_answer": response.content}


# ── 路由函数 ──────────────────────────────────────────────
def route_by_intent(state: GraphState) -> str:
    """根据意图路由到对应 Agent"""
    intent = state.get("intent", "general")
    route_map = {
        "knowledge": "knowledge",
        "diagnosis": "diagnosis",
        "tools": "tools",
    }
    return route_map.get(intent, "general")


# ── 构建 Graph ────────────────────────────────────────────
def build_graph() -> StateGraph:
    """构建 LangGraph 工作流"""
    workflow = StateGraph(GraphState)

    # 添加节点
    workflow.add_node("planner", planner)
    workflow.add_node("knowledge", knowledge)
    workflow.add_node("diagnosis", diagnosis)
    workflow.add_node("tools", tools_agent)
    workflow.add_node("general", general_agent)

    # 设置入口
    workflow.set_entry_point("planner")

    # 条件路由
    workflow.add_conditional_edges(
        "planner",
        route_by_intent,
        {
            "knowledge": "knowledge",
            "diagnosis": "diagnosis",
            "tools": "tools",
            "general": "general",
        },
    )

    # 所有 Agent 节点都指向 END
    workflow.add_edge("knowledge", END)
    workflow.add_edge("diagnosis", END)
    workflow.add_edge("tools", END)
    workflow.add_edge("general", END)

    return workflow.compile()


# 编译 Graph（全局单例）
graph = build_graph()


# ── 运行入口 ──────────────────────────────────────────────
async def run_agent(message: str, session_id: str, user_id: int = None) -> dict:
    """运行 Agent（非流式）"""
    # 加载历史
    history = await get_chat_history(session_id, user_id=user_id)

    initial_state: GraphState = {
        "messages": history,
        "session_id": session_id,
        "user_input": message,
        "intent": "",
        "agent_type": "",
        "tool_calls": [],
        "sources": [],
        "final_answer": "",
    }

    result = await graph.ainvoke(initial_state)

    # 保存历史由 chat.py 统一处理

    return {
        "message": result["final_answer"],
        "agent_type": result.get("agent_type", "general"),
        "tool_calls": result.get("tool_calls", []),
        "sources": result.get("sources", []),
    }


async def run_agent_stream(message: str, session_id: str, user_id: int = None) -> AsyncGenerator[dict, None]:
    """运行 Agent（流式输出）"""
    history = await get_chat_history(session_id, user_id=user_id)

    # 先执行路由
    intent = await route_intent(message, history)
    yield {"type": "agent_type", "agent_type": intent}

    full_response = ""

    # 流式执行对应 Agent
    if intent == "knowledge":
        async for chunk in knowledge_node(message, history, stream=True):
            if chunk.get("type") == "token":
                full_response += chunk["content"]
                yield {"type": "token", "content": chunk["content"]}
            elif chunk.get("type") == "sources":
                yield {"type": "sources", "sources": chunk["sources"]}
    elif intent == "diagnosis":
        async for chunk in diagnosis_node(message, history, stream=True):
            if chunk.get("type") == "token":
                full_response += chunk["content"]
                yield {"type": "token", "content": chunk["content"]}
            elif chunk.get("type") == "tool_call":
                yield {"type": "tool_call", **chunk}
    elif intent == "tools":
        # Tools Agent 流式输出（含工具调用进度）
        async for chunk in tools_node(message, history, stream=True):
            if chunk.get("type") == "tool_call_start":
                yield {"type": "tool_call_start", "tool_name": chunk["tool_name"]}
            elif chunk.get("type") == "tool_call":
                yield {
                    "type": "tool_call",
                    "tool_name": chunk["tool_name"],
                    "tool_input": chunk["tool_input"],
                    "tool_output": chunk["tool_output"],
                }
            elif chunk.get("type") == "token":
                full_response += chunk["content"]
                yield {"type": "token", "content": chunk["content"]}
    else:
        # general - 流式输出
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage

        llm = ChatOpenAI(
            model=settings.LLM_MODEL,
            temperature=settings.LLM_TEMPERATURE,
            openai_api_key=settings.LLM_API_KEY,
            base_url=settings.LLM_BASE_URL,
            streaming=True,
        )

        messages = [
            SystemMessage(content="你是 Apple AI Agent，一个专业的苹果设备智能助手。"),
            *history,
            HumanMessage(content=message),
        ]

        async for chunk in llm.astream(messages):
            if chunk.content:
                full_response += chunk.content
                yield {"type": "token", "content": chunk.content}

    # 保存历史由 chat.py 统一处理，此处不重复保存
