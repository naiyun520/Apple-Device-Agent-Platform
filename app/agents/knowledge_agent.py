"""
Apple AI Agent — Knowledge Agent (RAG 知识检索)
"""
from typing import AsyncGenerator, Union
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import get_settings
from app.rag.retriever import get_retriever

settings = get_settings()

KNOWLEDGE_PROMPT = """你是 Apple AI Agent 的知识检索专家。你的任务是基于检索到的知识库内容，准确回答用户关于苹果设备的问题。

回答规则:
1. 优先使用检索到的内容回答问题
2. 如果检索内容不足以回答，可以使用你的通用知识补充
3. 回答要准确、有条理，必要时使用列表或步骤
4. 在回答末尾标注信息来源
5. 如果不确定，诚实说明"""


async def knowledge_node(
    user_input: str,
    history: list = None,
    stream: bool = False,
) -> Union[dict, AsyncGenerator]:
    """Knowledge Agent 节点: RAG 检索 + 回答"""

    retriever = get_retriever()

    # 检索相关文档
    docs = await retriever.ainvoke(user_input)
    context = "\n\n".join([doc.page_content for doc in docs])
    sources = list(set([doc.metadata.get("source", "") for doc in docs if doc.metadata.get("source")]))

    # 构建 Prompt
    system_msg = KNOWLEDGE_PROMPT + f"\n\n检索到的知识库内容:\n{context}"

    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        openai_api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        streaming=stream,
    )

    messages = [SystemMessage(content=system_msg)]
    if history:
        messages.extend(history[-6:])
    messages.append(HumanMessage(content=user_input))

    if stream:
        # 流式输出
        async for chunk in llm.astream(messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        yield {"type": "sources", "sources": sources}
    else:
        # 非流式输出
        response = await llm.ainvoke(messages)
        yield {
            "answer": response.content,
            "sources": sources,
            "tool_calls": [{"tool": "rag_search", "input": user_input, "output": f"找到 {len(docs)} 条相关内容"}],
        }
