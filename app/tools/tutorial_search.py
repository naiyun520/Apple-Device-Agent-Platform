"""
Apple AI Agent — 教程检索工具（从 Milvus 向量数据库查询）
"""
from typing import List, Dict, Any
from langchain_core.tools import tool
from pydantic import BaseModel, Field

_rag_store = None


def _get_rag_store():
    global _rag_store
    if _rag_store is None:
        from app.rag.vector_store import RAGVectorStore
        _rag_store = RAGVectorStore()
        _rag_store.load_vector_store()
    return _rag_store


def _search_docs(query: str, doc_type: str = None) -> List[Dict[str, Any]]:
    """从 Milvus 向量数据库搜索文档"""
    store = _get_rag_store()

    filter_dict = None
    if doc_type:
        filter_dict = {"type": doc_type}

    results = store.similarity_search(query=query, k=10, filter=filter_dict)
    return [{"content": d.page_content, "metadata": d.metadata} for d in results]


class TutorialSearchInput(BaseModel):
    """教程搜索工具输入"""
    query: str = Field(
        description="搜索关键词，例如 '备份'、'刷机'、'越狱'、'电池保养'。必须从用户问题中提取。",
    )
    category: str = Field(
        default=None,
        description="教程类别，可选值: tool, device, firmware, jailbreak, subcategory, category。",
    )


@tool(args_schema=TutorialSearchInput)
def tutorial_search_tool(query: str, category: str = None) -> str:
    """搜索苹果设备相关的教程和指南。

    当用户询问如何操作、教程、指南时使用此工具。必须提供 query 参数。
    """
    docs = _search_docs(query, category)

    if not docs:
        return f"未找到与 '{query}' 相关的教程或指南。"

    seen = set()
    unique = []
    for doc in docs:
        key = doc["content"][:100]
        if key not in seen:
            seen.add(key)
            unique.append(doc["content"])

    return "\n\n---\n\n".join(unique[:5])
