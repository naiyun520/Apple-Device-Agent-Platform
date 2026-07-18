"""
Apple AI Agent — 设备信息查询工具（从 Milvus 向量数据库查询）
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


def _search_device_docs(device_query: str) -> List[Dict[str, Any]]:
    """从 Milvus 向量数据库搜索设备文档"""
    store = _get_rag_store()

    # 先用向量搜索获取相关设备文档（范围大一些确保覆盖最新设备）
    device_docs = store.similarity_search(
        query=device_query, k=50, filter={"type": "device"}
    )
    summary_docs = store.similarity_search(
        query=device_query, k=50, filter={"type": "device_firmware_summary"}
    )

    # 合并并用关键词精确匹配
    import re
    query_lower = device_query.lower().replace(" ", "")
    query_normalized = re.sub(r"(\d+)(st|nd|rd|th)\s+gen", r"\1", query_lower, flags=re.IGNORECASE)

    matched = []
    for doc in device_docs + summary_docs:
        device_name = (doc.metadata.get("device_name") or "").lower()
        if not device_name:
            continue
        device_clean = device_name.replace("'", "").replace('"', "").strip()
        core_name = device_clean.split("(")[0].strip()
        core_short = re.sub(r"(\d+)(st|nd|rd|th)\s+gen", r"\1", core_name, flags=re.IGNORECASE)
        core_normalized = core_short.replace(" ", "")

        # 正向：设备名在查询中（精确查询 "iPhone 17 Pro"）
        if len(core_normalized) >= 5 and core_normalized in query_normalized:
            matched.append(doc)
        # 反向：查询词在设备名中（模糊查询 "iPhone" → 匹配所有 iPhone）
        elif len(query_normalized) >= 3 and query_normalized in core_normalized:
            matched.append(doc)
        else:
            words = [w for w in core_short.split() if len(w) >= 2]
            if len(words) >= 2 and all(w in query_normalized for w in words):
                matched.append(doc)

    return [{"content": d.page_content, "metadata": d.metadata} for d in matched]


class DeviceQueryInput(BaseModel):
    """设备查询工具输入"""
    model: str = Field(
        description="要查询的苹果设备型号，例如 'iPhone 15 Pro Max'、'iPad Pro'、'MacBook Air M3'。必须从用户问题中提取。",
    )


@tool(args_schema=DeviceQueryInput)
def device_query_tool(model: str) -> str:
    """查询苹果设备的详细规格信息，包括芯片、屏幕、摄像头、电池、存储等。

    当用户询问设备参数、配置、规格时使用此工具。必须提供 model 参数。
    """
    docs = _search_device_docs(model)

    if not docs:
        return f"未找到设备 '{model}' 的信息，请检查设备名称是否正确。"

    # 去重并按年份降序排列（最新的在前）
    import re
    seen = set()
    unique = []
    for doc in docs:
        key = doc["content"][:100]
        if key not in seen:
            seen.add(key)
            year_match = re.search(r"发布年份:\s*(\d{4})", doc["content"])
            year = int(year_match.group(1)) if year_match else 0
            unique.append({"content": doc["content"], "year": year})

    unique.sort(key=lambda x: x["year"], reverse=True)
    return "\n\n---\n\n".join([d["content"] for d in unique[:5]])
