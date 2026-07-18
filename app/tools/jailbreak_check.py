"""
Apple AI Agent — 越狱兼容性检查工具（从 Milvus 向量数据库查询）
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


def _search_jailbreak_docs(query: str) -> List[Dict[str, Any]]:
    """从 Milvus 搜索越狱工具文档"""
    store = _get_rag_store()
    results = store.similarity_search(
        query=query, k=10, filter={"type": "jailbreak_tool"}
    )
    return [{"content": d.page_content, "metadata": d.metadata} for d in results]


def _search_device_docs(device_query: str) -> List[Dict[str, Any]]:
    """从 Milvus 搜索设备文档"""
    store = _get_rag_store()

    import re
    query_lower = device_query.lower().replace(" ", "")
    query_normalized = re.sub(r"(\d+)(st|nd|rd|th)\s+gen", r"\1", query_lower, flags=re.IGNORECASE)

    device_docs = store.similarity_search(
        query=device_query, k=50, filter={"type": "device"}
    )
    summary_docs = store.similarity_search(
        query=device_query, k=50, filter={"type": "device_firmware_summary"}
    )

    matched = []
    for doc in device_docs + summary_docs:
        if doc.metadata.get("type") not in ("device", "device_firmware_summary"):
            continue
        device_name = (doc.metadata.get("device_name") or "").lower()
        if not device_name:
            continue
        device_clean = device_name.replace("'", "").replace('"', "").strip()
        core_name = device_clean.split("(")[0].strip()
        core_short = re.sub(r"(\d+)(st|nd|rd|th)\s+gen", r"\1", core_name, flags=re.IGNORECASE)
        core_normalized = core_short.replace(" ", "")

        if len(core_normalized) >= 5 and core_normalized in query_normalized:
            matched.append(doc)
        elif len(query_normalized) >= 3 and query_normalized in core_normalized:
            matched.append(doc)
        else:
            words = [w for w in core_short.split() if len(w) >= 2]
            if len(words) >= 2 and all(w in query_normalized for w in words):
                matched.append(doc)

    return [{"content": d.page_content, "metadata": d.metadata} for d in matched]


class JailbreakCheckInput(BaseModel):
    """越狱检查工具输入"""
    device: str = Field(
        description="要检查的苹果设备型号，例如 'iPhone 12'、'iPhone 15 Pro'。必须从用户问题中提取。",
    )
    ios_version: str = Field(
        description="iOS 版本号，例如 '16.5'、'17.0'、'18.2'。必须从用户问题中提取。",
    )


@tool(args_schema=JailbreakCheckInput)
def jailbreak_check_tool(device: str, ios_version: str) -> str:
    """检查苹果设备的越狱兼容性和可用的越狱工具。

    当用户询问是否能越狱、越狱工具、越狱兼容性时使用此工具。必须提供 device 和 ios_version 参数。
    """
    jailbreak_docs = _search_jailbreak_docs(device)
    device_docs = _search_device_docs(device)

    lines = [f"## {device} (iOS {ios_version}) 越狱兼容性检查\n"]

    if device_docs:
        lines.append("### 设备信息")
        lines.append(device_docs[0]["content"])
        lines.append("")

    if jailbreak_docs:
        lines.append("### 可用的越狱工具")
        seen = set()
        for doc in jailbreak_docs:
            key = doc["content"][:100]
            if key not in seen:
                seen.add(key)
                lines.append(doc["content"])
                lines.append("")
    else:
        lines.append("### 越狱工具信息")
        lines.append("未找到越狱工具的详细信息。")

    return "\n".join(lines)
