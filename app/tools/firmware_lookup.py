"""
Apple AI Agent — 固件版本查询工具（从 Milvus 向量数据库查询）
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
    """从 Milvus 向量数据库搜索设备/固件文档"""
    store = _get_rag_store()

    device_docs = store.similarity_search(
        query=device_query, k=50, filter={"type": "device"}
    )
    summary_docs = store.similarity_search(
        query=device_query, k=50, filter={"type": "device_firmware_summary"}
    )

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

        if len(core_normalized) >= 5 and core_normalized in query_normalized:
            matched.append(doc)
        elif len(query_normalized) >= 3 and query_normalized in core_normalized:
            matched.append(doc)
        else:
            words = [w for w in core_short.split() if len(w) >= 2]
            if len(words) >= 2 and all(w in query_normalized for w in words):
                matched.append(doc)

    return [{"content": d.page_content, "metadata": d.metadata} for d in matched]


class FirmwareLookupInput(BaseModel):
    """固件查询工具输入"""
    device: str = Field(
        description="要查询固件的苹果设备型号，例如 'iPhone 15 Pro' 或 'iPhone 12'。必须从用户问题中提取。",
    )
    version: str = Field(
        default=None,
        description="iOS 版本号，例如 '26.5'。如果不填，则返回该设备所有可用版本。",
    )


@tool(args_schema=FirmwareLookupInput)
def firmware_lookup_tool(device: str, version: str = None) -> str:
    """查询苹果设备的 iOS 固件版本信息和签名状态。

    当用户询问设备固件、iOS 版本、签名状态、可降级版本时使用此工具。
    必须提供 device 参数，即设备型号。
    """
    docs = _search_device_docs(device)

    if not docs:
        return f"未找到设备 '{device}' 的固件信息，请检查设备名称是否正确。"

    lines = []
    for doc in docs:
        content = doc["content"]
        if version:
            if f"iOS {version}" in content or f"iOS iOS {version}" in content:
                lines.append(content)
        else:
            lines.append(content)

    if not lines:
        if version:
            return f"未找到设备 '{device}' 的 iOS {version} 固件信息。"
        return f"未找到设备 '{device}' 的固件信息。"

    seen = set()
    unique_lines = []
    for line in lines:
        key = line[:100]
        if key not in seen:
            seen.add(key)
            unique_lines.append(line)

    return "\n\n---\n\n".join(unique_lines[:5])
