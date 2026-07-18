"""
Apple AI Agent — 知识库文档加载器（Milvus 实现）
"""
import json
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import get_settings
from app.rag.vectorstore import add_documents, delete_documents

settings = get_settings()


async def load_knowledge_documents() -> int:
    """加载知识库文档到 Milvus 向量存储"""
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    all_documents = []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "],
    )

    # 加载 JSON 数据文件
    for filename in os.listdir(data_dir):
        if not filename.endswith(".json"):
            continue

        filepath = os.path.join(data_dir, filename)
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        category = filename.replace(".json", "")

        if isinstance(data, list):
            for item in data:
                content = item.get("content", json.dumps(item, ensure_ascii=False))
                metadata = {
                    "source": filename,
                    "category": category,
                    **{k: v for k, v in item.items() if k != "content" and isinstance(v, (str, int, float))},
                }
                documents = splitter.create_documents([content], metadatas=[metadata])
                all_documents.extend(documents)
        elif isinstance(data, dict):
            content = json.dumps(data, ensure_ascii=False, indent=2)
            metadata = {"source": filename, "category": category}
            documents = splitter.create_documents([content], metadatas=[metadata])
            all_documents.extend(documents)

    if all_documents:
        count = await add_documents(all_documents)
        return count

    return 0


async def reload_knowledge_by_type(doc_type: str) -> int:
    """按类型重新加载知识库（增量更新，不需要全量重建）

    用法：当苹果出了新固件，只需更新对应类型的文档

    Args:
        doc_type: 文档类型，如 'firmware', 'device' 等
    """
    # 先删除旧的同类型文档
    await delete_documents(f'doc_type == "{doc_type}"')

    # 重新加载
    count = await load_knowledge_documents()
    return count
