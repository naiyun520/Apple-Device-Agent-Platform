"""
Apple AI Agent — Milvus 向量存储（MilvusClient 实现）
替代 FAISS，支持增量插入/删除，不需要全量重建
"""
import os
import json
from typing import Optional
from pymilvus import MilvusClient
from langchain_core.documents import Document

from app.config import get_settings

settings = get_settings()

# 全局单例
_client: Optional[MilvusClient] = None
_collection_loaded: bool = False


def get_client() -> MilvusClient:
    """获取 MilvusClient 实例（单例）"""
    global _client
    if _client is None:
        db_path = os.path.abspath(settings.MILVUS_LOCAL_PATH)
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        _client = MilvusClient(
            uri=db_path,
            timeout=30,
            # gRPC keepalive 配置，避免 too_many_pings
            **{
                "grpc.keepalive_time_ms": 60000,  # 60秒发一次心跳
                "grpc.keepalive_timeout_ms": 10000,
                "grpc.keepalive_permit_without_calls": 0,
            },
        )
    return _client


def get_collection():
    """兼容旧接口，返回 MilvusClient"""
    return get_client()


def get_vectorstore():
    """兼容旧接口，返回 MilvusClient"""
    return get_client()


def _ensure_collection(client: MilvusClient):
    """确保 Collection 存在并加载到内存"""
    global _collection_loaded
    if not client.has_collection(collection_name=settings.MILVUS_COLLECTION_NAME):
        client.create_collection(
            collection_name=settings.MILVUS_COLLECTION_NAME,
            dimension=settings.MILVUS_DIM,
            metric_type="COSINE",
            auto_id=False,
        )
    # 只加载一次，避免重复 load 导致 gRPC GOAWAY
    if not _collection_loaded:
        client.load_collection(collection_name=settings.MILVUS_COLLECTION_NAME)
        _collection_loaded = True


def _get_embedding_model():
    """获取 Embedding 模型"""
    from app.rag.embeddings import get_embedding_model
    return get_embedding_model()


async def add_documents(documents: list[Document]) -> int:
    """增量添加文档到 Milvus（不需要重建索引）"""
    client = get_client()
    _ensure_collection(client)
    embedding_model = _get_embedding_model()

    # 准备数据（id 用 content hash 生成唯一整数）
    data = []
    texts = []
    for i, doc in enumerate(documents):
        doc_id = abs(hash(doc.page_content[:200])) % (2**63)
        texts.append(doc.page_content[:65535])
        data.append({
            "id": doc_id,
            "text": doc.page_content[:65535],
            "doc_type": doc.metadata.get("type", "unknown"),
            "metadata_json": json.dumps(doc.metadata, ensure_ascii=False)[:8192],
        })

    # 批量生成 embedding
    batch_size = 50
    all_embeddings = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        batch_embeddings = embedding_model.embed_documents(batch)
        all_embeddings.extend(batch_embeddings)

    # 添加向量到 data（MilvusClient 默认字段名是 vector）
    for i, emb in enumerate(all_embeddings):
        data[i]["vector"] = emb

    # 插入
    client.insert(
        collection_name=settings.MILVUS_COLLECTION_NAME,
        data=data,
    )
    return len(documents)


async def delete_documents(filter_expr: str) -> int:
    """按条件删除文档"""
    client = get_client()
    client.delete(
        collection_name=settings.MILVUS_COLLECTION_NAME,
        filter=filter_expr,
    )
    return 0


async def similarity_search(query: str, k: int = None, filter_expr: str = None) -> list[Document]:
    """相似度搜索"""
    client = get_client()
    _ensure_collection(client)
    embedding_model = _get_embedding_model()
    k = k or settings.TOP_K

    query_embedding = embedding_model.embed_query(query)

    search_params = {"metric_type": "COSINE", "params": {"nprobe": 16}}

    results = client.search(
        collection_name=settings.MILVUS_COLLECTION_NAME,
        data=[query_embedding],
        anns_field="vector",
        limit=k,
        output_fields=["text", "doc_type", "metadata_json"],
        filter=filter_expr,
        search_params=search_params,
    )

    documents = []
    for hit in results[0]:
        entity = hit.get("entity", {})
        metadata = json.loads(entity.get("metadata_json", "{}"))
        documents.append(Document(
            page_content=entity.get("text", ""),
            metadata=metadata,
        ))

    return documents


async def mmr_search(query: str, k: int = None) -> list[Document]:
    """MMR 搜索（简化：多取后去重）"""
    client = get_client()
    _ensure_collection(client)
    embedding_model = _get_embedding_model()
    k = k or settings.TOP_K
    fetch_k = k * 3

    query_embedding = embedding_model.embed_query(query)

    results = client.search(
        collection_name=settings.MILVUS_COLLECTION_NAME,
        data=[query_embedding],
        anns_field="vector",
        limit=fetch_k,
        output_fields=["text", "doc_type", "metadata_json"],
    )

    seen = set()
    documents = []
    for hit in results[0]:
        entity = hit.get("entity", {})
        text = entity.get("text", "")
        key = text[:100]
        if key not in seen:
            seen.add(key)
            metadata = json.loads(entity.get("metadata_json", "{}"))
            documents.append(Document(page_content=text, metadata=metadata))
            if len(documents) >= k:
                break

    return documents


def search_by_type(query: str, doc_type: str, k: int = None) -> list[Document]:
    """按类型搜索文档"""
    client = get_client()
    _ensure_collection(client)
    embedding_model = _get_embedding_model()
    k = k or settings.TOP_K

    query_embedding = embedding_model.embed_query(query)

    results = client.search(
        collection_name=settings.MILVUS_COLLECTION_NAME,
        data=[query_embedding],
        anns_field="vector",
        limit=k,
        output_fields=["text", "doc_type", "metadata_json"],
        filter=f'doc_type == "{doc_type}"',
    )

    documents = []
    for hit in results[0]:
        entity = hit.get("entity", {})
        metadata = json.loads(entity.get("metadata_json", "{}"))
        documents.append(Document(
            page_content=entity.get("text", ""),
            metadata=metadata,
        ))

    return documents
