"""
Apple AI Agent — 知识库管理 API（MilvusClient 实现）
"""
from fastapi import APIRouter
from app.rag.vectorstore import get_client, similarity_search
from app.config import get_settings
from app.knowledge.loader import load_knowledge_documents

router = APIRouter()
settings = get_settings()


@router.get("/stats")
async def knowledge_stats():
    """获取知识库统计信息"""
    client = get_client()
    stats = client.get_collection_stats(collection_name=settings.MILVUS_COLLECTION_NAME)
    count = stats.get("row_count", 0)
    return {
        "total_documents": count,
        "categories": ["devices", "firmware", "tutorials", "troubleshooting"],
        "status": "ready" if count > 0 else "empty",
    }


@router.post("/reload")
async def reload_knowledge():
    """重新加载知识库数据"""
    count = await load_knowledge_documents()
    return {"status": "reloaded", "document_count": count}


@router.get("/search")
async def search_knowledge(query: str, top_k: int = 5):
    """搜索知识库"""
    results = await similarity_search(query, k=top_k)
    return {
        "query": query,
        "results": [
            {"content": doc.page_content, "metadata": doc.metadata}
            for doc in results
        ],
    }
