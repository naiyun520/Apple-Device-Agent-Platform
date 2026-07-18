"""
Apple AI Agent — 检索器（Milvus 实现）
"""
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from typing import List

from app.config import get_settings
from app.rag.vectorstore import similarity_search

settings = get_settings()


class AppleRetriever(BaseRetriever):
    """苹果设备知识库检索器"""

    def _get_relevant_documents(self, query: str) -> List[Document]:
        """同步检索（LangChain 内部调用）"""
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # 如果已有事件循环，创建新任务
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as executor:
                    future = executor.submit(
                        asyncio.run,
                        similarity_search(query, k=settings.TOP_K)
                    )
                    return future.result()
            else:
                return asyncio.run(similarity_search(query, k=settings.TOP_K))
        except Exception:
            return []

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        """异步检索"""
        return await similarity_search(query, k=settings.TOP_K)


def get_retriever() -> AppleRetriever:
    """获取检索器实例"""
    return AppleRetriever()
