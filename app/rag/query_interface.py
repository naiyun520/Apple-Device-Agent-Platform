"""
RAG Query Interface — Milvus 实现
提供 RAG 知识库的查询接口
"""
import json
import os
from typing import List, Dict, Any, Optional

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv

from .vector_store import RAGVectorStore

load_dotenv()


class RAGQueryInterface:
    """RAG 查询接口（Milvus 实现）"""

    def __init__(
        self,
        vector_store: RAGVectorStore,
        llm: Optional[BaseChatModel] = None,
        top_k: int = 4,
    ):
        self.vector_store = vector_store

        if llm is None:
            llm = ChatOpenAI(
                model=os.getenv("LLM_MODEL", "mimo-v2.5-pro"),
                openai_api_key=os.getenv("LLM_API_KEY"),
                openai_api_base=os.getenv("LLM_BASE_URL"),
                temperature=float(os.getenv("LLM_TEMPERATURE", "0.3")),
            )
        self.llm = llm
        self.top_k = top_k

        self.prompt = ChatPromptTemplate.from_template(
            """你是 iOS 设备专家助手。请根据上下文信息回答用户问题。

## 回答规则

1. **严格基于上下文数据回答**，不要编造信息
2. **区分"机型"和"固件版本"**：
   - "最新 iPhone" → 指最新机型（如 iPhone 17、iPhone Air）
   - "最新固件/系统" → 指最新 iOS 版本（如 iOS 26.5）
   - "最新 iPhone 固件" → 应该回答最新机型 + 其可刷固件
3. **固件版本中 beta 和正式版都是可刷的**，不需要特别区分
4. **数据截止日期**：2026年6月30日

上下文信息:
{context}

用户问题: {question}

请用中文回答。"""
        )

    def query(self, question: str) -> Dict[str, Any]:
        """查询 RAG 知识库（智能检索）"""
        device_keywords = ["iphone", "ipad", "ipod", "mac", "设备", "固件", "firmware"]
        is_device_query = any(kw in question.lower() for kw in device_keywords)

        question_lower = question.lower()
        is_latest_query = any(kw in question_lower for kw in ["最新", "最新款", "new", "latest", "最近"])

        relevant_docs = []

        if is_device_query:
            import re

            # 策略 1: 按 doc_type 搜索设备文档
            device_docs = self.vector_store.similarity_search(
                query=question, k=self.top_k + 4,
                filter={"type": "device"},
            )
            # 策略 1.5: 搜索 device_firmware_summary 文档
            summary_docs = self.vector_store.similarity_search(
                query=question, k=self.top_k + 4,
                filter={"type": "device_firmware_summary"},
            )

            # 合并去重
            seen = set()
            for doc in device_docs + summary_docs:
                key = doc.page_content[:100]
                if key not in seen:
                    seen.add(key)
                    relevant_docs.append(doc)

            # 策略 2: 如果问"最新"且没匹配到具体设备
            if is_latest_query and not relevant_docs:
                # 搜索 device_firmware_summary，按发布年份排序
                all_summary = self.vector_store.similarity_search(
                    query=question, k=20,
                    filter={"type": "device_firmware_summary"},
                )
                # 按 release_year 排序
                import re
                year_docs = []
                for doc in all_summary:
                    year_match = re.search(r"发布年份:\s*(\d{4})", doc.page_content)
                    if year_match:
                        year_docs.append((int(year_match.group(1)), doc))
                year_docs.sort(key=lambda x: x[0], reverse=True)
                for _, doc in year_docs[:5]:
                    relevant_docs.append(doc)

            # 策略 3: 对匹配到的设备，查找关联固件
            if relevant_docs:
                firmware_docs = self.vector_store.similarity_search(
                    query=question, k=self.top_k + 2,
                    filter={"type": "firmware"},
                )
                for doc in firmware_docs:
                    key = doc.page_content[:100]
                    if key not in seen:
                        seen.add(key)
                        relevant_docs.append(doc)

        if not relevant_docs:
            # Fallback: 通用相似度搜索
            relevant_docs = self.vector_store.similarity_search(
                query=question, k=self.top_k
            )

        # 限制数量
        relevant_docs = relevant_docs[: self.top_k + 4]

        # 生成回答
        context = "\n\n".join(doc.page_content for doc in relevant_docs)
        prompt = self.prompt.format(context=context, question=question)
        answer = self.llm.invoke(prompt)

        return {
            "question": question,
            "answer": answer.content if hasattr(answer, "content") else str(answer),
            "sources": [
                {
                    "content": (
                        doc.page_content[:200] + "..."
                        if len(doc.page_content) > 200
                        else doc.page_content
                    ),
                    "metadata": doc.metadata,
                }
                for doc in relevant_docs
            ],
        }

    def query_with_filter(
        self, question: str, filter: Dict[str, Any]
    ) -> Dict[str, Any]:
        """带过滤条件的查询"""
        relevant_docs = self.vector_store.similarity_search(
            query=question, k=self.top_k, filter=filter
        )

        context = "\n\n".join(doc.page_content for doc in relevant_docs)
        prompt = self.prompt.format(context=context, question=question)
        answer = self.llm.invoke(prompt)

        return {
            "question": question,
            "answer": answer.content if hasattr(answer, "content") else str(answer),
            "filter": filter,
            "sources": [
                {
                    "content": (
                        doc.page_content[:200] + "..."
                        if len(doc.page_content) > 200
                        else doc.page_content
                    ),
                    "metadata": doc.metadata,
                }
                for doc in relevant_docs
            ],
        }

    def search_tools(
        self,
        query: str,
        category: Optional[str] = None,
        requires_jailbreak: Optional[bool] = None,
    ) -> List[Dict[str, Any]]:
        """搜索工具"""
        filter_dict = {"type": "tool"}
        if category:
            filter_dict["category_code"] = category

        results = self.vector_store.similarity_search(
            query=query, k=self.top_k, filter=filter_dict
        )

        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]

    def search_jailbreak_tools(
        self,
        query: str,
        jailbreak_type: Optional[str] = None,
        top_k: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """搜索越狱工具"""
        filter_dict = {"type": "jailbreak_tool"}
        if jailbreak_type:
            filter_dict["jailbreak_type"] = jailbreak_type

        results = self.vector_store.similarity_search(
            query=query, k=top_k or self.top_k, filter=filter_dict
        )

        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]

    def search_devices(
        self,
        query: str,
        device_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """搜索设备"""
        filter_dict = {"type": "device"}
        if device_type:
            filter_dict["device_type"] = device_type

        results = self.vector_store.similarity_search(
            query=query, k=self.top_k, filter=filter_dict
        )

        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]

    def search_firmwares(
        self,
        query: str,
        version: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """搜索固件"""
        filter_dict = {"type": "firmware"}
        if version:
            filter_dict["firmware_version"] = version

        results = self.vector_store.similarity_search(
            query=query, k=self.top_k, filter=filter_dict
        )

        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]

    def get_categories(self) -> List[Dict[str, Any]]:
        """获取所有分类"""
        results = self.vector_store.similarity_search(
            query="所有分类", k=20, filter={"type": "category"}
        )
        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]

    def get_subcategories(self, category_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """获取子分类"""
        filter_dict = {"type": "subcategory"}
        if category_id:
            filter_dict["category_id"] = category_id

        results = self.vector_store.similarity_search(
            query="所有子分类", k=30, filter=filter_dict
        )
        return [{"content": doc.page_content, "metadata": doc.metadata} for doc in results]


def create_query_interface(
    store_path: str = "./data/vector_store",
    collection_name: str = "apple_agent_rag",
    llm: Optional[BaseChatModel] = None,
    top_k: int = 4,
) -> RAGQueryInterface:
    """创建查询接口"""
    rag_store = RAGVectorStore(store_path=store_path, collection_name=collection_name)
    rag_store.load_vector_store()

    return RAGQueryInterface(vector_store=rag_store, llm=llm, top_k=top_k)


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python query_interface.py <question>")
        sys.exit(1)

    question = sys.argv[1] if len(sys.argv) > 1 else "有哪些越狱工具？"

    query_interface = create_query_interface()
    result = query_interface.query(question)

    print(f"\n问题: {result['question']}")
    print(f"\n回答:\n{result['answer']}")
    print(f"\n来源:")
    for i, source in enumerate(result["sources"], 1):
        print(f"{i}. {source['content'][:100]}...")
