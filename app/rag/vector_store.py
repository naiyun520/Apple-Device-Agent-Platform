"""
RAG Vector Store Manager — MilvusClient 实现
管理向量存储和检索，支持增量更新
"""
import json
import os
from typing import List, Dict, Any, Optional
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pymilvus import MilvusClient
from dotenv import load_dotenv

load_dotenv()


class RAGVectorStore:
    """RAG 向量存储管理器（MilvusClient 实现）"""

    def __init__(
        self,
        embeddings: Optional[Embeddings] = None,
        store_path: str = "./data/vector_store",
        collection_name: str = "apple_agent_rag",
    ):
        if embeddings is None:
            embeddings = OpenAIEmbeddings(
                model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3"),
                openai_api_key=os.getenv("EMBEDDING_API_KEY"),
                openai_api_base=os.getenv("EMBEDDING_BASE_URL"),
            )
        self.embeddings = embeddings
        self.collection_name = collection_name
        self.store_path = Path(store_path)
        self.store_path.mkdir(parents=True, exist_ok=True)
        self.client: Optional[MilvusClient] = None
        self.vector_store = None  # 兼容旧接口
        self._collection_loaded = False

    def _get_client(self) -> MilvusClient:
        if self.client is None:
            uri = os.getenv("MILVUS_LOCAL_PATH", "./data/milvus.db")
            db_path = os.path.abspath(uri)
            os.makedirs(os.path.dirname(db_path), exist_ok=True)
            self.client = MilvusClient(
                uri=db_path,
                timeout=30,
                grpc_keepalive_time_ms=60000,
                grpc_keepalive_timeout_ms=10000,
                grpc_keepalive_permit_without_calls=0,
            )
        return self.client

    def _ensure_collection(self):
        """确保 Collection 存在并加载到内存"""
        client = self._get_client()
        if not client.has_collection(collection_name=self.collection_name):
            dim = int(os.getenv("MILVUS_DIM", "1024"))
            client.create_collection(
                collection_name=self.collection_name,
                dimension=dim,
                metric_type="COSINE",
                auto_id=False,
            )
        if not self._collection_loaded:
            client.load_collection(collection_name=self.collection_name)
            self._collection_loaded = True

    def load_documents(self, documents_file: str) -> List[Document]:
        """从 JSON 文件加载文档"""
        with open(documents_file, 'r', encoding='utf-8') as f:
            documents_data = json.load(f)

        documents = []
        for doc in documents_data:
            document = Document(
                page_content=doc['content'],
                metadata=doc['metadata']
            )
            documents.append(document)
        return documents

    def split_documents(
        self,
        documents: List[Document],
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ) -> List[Document]:
        """分块文档"""
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "]
        )
        return text_splitter.split_documents(documents)

    def create_vector_store(self, documents: List[Document]):
        """从文档创建 Milvus 向量库"""
        client = self._get_client()

        # 如果已存在，先删除
        if client.has_collection(collection_name=self.collection_name):
            client.drop_collection(collection_name=self.collection_name)

        dim = int(os.getenv("MILVUS_DIM", "1024"))
        client.create_collection(
            collection_name=self.collection_name,
            dimension=dim,
            metric_type="COSINE",
            auto_id=False,
        )

        # 插入文档
        self._insert_documents(documents)

        print(f"Milvus collection '{self.collection_name}' created with {len(documents)} documents")
        self.vector_store = client  # 兼容
        return client

    def save_vector_store(self):
        """保存（Milvus 自动持久化）"""
        pass

    def load_vector_store(self):
        """加载已有 Collection"""
        client = self._get_client()
        if not client.has_collection(collection_name=self.collection_name):
            raise FileNotFoundError(
                f"Milvus collection '{self.collection_name}' not found"
            )
        self.vector_store = client
        print(f"Milvus collection '{self.collection_name}' loaded")
        return client

    def _insert_documents(self, documents: List[Document]):
        """批量插入文档（id 用 content hash 生成唯一整数）"""
        client = self._get_client()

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
        embeddings = []
        batch_size = 50
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            batch_embeddings = self.embeddings.embed_documents(batch)
            embeddings.extend(batch_embeddings)

        for i, emb in enumerate(embeddings):
            data[i]["vector"] = emb

        client.insert(
            collection_name=self.collection_name,
            data=data,
        )

    def add_documents(self, documents: List[Document]) -> int:
        """增量添加文档（不需要重建索引！）"""
        self._ensure_collection()
        self._insert_documents(documents)
        return len(documents)

    def delete_by_type(self, doc_type: str):
        """按类型删除文档"""
        client = self._get_client()
        client.delete(
            collection_name=self.collection_name,
            filter=f'doc_type == "{doc_type}"',
        )

    def delete_by_id(self, doc_id: str):
        """按 ID 删除文档"""
        client = self._get_client()
        client.delete(
            collection_name=self.collection_name,
            ids=[doc_id],
        )

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """相似度搜索"""
        client = self._get_client()
        self._ensure_collection()

        query_embedding = self.embeddings.embed_query(query)

        # 构建过滤表达式（type 映射到 Milvus 的 doc_type 字段）
        expr = None
        if filter:
            conditions = []
            for key, value in filter.items():
                field = "doc_type" if key == "type" else key
                if isinstance(value, str):
                    conditions.append(f'{field} == "{value}"')
                elif isinstance(value, bool):
                    conditions.append(f'{field} == {"true" if value else "false"}')
                elif isinstance(value, (int, float)):
                    conditions.append(f'{field} == {value}')
            if conditions:
                expr = " and ".join(conditions)

        results = client.search(
            collection_name=self.collection_name,
            data=[query_embedding],
            anns_field="vector",
            limit=k,
            output_fields=["text", "doc_type", "metadata_json"],
            filter=expr,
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

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[Dict[str, Any]] = None
    ) -> List[tuple]:
        """带分数的相似度搜索"""
        client = self._get_client()
        self._ensure_collection()

        query_embedding = self.embeddings.embed_query(query)

        expr = None
        if filter:
            conditions = []
            for key, value in filter.items():
                if isinstance(value, str):
                    conditions.append(f'{key} == "{value}"')
            if conditions:
                expr = " and ".join(conditions)

        results = client.search(
            collection_name=self.collection_name,
            data=[query_embedding],
            anns_field="vector",
            limit=k,
            output_fields=["text", "doc_type", "metadata_json"],
            filter=expr,
        )

        documents = []
        for hit in results[0]:
            entity = hit.get("entity", {})
            metadata = json.loads(entity.get("metadata_json", "{}"))
            doc = Document(
                page_content=entity.get("text", ""),
                metadata=metadata,
            )
            documents.append((doc, hit.get("distance", 0)))

        return documents

    def get_retriever(self, search_type: str = "similarity", search_kwargs: Optional[Dict] = None):
        """获取检索器（兼容 LangChain 接口）"""
        if search_kwargs is None:
            search_kwargs = {"k": 4}
        return MilvusRetriever(self, search_kwargs)


class MilvusRetriever:
    """Milvus 检索器"""

    def __init__(self, vector_store: RAGVectorStore, search_kwargs: dict):
        self.vector_store = vector_store
        self.search_kwargs = search_kwargs

    def invoke(self, query: str, **kwargs) -> List[Document]:
        k = self.search_kwargs.get("k", 4)
        return self.vector_store.similarity_search(query, k=k)


def initialize_vector_store(
    documents_file: str,
    store_path: str = "./data/vector_store",
    collection_name: str = "apple_agent_rag",
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> RAGVectorStore:
    """初始化向量库"""
    rag_store = RAGVectorStore(store_path=store_path, collection_name=collection_name)

    documents = rag_store.load_documents(documents_file)
    print(f"Loaded {len(documents)} documents")

    split_docs = rag_store.split_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    print(f"Split into {len(split_docs)} chunks")

    rag_store.create_vector_store(split_docs)
    return rag_store


if __name__ == '__main__':
    import sys

    if len(sys.argv) < 2:
        print("Usage: python vector_store.py <documents_file> [collection_name]")
        sys.exit(1)

    documents_file = sys.argv[1]
    collection_name = sys.argv[2] if len(sys.argv) > 2 else "apple_agent_rag"

    initialize_vector_store(documents_file, collection_name=collection_name)
