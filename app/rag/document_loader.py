"""
RAG Document Loader — Milvus 实现
向现有 Milvus 向量库追加新文档（教程、指南等手动创建的内容）
"""
import os
import json
from typing import List, Dict, Any
from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_markdown_file(file_path: str, doc_type: str = "tutorial", metadata: Dict[str, Any] = None) -> List[Document]:
    """加载单个 Markdown 文件为 RAG 文档"""
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    filename = Path(file_path).stem

    meta = {
        'type': doc_type,
        'source': file_path,
        'title': filename,
        **(metadata or {})
    }

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " "]
    )

    doc = Document(page_content=content, metadata=meta)
    chunks = splitter.split_documents([doc])

    return chunks


def load_markdown_directory(dir_path: str, doc_type: str = "tutorial") -> List[Document]:
    """加载目录下所有 Markdown 文件"""
    all_docs = []
    dir_path = Path(dir_path)

    for md_file in sorted(dir_path.glob("**/*.md")):
        docs = load_markdown_file(str(md_file), doc_type=doc_type)
        all_docs.extend(docs)

    return all_docs


def load_json_documents(file_path: str) -> List[Document]:
    """加载 JSON 格式的 RAG 文档"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    documents = []
    for item in data:
        doc = Document(
            page_content=item['content'],
            metadata=item.get('metadata', {})
        )
        documents.append(doc)

    return documents


async def add_documents_to_vector_store(
    documents: List[Document],
    collection_name: str = "apple_agent_rag",
) -> int:
    """将新文档增量追加到 Milvus 向量库（不需要重建！）"""
    from app.rag.vectorstore import add_documents

    count = await add_documents(documents)
    return count


async def add_markdown_files(
    file_paths: List[str],
    doc_type: str = "tutorial",
    collection_name: str = "apple_agent_rag",
    metadata: Dict[str, Any] = None,
) -> Dict[str, Any]:
    """添加 Markdown 文件到 Milvus 向量库"""
    all_docs = []
    for fp in file_paths:
        docs = load_markdown_file(fp, doc_type=doc_type, metadata=metadata)
        all_docs.extend(docs)

    count = await add_documents_to_vector_store(all_docs, collection_name)

    return {
        'files': file_paths,
        'chunks_added': count,
        'collection': collection_name,
    }


async def add_markdown_directory(
    dir_path: str,
    doc_type: str = "tutorial",
    collection_name: str = "apple_agent_rag",
) -> Dict[str, Any]:
    """添加整个目录的 Markdown 文件到 Milvus 向量库"""
    docs = load_markdown_directory(dir_path, doc_type=doc_type)
    count = await add_documents_to_vector_store(docs, collection_name)

    return {
        'directory': dir_path,
        'chunks_added': count,
        'collection': collection_name,
    }


if __name__ == '__main__':
    import sys
    import asyncio

    if len(sys.argv) < 2:
        print("Usage: python document_loader.py <markdown_file_or_directory> [doc_type]")
        sys.exit(1)

    path = sys.argv[1]
    doc_type = sys.argv[2] if len(sys.argv) > 2 else "tutorial"

    if os.path.isdir(path):
        result = asyncio.run(add_markdown_directory(path, doc_type=doc_type))
    else:
        result = asyncio.run(add_markdown_files([path], doc_type=doc_type))

    print(f"Added {result['chunks_added']} chunks to Milvus")
