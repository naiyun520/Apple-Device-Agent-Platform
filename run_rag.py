#!/usr/bin/env python3
"""
Run RAG Pipeline
Converts SQL file to RAG knowledge base and provides query interface
"""

import os
import sys
from pathlib import Path

# 确保从 backend 目录运行
os.chdir(Path(__file__).parent)

# 先加载 backend 的 .env（覆盖根目录的）
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env", override=True)

from app.rag import convert_sql_to_rag, initialize_vector_store, create_query_interface


def main():
    """Main function"""
    # Configuration（自动定位 SQL 文件）
    script_dir = Path(__file__).parent
    sql_file = str(script_dir.parent / "iosnai_2026-06-30_20-16-05_mysql_data_HrwIS.sql")
    output_dir = str(script_dir / "data" / "rag_documents")
    store_path = str(script_dir / "data" / "vector_store")

    # Check if SQL file exists
    if not os.path.exists(sql_file):
        print(f"Error: SQL file not found: {sql_file}")
        sys.exit(1)

    print("=" * 60)
    print("RAG Knowledge Base Builder")
    print("=" * 60)

    # Step 1: Convert SQL to RAG documents
    print("\n[Step 1] Converting SQL file to RAG documents...")
    documents = convert_sql_to_rag(sql_file, output_dir)
    print(f"[OK] Generated {len(documents)} documents")

    # Step 2: Initialize vector store
    print("\n[Step 2] Initializing vector store...")
    documents_file = os.path.join(output_dir, "rag_documents.json")
    rag_store = initialize_vector_store(
        documents_file=documents_file,
        store_path=store_path,
        chunk_size=1000,
        chunk_overlap=200
    )
    print("[OK] Vector store initialized")

    # Step 3: Create query interface
    print("\n[Step 3] Creating query interface...")
    query_interface = create_query_interface(store_path=store_path)
    print("[OK] Query interface ready")

    # Step 4: Demo queries
    print("\n" + "=" * 60)
    print("Demo Queries")
    print("=" * 60)

    demo_queries = [
        "有哪些越狱工具？",
        "iPhone 15支持哪些越狱？",
        "免越狱的应用商店有哪些？",
        "iOS 17.0的越狱状态如何？",
    ]

    for query in demo_queries:
        print(f"\n问题: {query}")
        print("-" * 40)

        result = query_interface.query(query)
        print(f"回答: {result['answer'][:200]}...")

        if result['sources']:
            print(f"\n来源 ({len(result['sources'])} 个):")
            for i, source in enumerate(result['sources'][:2], 1):
                print(f"  {i}. {source['content'][:80]}...")

    print("\n" + "=" * 60)
    print("RAG Knowledge Base Ready!")
    print("=" * 60)
    print(f"\nVector store location: {store_path}")
    print("You can now use the query interface to search the knowledge base.")
    print("\nExample usage:")
    print("  from app.rag import create_query_interface")
    print("  query_interface = create_query_interface()")
    print("  result = query_interface.query('你的问题')")


if __name__ == '__main__':
    main()
