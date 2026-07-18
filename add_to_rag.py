#!/usr/bin/env python3
"""
增量添加文档到 RAG 知识库（不需要全量重建）

用法:
  python add_to_rag.py firmware   # 添加 iOS 28 固件示例
  python add_to_rag.py device     # 添加新设备示例
  python add_to_rag.py custom     # 自定义文档
"""

import os
import sys
import json
from pathlib import Path

os.chdir(Path(__file__).parent)

from dotenv import load_dotenv
load_dotenv(".env", override=True)

from app.rag.vectorstore import get_client, _ensure_collection, _get_embedding_model
from app.config import get_settings

settings = get_settings()


def insert_documents(docs: list[dict]):
    """批量插入文档到 Milvus"""
    client = get_client()
    _ensure_collection(client)
    emb = _get_embedding_model()

    data = []
    texts = [d["text"] for d in docs]

    # 批量生成 embedding
    embeddings = emb.embed_documents(texts)

    for i, doc in enumerate(docs):
        data.append({
            "id": abs(hash(doc["text"][:200])) % (2**63),
            "text": doc["text"][:65535],
            "doc_type": doc["metadata"].get("type", "unknown"),
            "metadata_json": json.dumps(doc["metadata"], ensure_ascii=False)[:8192],
            "vector": embeddings[i],
        })

    client.insert(
        collection_name=settings.MILVUS_COLLECTION_NAME,
        data=data,
    )
    print(f"✅ 成功插入 {len(data)} 条文档")


def add_firmware():
    """示例：添加 iOS 28 固件"""
    docs = [
        {
            "text": """# 固件版本: iOS 28.0

## 基本信息
- 版本号: iOS 28.0
- 构建号: 22A123
- 类型: 正式版
- 发布日期: 2026-09-15

## 签名状态
- 是否签名: 是

## 支持设备
- iPhone 17 Pro
- iPhone 17 Pro Max
- iPhone 17
- iPhone Air
- iPhone 16 Pro Max
- iPhone 16 Pro
- iPhone 16

## 更新日志
iOS 28 正式版发布，包含全新 AI 功能和安全更新。
""",
            "metadata": {
                "type": "firmware",
                "firmware_version": "28.0",
                "build_number": "22A123",
            },
        },
        {
            "text": """# iPhone 17 Pro 固件信息

## 设备信息
- 设备名称: iPhone 17 Pro
- 设备标识符: iPhone18,1
- 设备类型: iPhone
- 发布年份: 2025

## 当前可刷固件
- iOS 28.0
- iOS 26.5
- iOS 27.0 beta
- iOS 26.6 beta

## 统计
- 可刷固件数: 4
- 可降级固件数: 4
""",
            "metadata": {
                "type": "device_firmware_summary",
                "device_name": "iPhone 17 Pro",
                "device_id": 4,
            },
        },
    ]
    insert_documents(docs)


def add_device():
    """示例：添加新设备"""
    docs = [
        {
            "text": """# 设备: iPhone 18 Pro

## 基本信息
- 设备ID: 220
- 设备标识符: iPhone19,1
- 设备类型: iPhone
- 芯片: A20 Bionic
- 发布年份: 2026

## 当前可刷固件（已签名）
- iOS 28.0

## 统计
- 可刷固件数: 1
- 历史固件总数: 1
""",
            "metadata": {
                "type": "device",
                "device_name": "iPhone 18 Pro",
                "device_id": 220,
                "device_identifier": "iPhone19,1",
            },
        },
    ]
    insert_documents(docs)


def add_custom():
    """自定义文档"""
    text = input("请输入文档内容:\n> ")
    doc_type = input("文档类型 (firmware/device/tool/tutorial):\n> ")
    name = input("名称 (如 'iPhone 18 Pro' 或 'iOS 28'):\n> ")

    docs = [
        {
            "text": text,
            "metadata": {
                "type": doc_type,
                "name": name,
            },
        },
    ]
    insert_documents(docs)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("用法: python add_to_rag.py [firmware|device|custom]")
        print("  firmware - 添加 iOS 28 固件示例")
        print("  device   - 添加新设备示例")
        print("  custom   - 自定义文档")
        sys.exit(1)

    mode = sys.argv[1]
    if mode == "firmware":
        add_firmware()
    elif mode == "device":
        add_device()
    elif mode == "custom":
        add_custom()
    else:
        print(f"未知模式: {mode}")
