# RAG 知识库模块

将 MySQL 数据库导出文件转换为 RAG（检索增强生成）知识库，基于 Milvus 向量存储。

## 功能概述

1. **SQL 解析** - 解析 MySQL dump 文件，提取表结构和数据
2. **文档生成** - 将数据库数据转换为适合 RAG 的文档格式
3. **向量存储** - 使用 Milvus 存储向量，支持增量插入/删除
4. **查询接口** - 提供自然语言查询接口

## 文件结构

```
backend/app/rag/
├── __init__.py          # 模块初始化
├── sql_to_rag.py        # SQL → RAG 文档转换
├── vectorstore.py       # Milvus 向量存储（Agent 系统用）
├── vector_store.py      # Milvus 向量存储管理器（独立用）
├── query_interface.py   # RAG 查询接口
├── embeddings.py        # Embedding 模型封装
├── retriever.py         # LangChain 检索器
├── document_loader.py   # Markdown/JSON 文档加载器
└── README.md            # 本文档
```

## 快速开始

### 1. 安装依赖

```bash
cd backend
pip install -r requirements.txt
```

### 2. 配置环境变量

编辑 `.env` 文件：

```bash
EMBEDDING_API_KEY=your_siliconflow_api_key
EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1
EMBEDDING_MODEL=BAAI/bge-m3

MILVUS_LOCAL_PATH=./data/milvus.db
MILVUS_COLLECTION_NAME=apple_agent_rag
MILVUS_DIM=1024
```

### 3. 初始化 RAG 知识库

```bash
cd backend
python run_rag.py
```

流程：解析 SQL → 生成 RAG 文档 → 创建 Milvus 向量库

### 4. 增量更新

当苹果发布新固件/新设备时：

1. 更新 MySQL 数据库中的数据
2. 重新运行 `python run_rag.py`，Milvus 会增量插入新文档，不需要全量重建

## 使用方法

### 基本查询

```python
from app.rag import create_query_interface

query_interface = create_query_interface()
result = query_interface.query("有哪些越狱工具？")

print(f"回答: {result['answer']}")
print(f"来源: {result['sources']}")
```

### 分类查询

```python
# 搜索工具
tools = query_interface.search_tools(query="签名工具", category="no-jailbreak")

# 搜索越狱工具
jailbreak_tools = query_interface.search_jailbreak_tools(query="iOS 16 越狱")

# 搜索设备
devices = query_interface.search_devices(query="iPhone 15")

# 搜索固件
firmwares = query_interface.search_firmwares(query="iOS 17.0")
```

### 带过滤查询

```python
result = query_interface.query_with_filter(
    question="有哪些免越狱工具？",
    filter={"type": "tool"}
)
```

## 数据库结构

知识库包含以下数据：

| 表 | 类型 | 说明 |
|---|---|---|
| categories | category | 工具一级分类（越狱、免越狱、美化、描述文件、新玩法） |
| subcategories | subcategory | 工具二级分类 |
| tools | tool | 工具信息（名称、版本、兼容性、风险等级） |
| devices | device | 设备信息（iPhone、iPad 各型号） |
| firmwares | firmware | 固件版本（iOS 版本、签名状态） |
| jailbreak_tools | jailbreak_tool | 越狱工具 |
| device_firmware | device_firmware_summary | 设备固件关联（可刷固件汇总） |

## 输出文件

运行 `run_rag.py` 后生成：

```
backend/data/
├── rag_documents/
│   └── rag_documents.json    # RAG 文档 JSON
├── tutorials/                # 教程 Markdown
└── milvus.db                 # Milvus 本地数据库（运行时生成）
```

## 依赖项

- pymilvus >= 2.4.0
- milvus-lite >= 2.4.0
- langchain
- langchain-openai
- langchain-text-splitters
- sqlparse
