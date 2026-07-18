#!/usr/bin/env python3
"""
Run RAG API Server
Starts the FastAPI server with RAG endpoints
"""

import uvicorn
from app.main import app


def main():
    """Main function to start the server"""
    print("=" * 60)
    print("RAG API Server")
    print("=" * 60)
    print("\nStarting server...")
    print("\nAPI Endpoints:")
    print("  - POST /api/rag/query - 查询知识库")
    print("  - POST /api/rag/query/filtered - 带过滤条件的查询")
    print("  - POST /api/rag/search/tools - 搜索工具")
    print("  - POST /api/rag/search/jailbreak - 搜索越狱工具")
    print("  - POST /api/rag/search/devices - 搜索设备")
    print("  - POST /api/rag/search/firmwares - 搜索固件")
    print("  - GET /api/rag/categories - 获取所有分类")
    print("  - GET /api/rag/subcategories/{category_id} - 获取子分类")
    print("  - GET /api/rag/health - 健康检查")
    print("\nAPI Documentation:")
    print("  - Swagger UI: http://localhost:8000/docs")
    print("  - ReDoc: http://localhost:8000/redoc")
    print("\n" + "=" * 60)

    # Start server
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )


if __name__ == '__main__':
    main()
