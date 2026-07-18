"""
RAG API Endpoints
Provides REST API for RAG knowledge base
"""

from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from ..rag import create_query_interface


# Router
router = APIRouter(prefix="/rag", tags=["RAG"])

# Global query interface instance
_query_interface = None


def get_query_interface():
    """Get or create query interface instance"""
    global _query_interface
    if _query_interface is None:
        try:
            _query_interface = create_query_interface()
        except Exception as e:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to initialize RAG query interface: {str(e)}"
            )
    return _query_interface


# Request/Response Models
class QueryRequest(BaseModel):
    """Query request model"""
    question: str = Field(..., description="查询问题", min_length=1, max_length=1000)
    top_k: Optional[int] = Field(None, description="返回结果数量", ge=1, le=20)


class QueryResponse(BaseModel):
    """Query response model"""
    question: str = Field(..., description="原始问题")
    answer: str = Field(..., description="回答")
    sources: List[Dict[str, Any]] = Field(..., description="来源文档")


class FilteredQueryRequest(BaseModel):
    """Filtered query request model"""
    question: str = Field(..., description="查询问题", min_length=1, max_length=1000)
    filter: Dict[str, Any] = Field(..., description="过滤条件")
    top_k: Optional[int] = Field(None, description="返回结果数量", ge=1, le=20)


class ToolSearchRequest(BaseModel):
    """Tool search request model"""
    query: str = Field(..., description="搜索关键词", min_length=1, max_length=500)
    category: Optional[str] = Field(None, description="分类编码")
    requires_jailbreak: Optional[bool] = Field(None, description="是否需要越狱")
    top_k: Optional[int] = Field(None, description="返回结果数量", ge=1, le=20)


class JailbreakSearchRequest(BaseModel):
    """Jailbreak search request model"""
    query: str = Field(..., description="搜索关键词", min_length=1, max_length=500)
    jailbreak_type: Optional[str] = Field(None, description="越狱类型")
    top_k: Optional[int] = Field(None, description="返回结果数量", ge=1, le=20)


class DeviceSearchRequest(BaseModel):
    """Device search request model"""
    query: str = Field(..., description="搜索关键词", min_length=1, max_length=500)
    device_type: Optional[str] = Field(None, description="设备类型")
    top_k: Optional[int] = Field(None, description="返回结果数量", ge=1, le=20)


class FirmwareSearchRequest(BaseModel):
    """Firmware search request model"""
    query: str = Field(..., description="搜索关键词", min_length=1, max_length=500)
    version: Optional[str] = Field(None, description="固件版本")
    top_k: Optional[int] = Field(None, description="返回结果数量", ge=1, le=20)


class SearchResponse(BaseModel):
    """Search response model"""
    results: List[Dict[str, Any]] = Field(..., description="搜索结果")
    total: int = Field(..., description="结果总数")


# API Endpoints
@router.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """查询知识库"""
    try:
        query_interface = get_query_interface()

        # Update top_k if provided
        if request.top_k:
            query_interface.top_k = request.top_k

        result = query_interface.query(request.question)

        return QueryResponse(
            question=result['question'],
            answer=result['answer'],
            sources=result['sources']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/query/filtered", response_model=QueryResponse)
async def filtered_query(request: FilteredQueryRequest):
    """带过滤条件的查询"""
    try:
        query_interface = get_query_interface()

        # Update top_k if provided
        if request.top_k:
            query_interface.top_k = request.top_k

        result = query_interface.query_with_filter(
            request.question,
            request.filter
        )

        return QueryResponse(
            question=result['question'],
            answer=result['answer'],
            sources=result['sources']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search/tools", response_model=SearchResponse)
async def search_tools(request: ToolSearchRequest):
    """搜索工具"""
    try:
        query_interface = get_query_interface()

        # Update top_k if provided
        if request.top_k:
            query_interface.top_k = request.top_k

        results = query_interface.search_tools(
            query=request.query,
            category=request.category,
            requires_jailbreak=request.requires_jailbreak
        )

        return SearchResponse(
            results=results,
            total=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search/jailbreak", response_model=SearchResponse)
async def search_jailbreak_tools(request: JailbreakSearchRequest):
    """搜索越狱工具"""
    try:
        query_interface = get_query_interface()

        # Update top_k if provided
        if request.top_k:
            query_interface.top_k = request.top_k

        results = query_interface.search_jailbreak_tools(
            query=request.query,
            jailbreak_type=request.jailbreak_type
        )

        return SearchResponse(
            results=results,
            total=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search/devices", response_model=SearchResponse)
async def search_devices(request: DeviceSearchRequest):
    """搜索设备"""
    try:
        query_interface = get_query_interface()

        # Update top_k if provided
        if request.top_k:
            query_interface.top_k = request.top_k

        results = query_interface.search_devices(
            query=request.query,
            device_type=request.device_type
        )

        return SearchResponse(
            results=results,
            total=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/search/firmwares", response_model=SearchResponse)
async def search_firmwares(request: FirmwareSearchRequest):
    """搜索固件"""
    try:
        query_interface = get_query_interface()

        # Update top_k if provided
        if request.top_k:
            query_interface.top_k = request.top_k

        results = query_interface.search_firmwares(
            query=request.query,
            version=request.version
        )

        return SearchResponse(
            results=results,
            total=len(results)
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/categories")
async def get_categories():
    """获取所有分类"""
    try:
        query_interface = get_query_interface()
        categories = query_interface.get_categories()

        return {
            "categories": categories,
            "total": len(categories)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/subcategories/{category_id}")
async def get_subcategories(category_id: int):
    """获取子分类"""
    try:
        query_interface = get_query_interface()
        subcategories = query_interface.get_subcategories(category_id=category_id)

        return {
            "subcategories": subcategories,
            "total": len(subcategories),
            "category_id": category_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health")
async def health_check():
    """健康检查"""
    try:
        query_interface = get_query_interface()
        return {
            "status": "healthy",
            "message": "RAG query interface is ready"
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "message": str(e)
        }
