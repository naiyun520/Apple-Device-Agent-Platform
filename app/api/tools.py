"""
Apple AI Agent — 工具列表 API
"""
from fastapi import APIRouter
from app.tools import device_query, firmware_lookup, tutorial_search, jailbreak_check

router = APIRouter()


@router.get("/list")
async def list_tools():
    """获取所有可用工具"""
    tools = [
        {
            "name": "device_query",
            "description": "查询苹果设备详细信息（型号、芯片、发布日期等）",
            "parameters": {"model": "设备型号，如 iPhone 15 Pro Max"},
        },
        {
            "name": "firmware_lookup",
            "description": "查询 iOS 固件版本信息及签名状态",
            "parameters": {"device": "设备型号", "version": "iOS 版本号（可选）"},
        },
        {
            "name": "tutorial_search",
            "description": "搜索苹果设备相关教程",
            "parameters": {"query": "搜索关键词", "category": "类别（可选）"},
        },
        {
            "name": "jailbreak_check",
            "description": "检查设备越狱兼容性及可用工具",
            "parameters": {"device": "设备型号", "ios_version": "iOS 版本"},
        },
    ]
    return {"tools": tools}


@router.post("/device_query")
async def query_device(model: str):
    """查询设备信息"""
    result = await device_query.device_query(model)
    return result


@router.post("/firmware_lookup")
async def lookup_firmware(device: str, version: str = None):
    """查询固件信息"""
    result = await firmware_lookup.firmware_lookup(device, version)
    return result


@router.post("/tutorial_search")
async def search_tutorials(query: str, category: str = None):
    """搜索教程"""
    result = await tutorial_search.tutorial_search(query, category)
    return result


@router.post("/jailbreak_check")
async def check_jailbreak(device: str, ios_version: str):
    """检查越狱兼容性"""
    result = await jailbreak_check.jailbreak_check(device, ios_version)
    return result
