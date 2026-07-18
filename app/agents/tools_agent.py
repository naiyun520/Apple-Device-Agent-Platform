"""
Apple AI Agent — Tools Agent (带 ToolMessage 错误处理 + 重试)
"""
import logging
from typing import AsyncGenerator, Union
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, ToolMessage

from app.config import get_settings
from app.tools.device_query import device_query_tool
from app.tools.firmware_lookup import firmware_lookup_tool
from app.tools.tutorial_search import tutorial_search_tool
from app.tools.jailbreak_check import jailbreak_check_tool

logger = logging.getLogger(__name__)

settings = get_settings()

TOOLS_PROMPT = """你是 Apple AI Agent 的工具调用专家。

你可以使用以下工具:

1. device_query_tool - 查询设备详细信息（参数: model）
2. firmware_lookup_tool - 查询固件版本和签名状态（参数: device, version 可选）
3. tutorial_search_tool - 搜索教程（参数: query）
4. jailbreak_check_tool - 检查越狱兼容性（参数: device, ios_version）

调用示例:

用户问: "iPhone 15 Pro 能降到哪个版本？"
→ {{"name": "firmware_lookup_tool", "arguments": {{"device": "iPhone 15 Pro"}}}}

用户问: "最新设备是什么？" 或 "最新的机型有哪些？" 或 "现在最新 iPhone"
→ {{"name": "device_query_tool", "arguments": {{"model": "iPhone"}}}}

用户问: "iOS 18.2 有什么新功能？"
→ {{"name": "tutorial_search_tool", "arguments": {{"query": "iOS 18.2 新功能"}}}}

用户问: "iPhone 12 iOS 16.5 能越狱吗？"
→ {{"name": "jailbreak_check_tool", "arguments": {{"device": "iPhone 12", "ios_version": "16.5"}}}}

重要规则:
- 调用工具时，arguments 必须包含所有必填参数
- 用户问"最新设备/机型"时，调用 device_query_tool，model 填 "iPhone" 或 "iPad" 等设备类型
- 如果用户没有提供足够信息，先回复文字询问用户，不要调用工具
- 不要传空的 arguments {{}}"""

# 可用工具列表
TOOLS = [device_query_tool, firmware_lookup_tool, tutorial_search_tool, jailbreak_check_tool]

# 工具名称到函数的映射
TOOL_MAP = {
    "device_query_tool": device_query_tool,
    "firmware_lookup_tool": firmware_lookup_tool,
    "tutorial_search_tool": tutorial_search_tool,
    "jailbreak_check_tool": jailbreak_check_tool,
}

# 最大重试次数
MAX_RETRIES = 2


async def tools_node(
    user_input: str,
    history: list = None,
    stream: bool = False,
) -> Union[dict, AsyncGenerator]:
    """Tools Agent 节点（带 ToolMessage 错误处理 + 重试）"""

    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        openai_api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        streaming=stream,
    ).bind_tools(TOOLS)

    messages = [SystemMessage(content=TOOLS_PROMPT)]
    if history:
        messages.extend(history[-6:])
    messages.append(HumanMessage(content=user_input))

    tool_calls_info = []

    # 执行循环（支持重试）
    for attempt in range(MAX_RETRIES + 1):
        response = await llm.ainvoke(messages)

        # 没有工具调用，直接返回文字
        if not response.tool_calls:
            if stream:
                yield {"type": "token", "content": response.content}
            yield {"answer": response.content, "tool_calls": tool_calls_info}
            return

        # 有工具调用，执行
        all_success = True
        messages.append(response)  # 添加 AIMessage（带 tool_calls）

        for tc in response.tool_calls:
            tool_name = tc.get("name", "unknown")
            tool_args = tc.get("args", {})
            tool_call_id = tc.get("id", "")

            # 流式模式：先通知前端"开始调用工具"
            if stream:
                yield {
                    "type": "tool_call_start",
                    "tool_name": tool_name,
                    "tool_input": tool_args,
                }

            result = _execute_tool(tool_name, tool_args)

            if result.get("error"):
                all_success = False
                error_content = (
                    f"工具调用失败: {result['output']}\n\n"
                    f"请从用户问题中提取正确参数后重新调用工具。"
                )
                messages.append(ToolMessage(
                    content=error_content,
                    tool_call_id=tool_call_id,
                ))
                tool_calls_info.append({
                    "tool": tool_name,
                    "input": tool_args,
                    "output": error_content,
                    "error": True,
                })
            else:
                messages.append(ToolMessage(
                    content=result["output"],
                    tool_call_id=tool_call_id,
                ))
                tool_calls_info.append({
                    "tool": tool_name,
                    "input": tool_args,
                    "output": result["output"],
                })

            # 流式模式：通知前端"工具调用完成"
            if stream:
                yield {
                    "type": "tool_call",
                    "tool_name": tool_name,
                    "tool_input": tool_args,
                    "tool_output": tool_calls_info[-1]["output"],
                }

        # 如果全部成功，跳出重试循环
        if all_success:
            break

    # 所有工具执行完毕，让 LLM 生成最终回答
    final_messages = messages + [
        HumanMessage(content="请基于以上工具返回的结果，生成清晰的回答。如果工具调用失败，请用文字询问用户补充信息。")
    ]

    if stream:
        # 流式生成最终回答
        async for chunk in llm.astream(final_messages):
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
        yield {"answer": "", "tool_calls": tool_calls_info}
    else:
        final_response = await llm.ainvoke(final_messages)
        yield {"answer": final_response.content, "tool_calls": tool_calls_info}


def _execute_tool(tool_name: str, tool_args: dict) -> dict:
    """执行工具调用"""
    tool_func = TOOL_MAP.get(tool_name)
    if not tool_func:
        logger.error(f"[Tool] 工具不存在: {tool_name}")
        return {
            "tool": tool_name,
            "input": tool_args,
            "output": f"工具 {tool_name} 不存在",
            "error": True,
        }

    logger.info(f"[Tool] 开始调用工具: {tool_name}, 参数: {tool_args}")

    try:
        result = tool_func.invoke(tool_args or {})
        result_str = str(result)
        logger.info(f"[Tool] 工具调用成功: {tool_name}, 结果长度: {len(result_str)}")
        return {
            "tool": tool_name,
            "input": tool_args,
            "output": result_str,
        }
    except Exception as e:
        import traceback
        error_msg = str(e)
        logger.error(f"[Tool] 工具调用失败: {tool_name}, 参数: {tool_args}")
        logger.error(f"[Tool] 错误信息: {error_msg}")
        logger.error(f"[Tool] 堆栈跟踪:\n{traceback.format_exc()}")

        # 提取 Pydantic 验证错误的关键信息
        if "Field required" in error_msg:
            if "device" in error_msg:
                error_msg = "缺少必要参数 'device'（设备型号）。请从用户问题中提取设备型号。"
            elif "model" in error_msg:
                error_msg = "缺少必要参数 'model'（设备型号）。请从用户问题中提取设备型号。"
            elif "query" in error_msg:
                error_msg = "缺少必要参数 'query'（搜索关键词）。请从用户问题中提取关键词。"
            elif "ios_version" in error_msg:
                error_msg = "缺少必要参数 'ios_version'（iOS 版本号）。请从用户问题中提取版本号。"

        return {
            "tool": tool_name,
            "input": tool_args,
            "output": error_msg,
            "error": True,
        }
