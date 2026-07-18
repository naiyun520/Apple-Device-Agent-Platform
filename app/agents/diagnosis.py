"""
Apple AI Agent — Diagnosis Agent (故障诊断)
"""
from typing import AsyncGenerator, Union
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.tools import tool

from app.config import get_settings

settings = get_settings()

DIAGNOSIS_PROMPT = """你是 Apple AI Agent 的故障诊断专家。你的任务是帮助用户诊断和解决苹果设备问题。

诊断流程:
1. 了解问题的具体表现（症状）
2. 询问设备型号和 iOS 版本
3. 根据症状分析可能的原因
4. 提供分步解决方案
5. 如果问题严重，建议联系 Apple 支持

常见故障类别:
- 开机/关机问题
- 屏幕显示问题
- 电池/充电问题
- 网络连接问题
- 应用崩溃/卡顿
- 系统更新问题
- 存储空间问题
- 音频/摄像头问题

⚠️ 工具调用规则:
你可以使用 get_troubleshooting_steps 工具获取故障排除步骤。
- 必填参数: issue (问题描述), device (设备型号，默认 iPhone)
- 如果用户没有说清楚问题，先反问了解症状
- 绝对不允许传空参数调用工具

请用清晰的步骤格式回复，让用户容易跟随操作。"""


@tool
def get_troubleshooting_steps(issue: str, device: str = "iPhone") -> str:
    """获取故障排除步骤"""
    # 预置的故障排除方案
    solutions = {
        "无法开机": f"""## {device} 无法开机 排除步骤:

1. **检查电量**: 连接充电器，等待 15-30 分钟后再尝试开机
2. **强制重启**:
   - iPhone 8 及以上: 快速按下音量+，快速按下音量-，然后长按侧边按钮
   - iPhone 7: 同时长按音量-和侧边按钮
   - iPhone 6s 及以下: 同时长按 Home 和顶部按钮
3. **连接 iTunes/Finder**: 使用电脑尝试恢复
4. **检查硬件**: 如果以上方法无效，可能是硬件问题，建议送修

> 注意: 强制重启不会丢失数据""",
        "卡顿": f"""## {device} 卡顿解决方案:

1. **清理存储空间**: 设置 → 通用 → iPhone 存储空间，删除不需要的应用和文件
2. **关闭后台刷新**: 设置 → 通用 → 后台 App 刷新
3. **重启设备**: 长按电源键，滑动关机后重新开机
4. **更新系统**: 设置 → 通用 → 软件更新
5. **重置所有设置**: 设置 → 通用 → 传输或还原 iPhone → 还原 → 还原所有设置
6. **检查电池健康**: 设置 → 电池 → 电池健康与充电""",
        "闪退": f"""## 应用闪退解决方案:

1. **更新应用**: App Store → 点击头像 → 检查待更新
2. **强制关闭并重启**: 从多任务界面关闭应用，重新打开
3. **卸载重装**: 长按应用图标 → 移除 App → 重新安装
4. **检查存储空间**: 确保设备有足够可用空间
5. **更新 iOS**: 设置 → 通用 → 软件更新
6. **联系开发者**: 如果特定应用持续闪退，联系应用开发者""",
        "无法充电": f"""## {device} 无法充电排查:

1. **检查充电线和适配器**: 尝试使用其他 Lightning/USB-C 线
2. **清洁充电口**: 使用牙签或压缩空气清理 Lightning/USB-C 接口
3. **检查电源插座**: 尝试其他插座
4. **重启设备**: 长按电源键重启
5. **检查优化充电**: 设置 → 电池 → 电池健康与充电 → 关闭优化充电
6. **温度检查**: 设备温度过高或过低都会影响充电""",
    }

    for key, solution in solutions.items():
        if key in issue:
            return solution

    return f"""## {device} 故障诊断:

您描述的问题: {issue}

建议的排查步骤:
1. 重启设备
2. 检查系统更新 (设置 → 通用 → 软件更新)
3. 检查存储空间是否充足
4. 尝试重置所有设置 (不会丢失数据)
5. 如果问题持续，联系 Apple 支持: https://support.apple.com"""


async def diagnosis_node(
    user_input: str,
    history: list = None,
    stream: bool = False,
) -> Union[dict, AsyncGenerator]:
    """Diagnosis Agent 节点"""

    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        openai_api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
        streaming=stream,
    ).bind_tools([get_troubleshooting_steps])

    messages = [SystemMessage(content=DIAGNOSIS_PROMPT)]
    if history:
        messages.extend(history[-6:])
    messages.append(HumanMessage(content=user_input))

    tool_calls_info = []

    if stream:
        # 流式输出
        async for chunk in llm.astream(messages):
            if chunk.tool_calls:
                for tc in chunk.tool_calls:
                    try:
                        args = tc.get("args", {})
                        if not args:
                            args = {"issue": user_input, "device": "iPhone"}
                        result = get_troubleshooting_steps.invoke(args)
                    except Exception as e:
                        result = f"工具执行失败: {str(e)}"
                    tool_calls_info.append({
                        "tool": "get_troubleshooting_steps",
                        "input": tc.get("args", {}),
                        "output": result,
                    })
                    yield {"type": "tool_call", "tool_name": "get_troubleshooting_steps", "tool_input": tc.get("args", {})}
            if chunk.content:
                yield {"type": "token", "content": chunk.content}
    else:
        # 非流式输出
        response = await llm.ainvoke(messages)

        # 处理工具调用
        if response.tool_calls:
            for tc in response.tool_calls:
                try:
                    args = tc.get("args", {})
                    if not args:
                        args = {"issue": user_input, "device": "iPhone"}
                    result = get_troubleshooting_steps.invoke(args)
                except Exception as e:
                    result = f"工具执行失败: {str(e)}"
                tool_calls_info.append({
                    "tool": "get_troubleshooting_steps",
                    "input": tc.get("args", {}),
                    "output": result,
                })
            # 让 LLM 基于工具结果生成最终回答
            messages.append(response)
            messages.append(HumanMessage(content=f"工具返回结果: {tool_calls_info[-1]['output']}\n请基于此生成最终诊断报告。"))
            final_response = await llm.ainvoke(messages)
            yield {"answer": final_response.content, "tool_calls": tool_calls_info}
        else:
            yield {"answer": response.content, "tool_calls": tool_calls_info}
