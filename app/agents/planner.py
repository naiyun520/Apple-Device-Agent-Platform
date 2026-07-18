"""
Apple AI Agent — Planner Agent (任务规划与意图路由)
"""
import re
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

from app.config import get_settings

settings = get_settings()

# 关键词规则（前置匹配，优先于 LLM 分类）
TOOLS_KEYWORDS = [
    # 设备名称
    r'iphone', r'ipad', r'ipod', r'mac', r'macbook', r'imac', r'mac mini', r'mac pro',
    r'apple watch', r'aw', r'iwatch', r'airpods', r'apple tv', r'homepod',
    r'苹果手机', r'苹果平板', r'苹果电脑', r'苹果手表', r'苹果耳机',
    # 固件/版本/签名
    r'固件', r'ios', r'ipados', r'macos', r'watchos', r'tvos',
    r'签名', r'签名状态', r'还在签名', r'已关闭签名', r'可降级',
    r'降级', r'刷机', r'重刷', r'恢复', r'更新', r'升级',
    # 越狱
    r'越狱', r'jailbreak', r'checkra1n', r'palera1n', r' Taurine', r'odyssey',
    # 工具/参数
    r'shsh', r'blob', r'ecid', r'udid',
    r'设备型号', r'型号', r'芯片', r'处理器', r'参数', r'配置', r'规格',
    r'最新', r'新款', r'新出', r'有哪些', r'是什么',
    # 教程
    r'怎么弄', r'怎么搞', r'如何', r'教程', r'步骤', r'方法',
]

KNOWLEDGE_KEYWORDS = [
    r'新功能', r'特性', r'功能介绍', r'使用技巧', r'使用方法', r'怎么用',
    r'小白点', r'assistivetouch', r'siri', r'facetime', r'airdrop',
]

DIAGNOSIS_KEYWORDS = [
    r'无法开机', r'开不了机', r'黑屏', r'白苹果', r'重启', r'闪退', r'卡顿',
    r'连接不上', r'无法连接', r'充不进去电', r'耗电快', r'发热',
    r'故障', r'坏了', r'不能用', r'出问题', r'报错', r'错误',
]


def _keyword_match(text: str) -> str | None:
    """关键词前置匹配，命中则直接返回对应意图"""
    text_lower = text.lower()
    
    # 优先匹配 diagnosis（故障类）
    for kw in DIAGNOSIS_KEYWORDS:
        if re.search(kw, text_lower):
            return 'diagnosis'
    
    # 然后匹配 tools（设备/固件/越狱类）
    for kw in TOOLS_KEYWORDS:
        if re.search(kw, text_lower):
            return 'tools'
    
    # 然后匹配 knowledge
    for kw in KNOWLEDGE_KEYWORDS:
        if re.search(kw, text_lower):
            return 'knowledge'
    
    return None


INTENT_PROMPT = """你是一个意图分类器。根据用户输入，判断应该由哪个 Agent 处理。

可选的 Agent 类型:
1. knowledge - 知识检索类问题（iOS 功能介绍、新特性讲解、使用技巧、教程指南等）
2. diagnosis - 故障诊断类问题（设备无法开机、卡顿、闪退、连接问题等）
3. tools - 必须路由到 tools 的情况（以下任一条件满足即可）:
   - 用户提到任何苹果设备名称（iPhone/iPad/Mac/Apple Watch/iPod 等）
   - 用户问"最新"、"新款"、"新出"相关的设备/机型/固件
   - 用户问固件版本、iOS 版本、签名状态、降级、刷机
   - 用户问越狱、越狱工具、越狱兼容性
   - 用户问设备参数、配置、规格、芯片
   - 用户问"是什么"、"有哪些"、"怎么样"且上下文涉及苹果设备
4. general - 仅限完全与苹果设备无关的闲聊（你好、今天天气等）

⚠️ 关键规则:
- "最新设备"、"最新机型"、"最新 iPhone"、"新款" → tools
- "iPhone"、"iPad"、"Mac" 出现在问题中 → tools
- "iOS"、"固件"、"签名"、"降级"、"越狱" 出现 → tools
- 宁可多路由到 tools 也不要漏掉设备相关问题

请只回复一个词: knowledge / diagnosis / tools / general"""


async def route_intent(user_input: str, history: list = None) -> str:
    """分析用户意图，返回对应的 Agent 类型"""
    # 第一步：关键词前置匹配（快速可靠）
    keyword_intent = _keyword_match(user_input)
    if keyword_intent:
        return keyword_intent
    
    # 第二步：LLM 分类（处理模糊/复杂情况）
    llm = ChatOpenAI(
        model=settings.LLM_MODEL,
        temperature=0,
        openai_api_key=settings.LLM_API_KEY,
        base_url=settings.LLM_BASE_URL,
    )

    messages = [SystemMessage(content=INTENT_PROMPT)]

    # 添加最近的对话上下文（最多 3 轮）
    if history:
        for msg in history[-6:]:
            messages.append(msg)

    messages.append(HumanMessage(content=f"用户输入: {user_input}"))

    response = await llm.ainvoke(messages)
    intent = response.content.strip().lower()

    # 验证返回值
    valid_intents = {"knowledge", "diagnosis", "tools", "general"}
    if intent not in valid_intents:
        intent = "general"

    return intent


async def planner_node(state: dict) -> dict:
    """Planner 节点（LangGraph 节点函数）"""
    intent = await route_intent(state["user_input"], state.get("messages", []))
    return {
        "intent": intent,
        "agent_type": intent,
    }
