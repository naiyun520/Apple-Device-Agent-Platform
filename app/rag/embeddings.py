"""
Apple AI Agent — Embedding 模型封装

LLM 和 Embedding 可以使用不同的 API 提供商
"""
from langchain_openai import OpenAIEmbeddings
from app.config import get_settings

settings = get_settings()


def get_embedding_model() -> OpenAIEmbeddings:
    """获取 Embedding 模型实例"""
    # Embedding 使用独立的 API Key，默认回退到 LLM_API_KEY
    api_key = settings.EMBEDDING_API_KEY or settings.LLM_API_KEY

    return OpenAIEmbeddings(
        model=settings.EMBEDDING_MODEL,
        openai_api_key=api_key,
        openai_api_base=settings.EMBEDDING_BASE_URL,
    )
