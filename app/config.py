"""
Apple AI Agent — 配置管理
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from functools import lru_cache

# 始终加载 backend 目录下的 .env
_backend_dir = Path(__file__).parent.parent
_env_file = _backend_dir / ".env"


class Settings(BaseSettings):
    """应用配置，从 .env 文件加载"""

    # App
    APP_NAME: str = "Apple AI Agent"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # LLM - 小米 MiMo
    LLM_API_KEY: str = ""
    LLM_BASE_URL: str = "https://api.xiaomimimo.com/v1"
    LLM_MODEL: str = "mimo-v2.5-pro"
    LLM_TEMPERATURE: float = 0.3

    # Embedding - 硅基流动
    EMBEDDING_API_KEY: str = ""  # 为空则使用 LLM_API_KEY
    EMBEDDING_BASE_URL: str = "https://api.siliconflow.cn/v1"
    EMBEDDING_MODEL: str = "BAAI/bge-m3"

    # MySQL
    MYSQL_HOST: str = "134.175.249.169"
    MYSQL_PORT: int = 3306
    MYSQL_USER: str = "appleagent"
    MYSQL_PASSWORD: str = ""
    MYSQL_DATABASE: str = "appleagent"

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"mysql+aiomysql://{self.MYSQL_USER}:{self.MYSQL_PASSWORD}"
            f"@{self.MYSQL_HOST}:{self.MYSQL_PORT}/{self.MYSQL_DATABASE}"
            f"?charset=utf8mb4"
        )

    # Milvus (本地文件路径，不能叫 MILVUS_URI 会和 pymilvus 内部冲突)
    MILVUS_LOCAL_PATH: str = "./data/milvus.db"
    MILVUS_COLLECTION_NAME: str = "apple_agent_rag"
    MILVUS_DIM: int = 1024  # BAAI/bge-m3 输出维度

    # RAG
    CHUNK_SIZE: int = 500
    CHUNK_OVERLAP: int = 50
    TOP_K: int = 5

    # Session
    SESSION_TTL: int = 86400  # 24 hours
    MAX_HISTORY_ROUNDS: int = 20

    # CORS
    CORS_ORIGINS: list[str] = ["http://localhost:5173", "http://localhost:3000"]

    model_config = {"env_file": str(_env_file), "env_file_encoding": "utf-8"}


@lru_cache
def get_settings() -> Settings:
    return Settings()
