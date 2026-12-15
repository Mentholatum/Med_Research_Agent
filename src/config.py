"""配置管理模块：支持从 .env 加载 DeepSeek / OpenAI 兼容配置。"""

from dataclasses import dataclass
import os
from pathlib import Path
from dotenv import load_dotenv


@dataclass(frozen=True)
class ProjectConfig:
    api_key: str
    base_url: str
    model: str
    fast_model: str
    max_retrieve_iters: int = 2
    top_k: int = 4
    temperature: float = 0.1
    data_path: Path = Path("data/sample_papers.json")
    log_dir: Path = Path("logs")


def load_config(require_api_key: bool = True) -> ProjectConfig:
    """加载 .env 配置；单元测试时可设 require_api_key=False。"""
    load_dotenv()

    api_key = os.getenv("LLM_API_KEY", "").strip()
    if require_api_key and (not api_key or api_key == "your_api_key_here"):
        raise ValueError(
            "未检测到有效的 LLM_API_KEY。请在项目根目录复制 env.example 为 .env 并填入有效的 API Key。"
        )

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").strip()
    model = os.getenv("LLM_MODEL", "deepseek-chat").strip()
    fast_model = os.getenv("FAST_LLM_MODEL", model).strip()

    return ProjectConfig(
        api_key=api_key,
        base_url=base_url,
        model=model,
        fast_model=fast_model,
        max_retrieve_iters=int(os.getenv("MAX_RETRIEVE_ITERS", "2")),
        top_k=int(os.getenv("TOP_K", "4")),
        temperature=float(os.getenv("TEMPERATURE", "0.1")),
    )
