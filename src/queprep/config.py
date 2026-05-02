from pathlib import Path
from typing import Literal, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QUEPREP_", env_file=".env", extra="ignore")

    # ── LLM backend ─────────────────────────────────────────────────────────
    # "ollama"        → local Ollama (default)
    # "openai_compat" → any OpenAI-compatible server, e.g. Colab + ngrok
    llm_backend: Literal["ollama", "openai_compat"] = "ollama"

    # Ollama settings (used when llm_backend = "ollama")
    ollama_base_url: str = "http://localhost:11434"

    # OpenAI-compat settings (used when llm_backend = "openai_compat")
    # Set QUEPREP_LLM_API_URL to the ngrok/tunnel URL from Colab
    llm_api_url: Optional[str] = None
    llm_api_key: str = "dummy"

    ollama_model: str = "qwen2.5:3b"
    embedding_model: str = "all-mpnet-base-v2"
    use_gpu: bool = False

    chunk_size_words: int = 450
    chunk_overlap_words: int = 80

    data_dir: Path = Path("data")
    uploads_dir: Path = Path("data/uploads")
    jobs_dir: Path = Path("data/jobs")

    ollama_timeout_seconds: Optional[int] = None
    ollama_num_ctx: int = 4096
    max_workers: int = 2
    concept_batch_size: int = 80
    retrieval_chunks: int = 1


settings = Settings()
