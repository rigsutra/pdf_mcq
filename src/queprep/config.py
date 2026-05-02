from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="QUEPREP_", env_file=".env", extra="ignore")

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3"
    embedding_model: str = "all-mpnet-base-v2"
    use_gpu: bool = False

    chunk_size_words: int = 800
    chunk_overlap_words: int = 150

    data_dir: Path = Path("data")
    uploads_dir: Path = Path("data/uploads")
    jobs_dir: Path = Path("data/jobs")

    ollama_timeout_seconds: Optional[int] = None
    ollama_num_ctx: Optional[int] = None
    max_workers: int = 2
    concept_batch_size: int = 80


settings = Settings()
