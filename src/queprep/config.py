from pathlib import Path
from typing import Literal, Optional

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="QUEPREP_",
        env_file=".env",
        extra="ignore",
        populate_by_name=True,
    )

    # LLM backend: ollama, openai, openrouter, gemini, anthropic/claude,
    # krutrim, cerebras, or openai_compat for a custom OpenAI-compatible URL.
    llm_backend: Literal[
        "ollama",
        "openai_compat",
        "openai",
        "openrouter",
        "gemini",
        "anthropic",
        "claude",
        "krutrim",
        "cerebras",
    ] = "ollama"
    llm_model: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_LLM_MODEL", "LLM_MODEL"),
    )
    llm_model_pool: Optional[str] = Field(
        default=None,
        description="Comma-separated list of models to try in order (e.g., 'model1,model2')",
    )
    llm_timeout_seconds: Optional[int] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_LLM_TIMEOUT_SECONDS", "LLM_TIMEOUT_SECONDS"),
    )
    llm_max_tokens: Optional[int] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_LLM_MAX_TOKENS", "LLM_MAX_TOKENS"),
    )
    llm_min_request_interval_seconds: float = Field(
        default=0.0,
        validation_alias=AliasChoices(
            "QUEPREP_LLM_MIN_REQUEST_INTERVAL_SECONDS",
            "LLM_MIN_REQUEST_INTERVAL_SECONDS",
        ),
    )

    # Ollama settings (used when llm_backend = "ollama")
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    ollama_timeout_seconds: Optional[int] = None
    ollama_num_ctx: int = 4096

    # Generic OpenAI-compatible settings (used when llm_backend = "openai_compat")
    llm_api_url: Optional[str] = None
    llm_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_LLM_API_KEY", "LLM_API_KEY"),
    )

    # Provider-specific settings. Bare provider key names are also accepted
    # in .env so existing OPENAI_API_KEY / ANTHROPIC_API_KEY setups work.
    openai_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_OPENAI_API_KEY", "OPENAI_API_KEY"),
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias=AliasChoices("QUEPREP_OPENAI_BASE_URL", "OPENAI_BASE_URL"),
    )

    krutrim_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "QUEPREP_KRUTRIM_API_KEY",
            "KRUTRIM_CLOUD_API_KEY",
            "KRUTRIM_API_KEY",
        ),
    )
    krutrim_base_url: str = Field(
        default="https://api.krutrim.cloud",
        validation_alias=AliasChoices(
            "QUEPREP_KRUTRIM_BASE_URL",
            "KRUTRIM_CLOUD_API_URL",
            "KRUTRIM_API_URL",
        ),
    )

    cerebras_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "QUEPREP_CEREBRAS_API_KEY",
            "CEREBRAS_API_KEY",
        ),
    )
    cerebras_base_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices(
            "QUEPREP_CEREBRAS_BASE_URL",
            "CEREBRAS_API_URL",
        ),
    )

    openrouter_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_OPENROUTER_API_KEY", "OPENROUTER_API_KEY"),
    )
    openrouter_base_url: str = Field(
        default="https://openrouter.ai/api/v1",
        validation_alias=AliasChoices("QUEPREP_OPENROUTER_BASE_URL", "OPENROUTER_BASE_URL"),
    )
    openrouter_site_url: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_OPENROUTER_SITE_URL", "OPENROUTER_SITE_URL"),
    )
    openrouter_app_name: str = Field(
        default="PDF QuePRep",
        validation_alias=AliasChoices("QUEPREP_OPENROUTER_APP_NAME", "OPENROUTER_APP_NAME"),
    )

    gemini_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    google_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_GOOGLE_API_KEY", "GOOGLE_API_KEY"),
    )
    gemini_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta/openai",
        validation_alias=AliasChoices("QUEPREP_GEMINI_BASE_URL", "GEMINI_BASE_URL"),
    )

    anthropic_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY"),
    )
    claude_api_key: Optional[str] = Field(
        default=None,
        validation_alias=AliasChoices("QUEPREP_CLAUDE_API_KEY", "CLAUDE_API_KEY"),
    )
    anthropic_base_url: str = Field(
        default="https://api.anthropic.com/v1",
        validation_alias=AliasChoices("QUEPREP_ANTHROPIC_BASE_URL", "ANTHROPIC_BASE_URL"),
    )
    anthropic_version: str = Field(
        default="2023-06-01",
        validation_alias=AliasChoices("QUEPREP_ANTHROPIC_VERSION", "ANTHROPIC_VERSION"),
    )

    embedding_model: str = "all-mpnet-base-v2"
    use_gpu: bool = False

    chunk_size_words: int = 450
    chunk_overlap_words: int = 80

    data_dir: Path = Path("data")
    uploads_dir: Path = Path("data/uploads")
    jobs_dir: Path = Path("data/jobs")

    max_workers: int = 2
    concept_batch_size: int = 80
    retrieval_chunks: int = 1
    max_mcq_concepts: Optional[int] = None
    mcq_generation_mode: Literal["full", "fast"] = "full"


settings = Settings()
