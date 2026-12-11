from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # LLM (Google Gemini)
    google_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_model: str = ""  # optional backup model used if the primary fails (429/503, ...)
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    llm_timeout_seconds: int = 45

    # Web search
    tavily_api_key: str = ""

    # Infra
    database_url: str = "postgresql://research:research@localhost:5432/research"
    redis_url: str = "redis://localhost:6379/0"

    # App
    upload_dir: str = "./uploads"
    max_upload_mb: int = 25  # per file
    max_files_per_upload: int = 10
    max_docs_per_session: int = 50
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    enable_docs: bool = True  # interactive API docs at /docs; set ENABLE_DOCS=false in production

    # Retrieval / limits
    rag_min_score: float = 0.3  # minimum cosine similarity for a chunk to count as evidence
    runs_per_minute: int = 6  # research runs allowed per session per minute
    # Per client IP as well: a client can invent new session IDs, but not new addresses.
    # Behind a reverse proxy, run uvicorn with --proxy-headers so the real client IP is seen.
    runs_per_minute_per_ip: int = 12
    uploads_per_minute_per_ip: int = 20
    doc_retention_days: int = 30  # uploaded documents older than this are deleted (0 = keep forever)

    # TTLs (seconds)
    web_search_cache_ttl: int = 3600
    session_cache_ttl: int = 60 * 60 * 24 * 7
    run_ttl: int = 60 * 60 * 24

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()