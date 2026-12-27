from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sarvam AI
    sarvam_api_key: str = ""
    sarvam_stt_model: str = "saaras:v4"
    sarvam_stt_language: str = "te-IN"
    sarvam_stt_mode: str = "codemix"
    sarvam_tts_model: str = "bulbul:v4-flash"
    sarvam_tts_speaker: str = "kavitha_te_conversation"
    sarvam_tts_language: str = "te-IN"

    # Groq LLM
    groq_api_key: str = ""
    groq_model: str = "openai/gpt-oss-20b"
    llm_provider: str = "groq"

    # Voice Providers
    stt_provider: str = "sarvam"
    tts_provider: str = "sarvam"

    # Web Search / Research (Phase 3)
    search_provider: str = "tavily"
    tavily_api_key: str = ""

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/matsya_aasara"

    # Server
    backend_host: str = "0.0.0.0"
    backend_port: int = 8000
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    duplicate_transcript_window_sec: float = 3.0

    # Security & Persistence Resilience
    auth_secret: str = "dev-local-auth-secret-change-in-production"
    reviewer_passcode: str = ""
    allow_in_memory_fallback: bool = False
    research_timeout_sec: float = 10.0
    tavily_timeout_sec: float = 8.0
    ingestion_timeout_sec: float = 10.0

    def has_sarvam_key(self) -> bool:
        key = self.sarvam_api_key.strip()
        return bool(key) and key != "your_sarvam_api_key_here"

    def has_groq_key(self) -> bool:
        key = self.groq_api_key.strip()
        return bool(key) and key != "your_groq_api_key_here"

    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
