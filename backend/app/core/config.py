import logging
import os
os.environ["GRPC_DNS_RESOLVER"] = "native"

from datetime import timedelta
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


logger = logging.getLogger(__name__)
_DEV_SECRET_PLACEHOLDER = "dev-secret-key-change-in-production-must-be-32-chars"
_DEV_DEFAULT_ORIGINS = ["http://localhost:3000"]

DEPRECATED_LLM_MODELS: dict[str, str] = {
    "gemini-1.5-flash": "deprecated; migrate to gemini-3.8-flash",
    "gemini-1.5-pro": "deprecated; migrate to gemini-3.8-flash or gemini-2.5-pro",
    "gemini-2.0-flash": "shut down on 2026-06-01; migrate to gemini-3.8-flash",
    "gemini-2.0-flash-lite": "shut down on 2026-06-01; migrate to gemini-3.5-flash-lite",
    "gemini-2.5-flash": "deprecated on 2026-12-01 (auto-routes to gemini-3.5-flash-lite); migrate to gemini-3.8-flash",
    "gemini-3.6-flash": "restricted for new/inactive projects and scheduled for shutdown on 2027-01-28; migrate to gemini-3.8-flash",
}


def get_deprecated_model_warning(model_name: str) -> Optional[str]:
    """Return a deprecation warning message if model_name is deprecated/scheduled for shutdown."""
    key = (model_name or "").strip().lower()
    return DEPRECATED_LLM_MODELS.get(key)


def _normalize_and_validate_origin(origin: str) -> Optional[str]:
    """Normalize and validate an HTTP/HTTPS CORS origin (scheme://host[:port])."""
    cleaned = origin.strip().rstrip("/")
    if not cleaned:
        return None
    if any(ch.isspace() for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
        port = parsed.port
    except ValueError:
        return None

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        return None
    if not parsed.netloc or not parsed.hostname:
        return None
    if parsed.username is not None or parsed.password is not None:
        return None
    if parsed.path or parsed.query or parsed.fragment:
        return None

    host = parsed.hostname.lower()
    if "*" in host:
        return None
    if ":" in host:  # IPv6 literal
        host = f"[{host}]"
    netloc = f"{host}:{port}" if port is not None else host
    return f"{scheme}://{netloc}"


class Settings(BaseSettings):
    """
    Centralised application configuration loaded from environment variables.
    Supports Render deployment environment variables and local development.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )

    # ── Application ───────────────────────────────────────────────────────────
    PROJECT_NAME: str = "HalluciSense"
    VERSION: str = "1.0.0"
    API_V1_STR: str = "/api/v1"
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    ENABLE_TRACING: bool = True
    ENABLE_DEBUG_API: bool = True
    ENABLE_STARTUP_WARMUP: bool = False
    TOKENIZERS_PARALLELISM: bool = False

    # ── Volume & Directory Paths ──────────────────────────────────────────────
    DATA_VOLUME_DIR: str = "/tmp/hallucisense"
    HF_HOME: str = "/app/.cache/huggingface"
    TRANSFORMERS_CACHE: str = "/app/.cache/huggingface"
    TRACE_DIR: str = "/tmp/hallucisense/traces"
    MODEL_DIR: str = "/tmp/hallucisense/models"
    FAISS_DIR: str = "/tmp/hallucisense/faiss"

    # ── Memory & Concurrency Guard Settings ──────────────────────────────────
    HALLUCISENSE_MEMORY_LIMIT_MB: int = 2048
    HALLUCISENSE_MEMORY_GUARD_MB: int = 1500
    MAX_CONCURRENT_ANALYSES: int = 2

    # ── Security ──────────────────────────────────────────────────────────────
    SECRET_KEY: str = _DEV_SECRET_PLACEHOLDER
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 120
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    @model_validator(mode="after")
    def validate_production_config(self) -> "Settings":
        env_val = (os.getenv("ENVIRONMENT") or self.APP_ENV or "").lower()
        if env_val == "production":
            if (
                not self.SECRET_KEY
                or self.SECRET_KEY == _DEV_SECRET_PLACEHOLDER
                or len(self.SECRET_KEY) < 32
            ):
                raise ValueError(
                    "SECRET_KEY must be set to a strong non-default secret (>=32 chars) in production."
                )
            if self.DATABASE_URL.startswith("sqlite") and not self.ALLOW_SQLITE_IN_PRODUCTION:
                raise ValueError(
                    "DATABASE_URL must point to PostgreSQL in production (ephemeral SQLite is disallowed "
                    "unless ALLOW_SQLITE_IN_PRODUCTION=true is explicitly set)."
                )
        return self

    # ── CORS ──────────────────────────────────────────────────────────────────
    ALLOWED_ORIGINS: Optional[str] = None
    CORS_ORIGINS: str = ""

    @field_validator("CORS_ORIGINS", mode="before")
    @classmethod
    def parse_cors_origins(cls, v: Optional[str]) -> str:
        return "" if v is None else v

    def get_cors_origins(self) -> List[str]:
        if self.ALLOWED_ORIGINS is not None and self.ALLOWED_ORIGINS.strip():
            raw = self.ALLOWED_ORIGINS
        elif self.CORS_ORIGINS and self.CORS_ORIGINS.strip():
            raw = self.CORS_ORIGINS
        else:
            return [] if self.is_production else list(_DEV_DEFAULT_ORIGINS)

        if raw.strip() == "*":
            if self.is_production:
                logger.warning("Wildcard CORS origin '*' rejected in production configuration.")
                return []
            return ["*"]

        normalized: List[str] = []
        seen = set()
        for entry in raw.split(","):
            candidate = entry.strip()
            if not candidate:
                continue
            if candidate == "*":
                logger.warning("Wildcard CORS origin entry ignored; explicit origins are required.")
                continue
            valid = _normalize_and_validate_origin(candidate)
            if valid is None:
                logger.warning("Invalid CORS origin entry ignored.")
                continue
            if valid not in seen:
                seen.add(valid)
                normalized.append(valid)

        return normalized

    # ── Database ──────────────────────────────────────────────────────────────
    DATABASE_URL: str = "sqlite+aiosqlite:///./hallucisense.db"
    DATABASE_URL_SYNC: str = "sqlite:///./hallucisense.db"
    ALLOW_SQLITE_IN_PRODUCTION: bool = False

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def normalize_async_db_url(cls, v: str) -> str:
        if not v:
            return "sqlite+aiosqlite:///./hallucisense.db"
        if v.startswith("postgres://"):
            v = v.replace("postgres://", "postgresql+asyncpg://", 1)
        elif v.startswith("postgresql://") and "+asyncpg" not in v:
            v = v.replace("postgresql://", "postgresql+asyncpg://", 1)
        # asyncpg expects ssl= rather than psycopg's sslmode=
        if "+asyncpg" in v and "sslmode=" in v:
            v = v.replace("sslmode=", "ssl=")
        return v
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_POOL_TIMEOUT: int = 30

    # ── Redis ─────────────────────────────────────────────────────────────────
    REDIS_URL: str = "redis://localhost:6379/0"
    CELERY_BROKER_URL: str = "redis://localhost:6379/1"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/2"

    # ── AI Providers ─────────────────────────────────────────────────────────
    GEMINI_API_KEY: str = ""
    OPENAI_API_KEY: str = ""
    DEFAULT_LLM_PROVIDER: str = "gemini"
    DEFAULT_LLM_MODEL: str = "gemini-3.8-flash"

    # ── Rate Limiting ─────────────────────────────────────────────────────────
    RATE_LIMIT_PER_MINUTE: int = 100
    AUTH_RATE_LIMIT_PER_MINUTE: int = 20

    # ── HalluciSense Engine ──────────────────────────────────────────────────
    ALPHA_FACTUAL_ERROR: float = 0.45
    BETA_CONFIDENCE_GAP: float = 0.30
    GAMMA_CONSISTENCY_FAILURE: float = 0.25
    VERIFIED_THRESHOLD: float = 0.35
    HALLUCINATED_THRESHOLD: float = 0.65
    MIN_TOKEN_PROBABILITY: float = 1e-5

    # ── Gemini Provider & Optimization Config ───────────────────────────────
    GEMINI_QUEUE_SIZE: int = 100
    GEMINI_STREAM_TIMEOUT: float = 15.0
    GEMINI_MAX_RETRIES: int = 2
    GEMINI_GENERATION_TIMEOUT: float = 30.0
    GEMINI_MAX_BACKOFF: float = 8.0

    # ── LLM Call Optimization & Architectural Controls ───────────────────────
    ENABLE_SELF_CONSISTENCY: bool = True
    MAX_SELF_CONSISTENCY_SAMPLES: int = 5
    ENABLE_AUTOMATIC_CORRECTION: bool = False
    H_SCORE_CORRECTION_THRESHOLD: float = 0.65
    ENABLE_FALLBACK_MODELS: bool = False
    ENABLE_REQUEST_CACHE: bool = True
    HALLUCISENSE_ENABLE_RERANKER: bool = False

    # ── PR 3 Experimental NLI Hardening Flags (DEFAULT OFF) ──────────────────
    # Thresholds selected on separate dev split (backend/tests/fixtures/pr3_dev_claims.json).
    NLI_SENTENCE_PREMISE_SELECTION: bool = False
    NLI_PREMISE_TOP_K: int = 3
    NLI_RELEVANCE_GATE: bool = False
    NLI_MIN_SENTENCE_RELEVANCE: float = 0.50
    NLI_REQUIRE_MULTI_SOURCE_CONTRADICTION: bool = False
    # Uncalibrated heuristic: mean pairwise Jaccard >= 0.98 in pillar3_consistency.py
    # has NOT been validated against a labeled multi-sample dataset (see PR 3).
    P3_CHECK_SAMPLE_DISPERSION: bool = False

    @property
    def is_production(self) -> bool:
        return (os.getenv("ENVIRONMENT") or self.APP_ENV or "").lower() == "production"

    @property
    def access_token_delta(self) -> timedelta:
        return timedelta(minutes=self.ACCESS_TOKEN_EXPIRE_MINUTES)

    @property
    def refresh_token_delta(self) -> timedelta:
        return timedelta(days=self.REFRESH_TOKEN_EXPIRE_DAYS)

    def get_resolved_trace_dir(self) -> Path:
        """Resolve trace directory: check /data/traces or fallback to project traces/."""
        data_traces = Path("/data/traces")
        if data_traces.parent.exists():
            data_traces.mkdir(parents=True, exist_ok=True)
            return data_traces
        
        base_dir = Path(__file__).resolve().parent.parent.parent
        local_traces = base_dir / "traces"
        local_traces.mkdir(parents=True, exist_ok=True)
        return local_traces


settings = Settings()
