"""Application configuration and environment management for EduPilot AI.

Security Note:
    API keys are loaded exclusively from environment variables / `.env` and are
    NEVER stored in SQLite, logged, or exposed in UI components.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import dotenv_values

# Resolve project root directory
BASE_DIR = Path(__file__).resolve().parent.parent
ENV_PATH = BASE_DIR / ".env"

DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

SUPPORTED_PROVIDERS: Dict[str, str] = {
    "gemini": "Google Gemini",
    "openai": "OpenAI",
}

SUPPORTED_MODELS: Dict[str, List[str]] = {
    "gemini": [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
    ],
    "openai": [
        "gpt-4o-mini",
        "gpt-4o",
        "gpt-4.1-mini",
        "gpt-4.1",
    ],
}

SUPPORTED_EMBEDDING_MODELS: List[str] = [
    "all-MiniLM-L6-v2",
    "BAAI/bge-small-en-v1.5",
    "paraphrase-MiniLM-L6-v2",
]

SUPPORTED_FILE_TYPES: List[str] = ["pdf", "docx", "txt", "md"]

INSTITUTIONAL_DISCLAIMER = (
    "EduPilot AI is an educational support tool. Its responses may contain errors "
    "and must not replace official university guidance, faculty judgement or "
    "institutional policies. Verify important academic information with "
    "authorised university sources."
)


def _read_setting(name: str, env_values: Dict[str, Optional[str]], default: str) -> str:
    """Resolve non-secret setting from OS environment first, then env_values, then default."""
    raw = os.getenv(name)
    if raw is not None and raw.strip():
        return raw.strip()
    file_val = env_values.get(name)
    if file_val is not None and str(file_val).strip():
        return str(file_val).strip()
    return default


def _parse_int(raw: str, default: int) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _parse_float(raw: str, default: float) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


@dataclass
class AppConfig:
    """Central configuration dataclass for EduPilot AI."""

    app_name: str = "EduPilot AI"
    app_tagline: str = "Intelligent Academic Support. Powered by Evidence."
    app_version: str = "1.0.0"

    # Optional .env file path (set to None in isolated unit tests)
    env_file: Optional[Path] = field(default_factory=lambda: ENV_PATH)

    # Directory & storage paths
    base_dir: Path = BASE_DIR
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    uploads_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "uploads")
    chroma_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "chroma_db")
    sample_data_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "sample_data")
    db_path: Path = field(default_factory=lambda: BASE_DIR / "data" / "edupilot.db")
    evaluation_dir: Path = field(default_factory=lambda: BASE_DIR / "evaluation")
    assets_dir: Path = field(default_factory=lambda: BASE_DIR / "assets")

    # LLM configuration (None sentinels allow clean OS env + env_file resolution in __post_init__)
    llm_provider: Optional[str] = None
    gemini_model: Optional[str] = None
    openai_model: Optional[str] = None
    temperature: Optional[float] = None
    max_output_tokens: int = 1800

    # Embedding & RAG configuration
    embedding_model: Optional[str] = None
    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    top_k: Optional[int] = None
    relevance_threshold: Optional[float] = None
    chroma_collection_name: str = "edupilot_knowledge_base"

    # Governance & upload constraints
    supported_file_types: List[str] = field(default_factory=lambda: list(SUPPORTED_FILE_TYPES))
    max_file_size_mb: Optional[int] = None
    data_retention_days: Optional[int] = None
    ai_disclosure_enabled: bool = True
    human_review_reminder_enabled: bool = True

    def _load_env_file_values(self) -> Dict[str, Optional[str]]:
        if self.env_file is not None and self.env_file.exists():
            return dotenv_values(self.env_file)
        return {}

    def __post_init__(self) -> None:
        env_vals = self._load_env_file_values()

        if self.llm_provider is None:
            self.llm_provider = _read_setting("EDUPILOT_LLM_PROVIDER", env_vals, "gemini").lower()
        else:
            self.llm_provider = self.llm_provider.strip().lower()

        if self.llm_provider not in SUPPORTED_PROVIDERS:
            self.llm_provider = "gemini"

        if self.gemini_model is None:
            self.gemini_model = _read_setting("EDUPILOT_GEMINI_MODEL", env_vals, DEFAULT_GEMINI_MODEL)
        if self.openai_model is None:
            self.openai_model = _read_setting("EDUPILOT_OPENAI_MODEL", env_vals, DEFAULT_OPENAI_MODEL)
        if self.temperature is None:
            self.temperature = _parse_float(_read_setting("EDUPILOT_TEMPERATURE", env_vals, "0.2"), 0.2)

        if self.embedding_model is None:
            self.embedding_model = _read_setting("EDUPILOT_EMBEDDING_MODEL", env_vals, "all-MiniLM-L6-v2")
        if self.chunk_size is None:
            self.chunk_size = _parse_int(_read_setting("EDUPILOT_CHUNK_SIZE", env_vals, "800"), 800)
        if self.chunk_overlap is None:
            self.chunk_overlap = _parse_int(_read_setting("EDUPILOT_CHUNK_OVERLAP", env_vals, "120"), 120)
        if self.top_k is None:
            self.top_k = _parse_int(_read_setting("EDUPILOT_TOP_K", env_vals, "5"), 5)
        if self.relevance_threshold is None:
            self.relevance_threshold = _parse_float(
                _read_setting("EDUPILOT_RELEVANCE_THRESHOLD", env_vals, "0.32"), 0.32
            )
        if self.max_file_size_mb is None:
            self.max_file_size_mb = _parse_int(_read_setting("EDUPILOT_MAX_FILE_SIZE_MB", env_vals, "20"), 20)
        if self.data_retention_days is None:
            self.data_retention_days = _parse_int(_read_setting("EDUPILOT_DATA_RETENTION_DAYS", env_vals, "90"), 90)

        self.ensure_directories()

    def ensure_directories(self) -> None:
        """Create required local storage directories if they do not exist."""
        for path in (
            self.data_dir,
            self.uploads_dir,
            self.chroma_dir,
            self.sample_data_dir,
            self.evaluation_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def active_model(self) -> str:
        if self.llm_provider == "openai":
            return self.openai_model or DEFAULT_OPENAI_MODEL
        return self.gemini_model or DEFAULT_GEMINI_MODEL

    @active_model.setter
    def active_model(self, model_name: str) -> None:
        if self.llm_provider == "openai":
            self.openai_model = model_name
        else:
            self.gemini_model = model_name

    @property
    def max_file_size_bytes(self) -> int:
        return int(self.max_file_size_mb or 20) * 1024 * 1024

    def get_api_key(self, provider: Optional[str] = None) -> Optional[str]:
        """Return API key from OS env or configured env_file without mutating os.environ."""
        target = (provider or self.llm_provider or "gemini").lower()
        env_vals = self._load_env_file_values()

        if target == "gemini":
            key = (
                os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or env_vals.get("GEMINI_API_KEY")
                or env_vals.get("GOOGLE_API_KEY")
                or ""
            )
        elif target == "openai":
            key = os.getenv("OPENAI_API_KEY") or env_vals.get("OPENAI_API_KEY") or ""
        else:
            key = ""

        key = str(key).strip()
        if not key or key.startswith("your_") or key.endswith("_here"):
            return None
        return key

    def is_provider_configured(self, provider: Optional[str] = None) -> bool:
        """Return True if a non-placeholder API key is configured for the provider."""
        return self.get_api_key(provider) is not None

    def to_safe_dict(self) -> Dict[str, object]:
        """Return non-sensitive configuration fields for UI display or diagnostics."""
        return {
            "app_name": self.app_name,
            "app_version": self.app_version,
            "llm_provider": self.llm_provider,
            "active_model": self.active_model,
            "temperature": self.temperature,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "relevance_threshold": self.relevance_threshold,
            "max_file_size_mb": self.max_file_size_mb,
            "data_retention_days": self.data_retention_days,
            "gemini_configured": self.is_provider_configured("gemini"),
            "openai_configured": self.is_provider_configured("openai"),
        }


def get_config() -> AppConfig:
    """Create a fresh AppConfig instance populated from environment variables and .env."""
    return AppConfig()
