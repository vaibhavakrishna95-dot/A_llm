"""Configuration management for the College LLM assistant."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    college_name: str
    llm_provider: str
    knowledge_base_dir: Path
    top_k: int
    min_score: float
    ollama_base_url: str
    ollama_model: str
    gemini_api_key: str
    gemini_model: str
    openai_api_key: str
    openai_base_url: str
    openai_model: str

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Load settings from `.env` (if present) and process environment."""
        load_dotenv(dotenv_path=env_file or (PROJECT_ROOT / ".env"), override=False)

        raw_kb = os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base")
        kb_path = Path(raw_kb)
        if not kb_path.is_absolute():
            kb_path = PROJECT_ROOT / kb_path

        return cls(
            college_name=os.getenv("COLLEGE_NAME", "Amity University Bengaluru"),
            llm_provider=os.getenv("LLM_PROVIDER", "extractive").strip().lower(),
            knowledge_base_dir=kb_path,
            top_k=max(1, int(os.getenv("TOP_K", "4"))),
            min_score=float(os.getenv("MIN_SCORE", "0.08")),
            ollama_base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "llama3.2"),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
            openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        )
