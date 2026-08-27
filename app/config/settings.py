import logging
import os
from functools import lru_cache
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables from app/.env
load_dotenv(dotenv_path="./.env")


def setup_logging():
    """Configure basic logging for the application."""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
    )


class GeminiSettings(BaseModel):
    """Settings for the Google Gemini LLM provider (free tier)."""

    api_key: Optional[str] = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY"))
    default_model: str = Field(default="gemini-3.6-flash")
    temperature: float = 0.0
    max_tokens: int = 1024


class EmbeddingSettings(BaseModel):
    """Settings for the local, open-source embedding model.

    Uses fastembed (ONNX runtime, no torch/GPU needed, small download),
    runs on CPU, no API key required. This keeps the demo free to run
    end-to-end with only a Gemini key needed for the generation step.
    """

    model_name: str = Field(default="BAAI/bge-small-en-v1.5")
    embedding_dimensions: int = 384


class DatabaseSettings(BaseModel):
    """PostgreSQL connection settings."""

    service_url: str = Field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", "postgres://postgres:password@localhost:5432/postgres"
        )
    )


class VectorStoreSettings(BaseModel):
    """Settings for the vector table."""

    table_name: str = "embeddings"


class Settings(BaseModel):
    """Main settings class combining all sub-settings."""

    gemini: GeminiSettings = Field(default_factory=GeminiSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)


@lru_cache()
def get_settings() -> Settings:
    """Create and return a cached instance of the Settings."""
    settings = Settings()
    setup_logging()
    return settings
