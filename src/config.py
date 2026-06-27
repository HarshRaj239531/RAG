import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field

class Settings(BaseSettings):
    # API Keys
    google_api_key: str = Field(default="", validation_alias="GOOGLE_API_KEY")
    openai_api_key: str = Field(default="", validation_alias="OPENAI_API_KEY")

    # Directories
    data_dir: Path = Field(default=Path("d:/RAG/data"), validation_alias="DATA_DIR")
    db_dir: Path = Field(default=Path("d:/RAG/data/db"), validation_alias="DB_DIR")
    uploads_dir: Path = Field(default=Path("d:/RAG/data/uploads"), validation_alias="UPLOADS_DIR")

    # RAG Settings
    default_llm_provider: str = Field(default="gemini", validation_alias="DEFAULT_LLM_PROVIDER")
    default_embedding_provider: str = Field(default="local", validation_alias="DEFAULT_EMBEDDING_PROVIDER")
    chunk_size: int = Field(default=1000, validation_alias="CHUNK_SIZE")
    chunk_overlap: int = Field(default=200, validation_alias="CHUNK_OVERLAP")
    top_k: int = Field(default=5, validation_alias="TOP_K")
    re_rank_top_k: int = Field(default=3, validation_alias="RE_RANK_TOP_K")

    # Search Weights for Hybrid Search
    vector_search_weight: float = Field(default=0.7, validation_alias="VECTOR_SEARCH_WEIGHT")
    bm25_search_weight: float = Field(default=0.3, validation_alias="BM25_SEARCH_WEIGHT")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def create_dirs(self):
        """Ensure that data directories exist on startup."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)

# Instantiate settings
settings = Settings()
settings.create_dirs()
