"""
FINVERSE AI – Configuration Module
Loads environment variables and provides typed settings.
"""
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    groq_api_key: str = Field(default="")
    groq_model: str = Field(default="llama-3.3-70b-versatile")

    # Embeddings
    embedding_model: str = Field(default="all-MiniLM-L6-v2")

    # Financial APIs (optional)
    alpha_vantage_api_key: str = Field(default="")
    news_api_key: str = Field(default="")

    # Paths
    chroma_db_path: str = Field(default="./data/chroma_db")
    upload_dir: str = Field(default="./data/uploads")
    max_upload_size_mb: int = Field(default=50)
    kg_db_path: str = Field(default="./data/knowledge_graph.json")
    ml_models_path: str = Field(default="./data/models")

    # Logging
    log_level: str = Field(default="INFO")


settings = Settings()

for path in [
    settings.chroma_db_path,
    settings.upload_dir,
    settings.ml_models_path,
    "./data",
]:
    Path(path).mkdir(parents=True, exist_ok=True)
