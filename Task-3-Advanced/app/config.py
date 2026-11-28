import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gemini_api_key: str = ""
    backend_url: str = "http://localhost:8000"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768
    generation_models: list[str] = ["gemini-3.5-flash-lite", "gemini-3.8-flash"]
    data_dir: str = "data"
    index_path: str = "data/faiss.index"
    metadata_path: str = "data/chunks_meta.json"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    os.makedirs(settings.data_dir, exist_ok=True)
    return settings
