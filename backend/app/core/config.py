from __future__ import annotations

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PAPERPHYSICS_", env_file=".env", extra="ignore")

    app_name: str = "PaperPhysics API"
    app_version: str = "1.0.0"
    schema_version: str = "1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = [
        "http://127.0.0.1:3000",
        "http://localhost:3000",
    ]
    database_url: str = f"sqlite:///{DATA_DIR / 'paperphysics.db'}"
    max_upload_bytes: int = 10 * 1024 * 1024  # 10 MB
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_model: str = ""
    max_simulation_duration: float = 120.0
    max_simulation_samples: int = 6000
    default_time_step: float = 0.002


settings = Settings()
