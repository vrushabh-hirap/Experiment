from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# EXperiment/server/app/config.py -> parents[2] is EXperiment/
EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]
SERVER_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = EXPERIMENT_ROOT / "config"

load_dotenv(EXPERIMENT_ROOT / ".env", override=False)

_ENV_VAR_PATTERN = re.compile(r"\$\{([A-Za-z0-9_]+)(?::-(.*?))?\}")


def _expand_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default = match.group(2) if match.group(2) is not None else ""
            return os.getenv(var_name) or default

        return _ENV_VAR_PATTERN.sub(_replace, value)
    if isinstance(value, list):
        return [_expand_env_vars(item) for item in value]
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    return value


def load_yaml_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _expand_env_vars(raw)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(EXPERIMENT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mohalla_env: str = "development"
    mohalla_db_path: str = "data/mohalla.db"
    mohalla_log_level: str = "INFO"
    mohalla_sim_loop: bool = True
    admin_token: str = ""

    groq_api_key: str = ""
    openrouter_api_key: str = ""
    openrouter_free_model: str = "meta-llama/llama-3.1-8b-instruct:free"
    gemini_api_key: str = ""
    voice_backend_url: str = "http://127.0.0.1:8000"

    @property
    def db_file(self) -> Path:
        p = Path(self.mohalla_db_path)
        if not p.is_absolute():
            p = SERVER_ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.db_file}"

    @property
    def llm_config(self) -> dict[str, Any]:
        return load_yaml_config(CONFIG_DIR / "llm.yaml")

    @property
    def simulation_config(self) -> dict[str, Any]:
        return load_yaml_config(CONFIG_DIR / "simulation.yaml")


@lru_cache
def get_settings() -> Settings:
    return Settings()
