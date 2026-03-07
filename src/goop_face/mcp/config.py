"""Configuration for the goop-face MCP server."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator


class MCPConfig(BaseModel):
    """MCP server configuration.

    Loads defaults from environment variables:
        GOOP_FACE_ENGINE_URL    — GPU backend URL (enables server tier)
        GOOP_FACE_API_KEY       — API key for the backend
        GOOP_FACE_DEFAULT_MODE  — Default protection mode (stealth/balanced/maximum)
        GOOP_FACE_OUTPUT_DIR    — Default output directory for protected images
        GOOP_SHIELD_URL         — Shield URL (enables T3 defense integration)
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine_url: str | None = None
    api_key: str | None = None
    default_mode: str = "balanced"
    output_dir: Path = Path(".")
    shield_url: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _load_env_defaults(cls, values: dict) -> dict:
        env_map = {
            "engine_url": "GOOP_FACE_ENGINE_URL",
            "api_key": "GOOP_FACE_API_KEY",
            "default_mode": "GOOP_FACE_DEFAULT_MODE",
            "output_dir": "GOOP_FACE_OUTPUT_DIR",
            "shield_url": "GOOP_SHIELD_URL",
        }
        for field, env_var in env_map.items():
            if field not in values:
                env_val = os.environ.get(env_var)
                if env_val:
                    values[field] = env_val
        return values
