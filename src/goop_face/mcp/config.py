"""Configuration for the goop-face MCP server."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


def _split_path_list(value: str) -> tuple[Path, ...]:
    return tuple(Path(part) for part in value.split(os.pathsep) if part)


class MCPConfig(BaseModel):
    """MCP server configuration.

    Loads defaults from environment variables:
        GOOP_FACE_ENGINE_URL    — GPU backend URL (enables server tier)
        GOOP_FACE_API_KEY       — API key for the backend
        GOOP_FACE_DEFAULT_MODE  — Default protection mode (stealth/balanced/maximum)
        GOOP_FACE_OUTPUT_DIR    — Default output directory for protected images
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    engine_url: str | None = None
    api_key: str | None = None
    default_mode: Literal["stealth", "balanced", "maximum"] = "balanced"
    output_dir: Path = Path(".")
    input_roots: tuple[Path, ...] = Field(default_factory=tuple)
    output_roots: tuple[Path, ...] = Field(default_factory=tuple)

    @model_validator(mode="before")
    @classmethod
    def _load_env_defaults(cls, values: dict) -> dict:
        env_map = {
            "engine_url": "GOOP_FACE_ENGINE_URL",
            "api_key": "GOOP_FACE_API_KEY",
            "default_mode": "GOOP_FACE_DEFAULT_MODE",
            "output_dir": "GOOP_FACE_OUTPUT_DIR",
            "input_roots": "GOOP_FACE_INPUT_ROOTS",
            "output_roots": "GOOP_FACE_OUTPUT_ROOTS",
        }
        for field, env_var in env_map.items():
            if field not in values:
                env_val = os.environ.get(env_var)
                if env_val:
                    values[field] = (
                        _split_path_list(env_val)
                        if field in {"input_roots", "output_roots"}
                        else env_val
                    )
        return values

    @model_validator(mode="after")
    def _apply_default_roots(self) -> MCPConfig:
        cwd = Path.cwd()
        output_root = self.output_dir if self.output_dir != Path(".") else cwd

        if not self.input_roots:
            object.__setattr__(self, "input_roots", (cwd, output_root))
        if not self.output_roots:
            object.__setattr__(self, "output_roots", (output_root,))

        return self
