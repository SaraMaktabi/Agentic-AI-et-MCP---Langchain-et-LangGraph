"""Configuration partagee de l'application."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"
load_dotenv(ROOT_DIR / ".env")


def model_name(*, complex_task: bool = False) -> str:
    """Retourne le modele configure sans exposer la cle API."""
    variable = "OPENAI_MODEL_COMPLEX" if complex_task else "OPENAI_MODEL"
    default = "gpt-4.1" if complex_task else "gpt-4.1-mini"
    return os.getenv(variable, default)


def mcp_url() -> str:
    return os.getenv("MCP_URL", "http://127.0.0.1:8000/mcp")
