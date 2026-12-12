"""
Configuración de la API: carga variables de entorno y expone ajustes del proveedor.

Las claves secretas nunca se incluyen en respuestas ni registros.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = Path(
    os.getenv("RAGLAB_ENV_FILE", _REPO_ROOT / "secrets" / ".env")
).expanduser()
RAG_DATA_DIR = Path(
    os.getenv("RAG_DATA_DIR", _REPO_ROOT / ".rag_data")
).expanduser()


@dataclass(frozen=True)
class Settings:
    """Ajustes inmutables resueltos al importar el módulo."""

    openai_api_key: str
    openai_base_url: str
    model: str
    llm_timeout: float
    rag_data_dir: Path

    @property
    def api_key_configured(self) -> bool:
        """True si la clave está presente y no está vacía."""
        return bool(self.openai_api_key)


def _load() -> Settings:
    load_dotenv(ENV_FILE)
    if "RAGLAB_ENV_FILE" not in os.environ:
        load_dotenv(_REPO_ROOT / ".env", override=False)
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        model=os.getenv("OPENAI_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        llm_timeout=float(os.getenv("LLM_TIMEOUT", "30")),
        rag_data_dir=RAG_DATA_DIR.resolve(),
    )


settings: Settings = _load()
