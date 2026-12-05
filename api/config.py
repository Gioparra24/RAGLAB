"""
Configuración de la API: carga variables de entorno y expone ajustes del proveedor.

Las claves secretas nunca se incluyen en respuestas ni registros.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Raíz del repositorio (dos niveles arriba de api/config.py)
_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Ajustes inmutables resueltos al importar el módulo."""

    openai_api_key: str
    openai_base_url: str
    model: str
    llm_timeout: float

    @property
    def api_key_configured(self) -> bool:
        """True si la clave está presente y no está vacía."""
        return bool(self.openai_api_key)


def _load() -> Settings:
    # Carga secrets/.env primero; si no existe, load_dotenv busca hacia arriba
    load_dotenv(_REPO_ROOT / "secrets" / ".env")
    load_dotenv(_REPO_ROOT / ".env", override=False)  # fallback raíz
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", ""),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "https://openrouter.ai/api/v1"),
        model=os.getenv("OPENAI_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free"),
        llm_timeout=float(os.getenv("LLM_TIMEOUT", "30")),
    )


settings: Settings = _load()
