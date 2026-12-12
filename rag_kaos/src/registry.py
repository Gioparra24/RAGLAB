"""
registry.py — Descubrimiento y carga de bases de conocimiento.

Reglas de aislamiento de secretos:
  1. Intenta cargar secrets/<kb_id>.env  (nunca contamina os.environ global).
  2. Si no existe, hace fallback a secrets/<kb_id>.env.example  (modo dev).
  3. Para credenciales del LLM carga secrets/llm_providers.env (o su .example).
  Usa dotenv_values para mantener cada carga aislada en un dict local.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values

from .contracts import KBConfig, KBSummary

# ---------------------------------------------------------------------------
# Rutas base
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parent.parent          # rag_kaos/
_KB_ROOT = _ROOT / "knowledge_bases"
_SECRETS_DIR = _ROOT / "secrets"


# ---------------------------------------------------------------------------
# Helpers internos
# ---------------------------------------------------------------------------

def _load_env_isolated(kb_id: Optional[str] = None) -> dict[str, str]:
    """
    Carga variables de entorno de forma aislada (nunca toca os.environ).
    Si kb_id es None, carga llm_providers.env / llm_providers.env.example.
    """
    if kb_id is None:
        candidates = [
            _SECRETS_DIR / "llm_providers.env",
            _SECRETS_DIR / "llm_providers.env.example",
        ]
    else:
        candidates = [
            _SECRETS_DIR / f"{kb_id}.env",
            _SECRETS_DIR / f"{kb_id}.env.example",
        ]

    for path in candidates:
        if path.exists():
            return dict(dotenv_values(path))
    return {}


def _load_global_env() -> dict[str, str]:
    """
    Carga las credenciales del proveedor LLM desde secrets/.env del
    proyecto raíz RAGLAB (misma convención que Chat.py).
    """
    # secrets/.env del proyecto raíz RAGLAB (un nivel arriba de rag_kaos/)
    raglab_env = _ROOT.parent / "secrets" / ".env"
    local_env  = _SECRETS_DIR / "llm_providers.env"
    example    = _SECRETS_DIR / "llm_providers.env.example"

    merged: dict[str, str] = {}
    for path in [example, local_env, raglab_env]:
        if path.exists():
            merged.update(dotenv_values(path))
    return merged


def _config_path(kb_id: str) -> Path:
    return _KB_ROOT / kb_id / "config.json"


def _manifest_path(kb_id: str) -> Path:
    return _KB_ROOT / kb_id / "vector_store" / "index_manifest.json"


# ---------------------------------------------------------------------------
# API pública
# ---------------------------------------------------------------------------

def list_kbs() -> list[KBSummary]:
    """Devuelve un resumen de todas las bases registradas en knowledge_bases/."""
    summaries: list[KBSummary] = []
    if not _KB_ROOT.exists():
        return summaries
    for kb_dir in sorted(_KB_ROOT.iterdir()):
        cfg_file = kb_dir / "config.json"
        if not cfg_file.exists():
            continue
        try:
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            summaries.append(
                KBSummary(
                    id=data["kb_id"],
                    name=data["name"],
                    description=data["description"],
                    is_active=data.get("is_active", True),
                )
            )
        except (json.JSONDecodeError, KeyError):
            continue
    return summaries


def get_kb(kb_id: str) -> tuple[KBConfig, dict[str, str]]:
    """
    Carga y valida la KBConfig junto con sus secretos aislados.
    Lanza KeyError si la base no existe.
    """
    cfg_file = _config_path(kb_id)
    if not cfg_file.exists():
        raise KeyError(f"Base de conocimiento '{kb_id}' no encontrada en {_KB_ROOT}")

    data = json.loads(cfg_file.read_text(encoding="utf-8"))

    # Normaliza sub-objetos que puedan venir sin el campo rerank
    for mode_key in ("normal_mode", "high_mode"):
        if mode_key in data and "rerank" not in data[mode_key]:
            data[mode_key]["rerank"] = False

    config = KBConfig.model_validate(data)

    # Secretos aislados: primero KB-específicos, luego LLM global
    secrets = _load_global_env()
    secrets.update(_load_env_isolated(kb_id))  # KB-específico tiene prioridad
    return config, secrets


def validate_kb_ids(kb_ids: list[str]) -> list[KBConfig]:
    """
    Valida que todas las kb_ids existan y estén activas.
    Lanza ValueError con detalle si alguna falla.
    """
    if not kb_ids:
        raise ValueError("kb_ids no puede estar vacía")

    configs: list[KBConfig] = []
    errors: list[str] = []

    for kb_id in kb_ids:
        try:
            config, _ = get_kb(kb_id)
        except KeyError as exc:
            errors.append(str(exc))
            continue
        if not config.is_active:
            errors.append(f"La base '{kb_id}' existe pero está inactiva (is_active=false)")
            continue
        configs.append(config)

    if errors:
        raise ValueError("Errores en kb_ids:\n" + "\n".join(f"  - {e}" for e in errors))

    return configs


def check_index_compatibility(kb_id: str) -> None:
    """
    Verifica que el índice vectorial existente fue construido con el mismo
    embedding_model que el config.json actual. Lanza RuntimeError si hay
    incompatibilidad (la base debe reindexarse).
    """
    config, _ = get_kb(kb_id)
    manifest = _manifest_path(kb_id)

    if not manifest.exists():
        raise RuntimeError(
            f"La base '{kb_id}' no tiene índice vectorial. "
            "Ejecuta la ingesta primero: python -m src.ingest --kb {kb_id}"
        )

    data = json.loads(manifest.read_text(encoding="utf-8"))
    indexed_model = data.get("embedding_model", "")
    if indexed_model != config.embedding_model:
        raise RuntimeError(
            f"Incompatibilidad de modelo en '{kb_id}': "
            f"el índice fue construido con '{indexed_model}' "
            f"pero config.json especifica '{config.embedding_model}'. "
            "Reindexar con: python -m src.ingest --kb {kb_id} --rebuild"
        )
