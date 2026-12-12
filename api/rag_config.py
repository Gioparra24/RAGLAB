from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any


_REPO_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = _REPO_ROOT / "config.json"


@lru_cache(maxsize=1)
def get_rag_config() -> dict[str, Any]:
    with _CONFIG_PATH.open("r", encoding="utf-8") as config_file:
        config = json.load(config_file)

    embedding = config["embedding"]
    splitter = config["splitter"]
    return {
        "embedding_model": embedding["model_name"],
        "embedding_device": embedding.get("device", "cpu"),
        "normalize_embeddings": bool(embedding.get("normalize_embeddings", True)),
        "chunk_size": int(splitter["chunk_size"]),
        "chunk_overlap": int(splitter["chunk_overlap"]),
        "separators": splitter.get("separators", ["\n\n", "\n", ".", " ", ""]),
    }
