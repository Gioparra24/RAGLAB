"""
ingest.py — Ingesta de documentos y construcción del índice vectorial.

Lee raw_docs/ → divide en chunks → genera embeddings → persiste en
knowledge_bases/<kb_id>/vector_store/ usando FAISS local.
Escribe index_manifest.json para validación de compatibilidad futura.

CLI:
    python -m src.ingest --kb kb_demo_a
    python -m src.ingest --all
    python -m src.ingest --kb kb_demo_a --rebuild
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

# Añade rag_kaos/ al path cuando se ejecuta como CLI
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from src.contracts import IngestResult, KBConfig
from src.registry import get_kb, list_kbs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------

_KB_ROOT = _HERE / "knowledge_bases"


def _raw_docs_dir(kb_id: str) -> Path:
    return _KB_ROOT / kb_id / "raw_docs"


def _chunks_path(kb_id: str) -> Path:
    return _KB_ROOT / kb_id / "processed_chunks" / "chunks.json"


def _vector_store_dir(kb_id: str) -> Path:
    return _KB_ROOT / kb_id / "vector_store"


def _manifest_path(kb_id: str) -> Path:
    return _vector_store_dir(kb_id) / "index_manifest.json"


# ---------------------------------------------------------------------------
# Carga de documentos
# ---------------------------------------------------------------------------

def _load_documents(kb_id: str) -> list[dict]:
    """
    Lee todos los archivos .txt, .md y .pdf de raw_docs/.
    Devuelve lista de dicts con 'text', 'document', 'location'.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter  # noqa: F401 (import check)

    raw_dir = _raw_docs_dir(kb_id)
    if not raw_dir.exists():
        raise FileNotFoundError(f"Directorio raw_docs no encontrado: {raw_dir}")

    docs: list[dict] = []
    for fpath in sorted(raw_dir.iterdir()):
        if fpath.suffix.lower() == ".txt":
            text = fpath.read_text(encoding="utf-8")
            docs.append({"text": text, "document": fpath.name, "location": fpath.name})

        elif fpath.suffix.lower() == ".md":
            text = fpath.read_text(encoding="utf-8")
            docs.append({"text": text, "document": fpath.name, "location": fpath.name})

        elif fpath.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(fpath))
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text() or ""
                if page_text.strip():
                    docs.append({
                        "text": page_text,
                        "document": fpath.name,
                        "location": f"{fpath.name} - pagina {page_num}",
                    })

    if not docs:
        raise ValueError(f"No se encontraron documentos en {raw_dir}")
    return docs


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

def _build_embeddings(config: KBConfig, secrets: dict[str, str]):
    """Instancia el modelo de embeddings según el proveedor configurado."""
    if config.embedding_provider == "huggingface":
        from langchain_huggingface import HuggingFaceEmbeddings
        model_kwargs: dict = {"device": "cpu"}
        encode_kwargs: dict = {"normalize_embeddings": True}
        hf_token = secrets.get("HF_TOKEN") or None
        if hf_token:
            model_kwargs["token"] = hf_token
        return HuggingFaceEmbeddings(
            model_name=config.embedding_model,
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs,
        )
    elif config.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        api_key = secrets.get("OPENAI_API_KEY") or secrets.get("EMBEDDING_API_KEY")
        base_url = secrets.get("OPENAI_BASE_URL")
        kwargs: dict = {"model": config.embedding_model, "api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        return OpenAIEmbeddings(**kwargs)
    else:
        raise ValueError(f"Proveedor de embeddings no soportado: {config.embedding_provider}")


# ---------------------------------------------------------------------------
# Función principal de ingesta
# ---------------------------------------------------------------------------

def ingest_kb(kb_id: str, rebuild: bool = True) -> IngestResult:
    """
    Ingestas una base de conocimiento completa:
      1. Carga documentos de raw_docs/
      2. Divide en chunks con RecursiveCharacterTextSplitter
      3. Construye embeddings
      4. Persiste vectores en vector_store/ (FAISS)
      5. Escribe processed_chunks/chunks.json
      6. Escribe vector_store/index_manifest.json

    Args:
        kb_id:   Identificador de la base.
        rebuild: Si True, reconstruye el índice aunque ya exista.

    Returns:
        IngestResult con métricas de la ingesta.
    """
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.vectorstores import FAISS
    import warnings
    warnings.filterwarnings("ignore")

    config, secrets = get_kb(kb_id)
    vs_dir = _vector_store_dir(kb_id)
    manifest = _manifest_path(kb_id)

    # Si ya existe el índice y no se pide rebuild, comprueba compatibilidad y sale
    if manifest.exists() and not rebuild:
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        if existing.get("embedding_model") == config.embedding_model:
            logger.info("Índice ya actualizado para '%s', saltando (rebuild=False)", kb_id)
            return IngestResult(
                kb_id=kb_id,
                documents_processed=existing.get("document_count", 0),
                chunks_indexed=existing["chunk_count"],
                embedding_model=config.embedding_model,
            )

    # 1. Cargar documentos
    logger.info("Cargando documentos de '%s'...", kb_id)
    raw_docs = _load_documents(kb_id)

    # 2. Dividir en chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
        length_function=len,
    )

    chunks: list[dict] = []
    chunk_id = 0
    for doc in raw_docs:
        texts = splitter.split_text(doc["text"])
        for idx, text in enumerate(texts):
            chunks.append({
                "chunk_id": f"{kb_id}_{chunk_id:04d}",
                "kb_id": kb_id,
                "kb_name": config.name,
                "document": doc["document"],
                "location": f"{doc['location']} - chunk {idx + 1}",
                "text": text,
            })
            chunk_id += 1

    logger.info("'%s': %d documentos -> %d chunks", kb_id, len(raw_docs), len(chunks))

    # 3. Instanciar embeddings
    logger.info("Inicializando embeddings (%s)...", config.embedding_model)
    embeddings = _build_embeddings(config, secrets)

    # 4. Construir índice FAISS
    texts_only = [c["text"] for c in chunks]
    metadatas = [
        {
            "chunk_id": c["chunk_id"],
            "kb_id": c["kb_id"],
            "kb_name": c["kb_name"],
            "document": c["document"],
            "location": c["location"],
        }
        for c in chunks
    ]

    logger.info("Construyendo indice vectorial FAISS...")
    vectorstore = FAISS.from_texts(texts_only, embeddings, metadatas=metadatas)

    # 5. Persistir vectores
    vs_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(vs_dir))
    logger.info("Indice FAISS guardado en '%s'", vs_dir)

    # 6. Guardar chunks procesados
    chunks_path = _chunks_path(kb_id)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    chunks_path.write_text(json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")

    # 7. Escribir manifiesto
    manifest_data = {
        "kb_id": kb_id,
        "embedding_model": config.embedding_model,
        "chunk_count": len(chunks),
        "document_count": len(raw_docs),
        "indexed_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest.write_text(json.dumps(manifest_data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Manifiesto escrito: %s", manifest)

    return IngestResult(
        kb_id=kb_id,
        documents_processed=len(raw_docs),
        chunks_indexed=len(chunks),
        embedding_model=config.embedding_model,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _cli():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        stream=sys.stdout,
    )
    parser = argparse.ArgumentParser(description="rag_kaos — ingesta de bases de conocimiento")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--kb", metavar="KB_ID", help="ID de la base a ingestar")
    group.add_argument("--all", action="store_true", help="Ingestar todas las bases activas")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        default=True,
        help="Reconstruir el índice aunque ya exista (default: True)",
    )
    args = parser.parse_args()

    targets: list[str] = []
    if args.all:
        targets = [kb.id for kb in list_kbs() if kb.is_active]
    else:
        targets = [args.kb]

    for kb_id in targets:
        print(f"\n>> Ingestando '{kb_id}'...")
        try:
            result = ingest_kb(kb_id, rebuild=args.rebuild)
            print(
                f"  OK {result.documents_processed} documentos, "
                f"{result.chunks_indexed} chunks -- modelo: {result.embedding_model}"
            )
        except Exception as exc:
            print(f"  ERROR en '{kb_id}': {exc}")
            sys.exit(1)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        stream=sys.stdout,
    )
    _cli()
