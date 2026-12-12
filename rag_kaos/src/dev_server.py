"""
dev_server.py — Servidor FastAPI de desarrollo para rag_kaos.

No duplica lógica de negocio: delega directamente a registry, ingest y pipeline.
Habilita CORS completo para uso con mock_frontend/index.html desde navegador local.

Endpoints:
    GET  /health
    GET  /api/kbs          -> list[KBSummary]
    POST /api/ingest/{kb_id} -> IngestResult
    POST /api/query        -> QueryResponse

Arranque:
    python -m src.dev_server
    uvicorn src.dev_server:app --reload --port 8000
"""
from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# Asegura importabilidad cuando se ejecuta como módulo
_HERE = Path(__file__).resolve().parent.parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.contracts import IngestResult, KBSummary, QueryRequest, QueryResponse
from src.ingest import ingest_kb
from src.pipeline import run_rag_query
from src.registry import list_kbs

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Aplicación
# ---------------------------------------------------------------------------

app = FastAPI(
    title="rag_kaos dev server",
    description="Capa de IA Multi-RAG — servidor de desarrollo",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health")
def health() -> dict:
    """Comprueba que el servidor está en pie."""
    return {"status": "ok", "service": "rag_kaos"}


@app.get("/api/kbs", response_model=list[KBSummary])
def get_kbs() -> list[KBSummary]:
    """Lista todas las bases de conocimiento registradas."""
    return list_kbs()


@app.post("/api/ingest/{kb_id}", response_model=IngestResult)
def ingest(kb_id: str, rebuild: bool = True) -> IngestResult:
    """
    Lanza la ingesta de una base de conocimiento.
    Por defecto reconstruye el índice completo (rebuild=True).
    """
    try:
        return ingest_kb(kb_id, rebuild=rebuild)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Error en ingesta de '%s'", kb_id)
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/query", response_model=QueryResponse)
def query(request: QueryRequest) -> QueryResponse:
    """
    Ejecuta una consulta RAG sobre las bases seleccionadas.
    Soporta modos 'normal' y 'alto' e historial de chat.
    """
    try:
        # Validación temprana para devolver 400 si las kb_ids no existen
        from src.registry import validate_kb_ids
        validate_kb_ids(request.kb_ids)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        return run_rag_query(request)
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        logger.exception("Error en consulta")
        raise HTTPException(status_code=500, detail=str(exc))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    uvicorn.run(app, host="0.0.0.0", port=8000)
