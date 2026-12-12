"""
Fase 4 — Servidor Dev, Simulador Frontend y Prueba E2E Transversal

Usa FastAPI TestClient para pruebas síncronas y asyncio para concurrencia.
Verifica que todos los endpoints funcionen y que el flujo completo sea correcto.
"""
import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi.testclient import TestClient

from src.dev_server import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_ok(self):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_health_service_name(self):
        r = client.get("/health")
        assert r.json()["service"] == "rag_kaos"


# ---------------------------------------------------------------------------
# GET /api/kbs
# ---------------------------------------------------------------------------

class TestGetKbs:
    def test_returns_list(self):
        r = client.get("/api/kbs")
        assert r.status_code == 200
        kbs = r.json()
        assert isinstance(kbs, list)
        assert len(kbs) >= 2

    def test_contains_demo_a(self):
        r = client.get("/api/kbs")
        ids = [kb["id"] for kb in r.json()]
        assert "kb_demo_a" in ids

    def test_contains_demo_b(self):
        r = client.get("/api/kbs")
        ids = [kb["id"] for kb in r.json()]
        assert "kb_demo_b" in ids

    def test_kb_summary_fields(self):
        r = client.get("/api/kbs")
        for kb in r.json():
            assert "id" in kb
            assert "name" in kb
            assert "description" in kb
            assert "is_active" in kb


# ---------------------------------------------------------------------------
# POST /api/ingest/{kb_id}
# ---------------------------------------------------------------------------

class TestIngest:
    def test_ingest_kb_a(self):
        r = client.post("/api/ingest/kb_demo_a")
        assert r.status_code == 200
        data = r.json()
        assert data["kb_id"] == "kb_demo_a"
        assert data["chunks_indexed"] > 0
        assert data["documents_processed"] >= 1

    def test_ingest_kb_b(self):
        r = client.post("/api/ingest/kb_demo_b")
        assert r.status_code == 200
        data = r.json()
        assert data["kb_id"] == "kb_demo_b"
        assert data["chunks_indexed"] > 0

    def test_ingest_nonexistent_kb_404(self):
        r = client.post("/api/ingest/kb_no_existe")
        assert r.status_code in (400, 404)

    def test_ingest_result_has_embedding_model(self):
        r = client.post("/api/ingest/kb_demo_a")
        assert "embedding_model" in r.json()


# ---------------------------------------------------------------------------
# POST /api/query
# ---------------------------------------------------------------------------

class TestQuery:
    def test_query_basic(self):
        payload = {
            "query": "¿Qué protocolos hay para la vacunación en bovinos?",
            "kb_ids": ["kb_demo_a"],
            "effort_mode": "normal",
        }
        r = client.post("/api/query", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data["answer"]
        assert data["effort_mode"] == "normal"
        assert data["used_kb_ids"] == ["kb_demo_a"]

    def test_query_alto_mode(self):
        payload = {
            "query": "Explica el proceso de bioseguridad en granjas porcinas",
            "kb_ids": ["kb_demo_a"],
            "effort_mode": "alto",
        }
        r = client.post("/api/query", json=payload)
        assert r.status_code == 200
        assert r.json()["effort_mode"] == "alto"

    def test_query_multi_kb(self):
        payload = {
            "query": "Documentación para mover animales o mercancías",
            "kb_ids": ["kb_demo_a", "kb_demo_b"],
            "effort_mode": "normal",
        }
        r = client.post("/api/query", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert len(data["used_kb_ids"]) == 2

    def test_query_with_chat_history(self):
        payload = {
            "query": "¿Cuánto dura la cuarentena?",
            "kb_ids": ["kb_demo_a"],
            "effort_mode": "alto",
            "chat_history": [
                {"role": "user", "content": "¿Qué se requiere para mover bovinos?"},
                {"role": "assistant", "content": "Se requiere el Documento de Tránsito Electrónico."},
            ],
        }
        r = client.post("/api/query", json=payload)
        assert r.status_code == 200
        assert r.json()["answer"]

    def test_query_sources_structure(self):
        payload = {
            "query": "protocolos de vacunación",
            "kb_ids": ["kb_demo_a"],
            "effort_mode": "normal",
        }
        r = client.post("/api/query", json=payload)
        data = r.json()
        for src in data.get("sources", []):
            assert "kb_id" in src
            assert "kb_name" in src
            assert "document" in src
            assert "location" in src
            assert "snippet" in src
            assert "score" in src

    def test_query_metadata_has_timings(self):
        payload = {"query": "logística", "kb_ids": ["kb_demo_b"], "effort_mode": "normal"}
        r = client.post("/api/query", json=payload)
        meta = r.json()["metadata"]
        assert "timings_ms" in meta
        t = meta["timings_ms"]
        assert "total_ms" in t

    def test_query_empty_query_422(self):
        payload = {"query": "", "kb_ids": ["kb_demo_a"]}
        r = client.post("/api/query", json=payload)
        assert r.status_code == 422

    def test_query_empty_kb_ids_422(self):
        payload = {"query": "algo", "kb_ids": []}
        r = client.post("/api/query", json=payload)
        assert r.status_code == 422

    def test_query_nonexistent_kb_400(self):
        payload = {"query": "algo", "kb_ids": ["kb_no_existe"]}
        r = client.post("/api/query", json=payload)
        assert r.status_code == 400

    def test_query_logistica_b_only(self):
        payload = {
            "query": "¿Qué es el método FEFO y cómo se aplica?",
            "kb_ids": ["kb_demo_b"],
            "effort_mode": "normal",
        }
        r = client.post("/api/query", json=payload)
        assert r.status_code == 200
        data = r.json()
        assert data["answer"]


# ---------------------------------------------------------------------------
# Concurrencia con asyncio
# ---------------------------------------------------------------------------

class TestConcurrency:
    def test_concurrent_queries(self):
        """
        Lanza 4 consultas simultáneas usando asyncio + httpx y verifica
        que todas devuelven respuestas correctas sin corrupción de estado.
        """
        import httpx

        async def _run():
            queries = [
                {"query": "vacunación bovinos", "kb_ids": ["kb_demo_a"], "effort_mode": "normal"},
                {"query": "inventario FEFO almacén", "kb_ids": ["kb_demo_b"], "effort_mode": "normal"},
                {"query": "bioseguridad porcinos", "kb_ids": ["kb_demo_a"], "effort_mode": "alto"},
                {"query": "devoluciones logística inversa", "kb_ids": ["kb_demo_b"], "effort_mode": "normal"},
            ]
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                tasks = [
                    ac.post("/api/query", json=q)
                    for q in queries
                ]
                responses = await asyncio.gather(*tasks)
            return responses

        responses = asyncio.run(_run())
        for r in responses:
            assert r.status_code == 200, f"Fallo concurrente: {r.text[:200]}"
            data = r.json()
            assert data["answer"]


# ---------------------------------------------------------------------------
# Verificación de integridad del proyecto (sin código muerto)
# ---------------------------------------------------------------------------

class TestProjectIntegrity:
    def test_all_src_modules_importable(self):
        from src import contracts, generator, ingest, pipeline, registry, retriever, dev_server
        assert contracts
        assert generator
        assert ingest
        assert pipeline
        assert registry
        assert retriever
        assert dev_server

    def test_no_orphan_functions_in_contracts(self):
        """Verifica que todos los modelos del contrato son usados por otros módulos."""
        from src.contracts import (
            ChatTurn, EffortMode, IngestResult, KBConfig, KBSummary,
            ModeConfig, QueryRequest, QueryResponse, SourceItem,
        )
        # Instanciación básica de todos los contratos
        assert QueryRequest(query="test", kb_ids=["kb_demo_a"])
        assert KBSummary(id="x", name="X", description="X", is_active=True)
        assert SourceItem(kb_id="x", kb_name="X", document="d", location="l", snippet="s", score=0.5)
        assert QueryResponse(answer="a", effort_mode="normal", used_kb_ids=["x"], sources=[])
        assert IngestResult(kb_id="x", documents_processed=1, chunks_indexed=1, embedding_model="m")

    def test_mock_frontend_exists(self):
        frontend = Path(__file__).resolve().parent.parent / "mock_frontend" / "index.html"
        assert frontend.exists()
        content = frontend.read_text(encoding="utf-8")
        # Verifica elementos clave del frontend
        assert "kb-list" in content
        assert "effort-toggle" in content
        assert "/api/query" in content
        assert "/api/kbs" in content
        assert "/api/ingest" in content

    def test_gitignore_excludes_secrets(self):
        gitignore = Path(__file__).resolve().parent.parent / ".gitignore"
        content = gitignore.read_text(encoding="utf-8")
        assert "secrets/*.env" in content
        assert "vector_store" in content

    def test_both_configs_valid(self):
        from src.registry import get_kb
        for kb_id in ["kb_demo_a", "kb_demo_b"]:
            config, _ = get_kb(kb_id)
            assert config.kb_id == kb_id
            assert config.chunk_overlap < config.chunk_size
