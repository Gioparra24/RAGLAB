"""
Fase 2 — Ingesta Aislada
Verifica que vectores, chunks e index_manifest.json queden aislados por base.
"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.contracts import IngestResult
from src.ingest import ingest_kb
from src.registry import check_index_compatibility

_KB_ROOT = Path(__file__).resolve().parent.parent / "knowledge_bases"


def _manifest(kb_id: str) -> dict:
    p = _KB_ROOT / kb_id / "vector_store" / "index_manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))


def _chunks(kb_id: str) -> list:
    p = _KB_ROOT / kb_id / "processed_chunks" / "chunks.json"
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Ingesta de ambas bases (scope=session para no repetir la descarga del modelo)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def ingest_a():
    return ingest_kb("kb_demo_a", rebuild=True)


@pytest.fixture(scope="session")
def ingest_b():
    return ingest_kb("kb_demo_b", rebuild=True)


# ---------------------------------------------------------------------------
# Tests kb_demo_a
# ---------------------------------------------------------------------------

class TestIngestA:
    def test_returns_ingest_result(self, ingest_a):
        assert isinstance(ingest_a, IngestResult)

    def test_kb_id_correct(self, ingest_a):
        assert ingest_a.kb_id == "kb_demo_a"

    def test_documents_processed(self, ingest_a):
        assert ingest_a.documents_processed >= 1

    def test_chunks_indexed(self, ingest_a):
        assert ingest_a.chunks_indexed > 0

    def test_embedding_model(self, ingest_a):
        assert ingest_a.embedding_model == "sentence-transformers/all-MiniLM-L6-v2"

    def test_manifest_exists(self, ingest_a):
        p = _KB_ROOT / "kb_demo_a" / "vector_store" / "index_manifest.json"
        assert p.exists()

    def test_manifest_content(self, ingest_a):
        m = _manifest("kb_demo_a")
        assert m["kb_id"] == "kb_demo_a"
        assert m["embedding_model"] == "sentence-transformers/all-MiniLM-L6-v2"
        assert m["chunk_count"] == ingest_a.chunks_indexed
        assert "indexed_at" in m

    def test_chunks_json_exists(self, ingest_a):
        p = _KB_ROOT / "kb_demo_a" / "processed_chunks" / "chunks.json"
        assert p.exists()

    def test_chunks_json_structure(self, ingest_a):
        chunks = _chunks("kb_demo_a")
        assert len(chunks) == ingest_a.chunks_indexed
        for c in chunks:
            assert "chunk_id" in c
            assert "kb_id" in c
            assert "kb_name" in c
            assert "document" in c
            assert "location" in c
            assert "text" in c
            assert c["kb_id"] == "kb_demo_a"

    def test_vector_store_faiss_files(self, ingest_a):
        vs_dir = _KB_ROOT / "kb_demo_a" / "vector_store"
        # FAISS guarda index.faiss y index.pkl
        assert (vs_dir / "index.faiss").exists()
        assert (vs_dir / "index.pkl").exists()

    def test_index_compatibility_passes(self, ingest_a):
        # Tras la ingesta el manifiesto debe ser compatible
        check_index_compatibility("kb_demo_a")  # No debe lanzar


# ---------------------------------------------------------------------------
# Tests kb_demo_b
# ---------------------------------------------------------------------------

class TestIngestB:
    def test_returns_ingest_result(self, ingest_b):
        assert isinstance(ingest_b, IngestResult)

    def test_kb_id_correct(self, ingest_b):
        assert ingest_b.kb_id == "kb_demo_b"

    def test_documents_processed(self, ingest_b):
        assert ingest_b.documents_processed >= 1

    def test_chunks_indexed(self, ingest_b):
        assert ingest_b.chunks_indexed > 0

    def test_manifest_exists(self, ingest_b):
        p = _KB_ROOT / "kb_demo_b" / "vector_store" / "index_manifest.json"
        assert p.exists()

    def test_chunks_json_has_b_content(self, ingest_b):
        chunks = _chunks("kb_demo_b")
        assert all(c["kb_id"] == "kb_demo_b" for c in chunks)

    def test_index_compatibility_passes(self, ingest_b):
        check_index_compatibility("kb_demo_b")


# ---------------------------------------------------------------------------
# Tests de aislamiento entre bases
# ---------------------------------------------------------------------------

class TestIsolation:
    def test_chunks_a_not_in_b(self, ingest_a, ingest_b):
        chunks_a = _chunks("kb_demo_a")
        chunks_b = _chunks("kb_demo_b")
        ids_a = {c["chunk_id"] for c in chunks_a}
        ids_b = {c["chunk_id"] for c in chunks_b}
        assert ids_a.isdisjoint(ids_b), "Los chunk_ids de A y B se solapan"

    def test_manifests_isolated(self, ingest_a, ingest_b):
        ma = _manifest("kb_demo_a")
        mb = _manifest("kb_demo_b")
        assert ma["kb_id"] != mb["kb_id"]

    def test_vector_stores_separate_dirs(self, ingest_a, ingest_b):
        vs_a = _KB_ROOT / "kb_demo_a" / "vector_store"
        vs_b = _KB_ROOT / "kb_demo_b" / "vector_store"
        assert vs_a != vs_b
        assert vs_a.exists()
        assert vs_b.exists()

    def test_a_docs_contain_sanidad_content(self, ingest_a):
        chunks = _chunks("kb_demo_a")
        texts = " ".join(c["text"] for c in chunks).lower()
        assert "vacunación" in texts or "bovinos" in texts or "sanitario" in texts

    def test_b_docs_contain_logistica_content(self, ingest_b):
        chunks = _chunks("kb_demo_b")
        texts = " ".join(c["text"] for c in chunks).lower()
        assert "logística" in texts or "almacén" in texts or "inventario" in texts or "logistica" in texts

    def test_incompatible_model_detection(self, ingest_a):
        """Si el config.json fuera modificado con otro modelo, check_index_compatibility lanzaría."""
        import json
        from src.registry import get_kb
        config, _ = get_kb("kb_demo_a")
        m = _manifest("kb_demo_a")
        # Verifica que el modelo en manifiesto coincide con config
        assert m["embedding_model"] == config.embedding_model
