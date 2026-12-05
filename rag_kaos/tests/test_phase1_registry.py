"""
Fase 1 — Contratos y Registro Aislado
"""
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

# Asegura que src/ sea importable desde tests/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.contracts import (
    ChatTurn,
    EffortMode,
    IngestResult,
    KBConfig,
    KBSummary,
    ModeConfig,
    QueryRequest,
    QueryResponse,
    SourceItem,
)
from src.registry import (
    check_index_compatibility,
    get_kb,
    list_kbs,
    validate_kb_ids,
)


# ---------------------------------------------------------------------------
# Contratos
# ---------------------------------------------------------------------------

class TestContracts:
    def test_query_request_valid(self):
        req = QueryRequest(query="¿Cuál es el protocolo?", kb_ids=["kb_demo_a"])
        assert req.effort_mode == "normal"
        assert req.chat_history == []

    def test_query_request_strips_whitespace(self):
        req = QueryRequest(query="  texto  ", kb_ids=["kb_demo_a"])
        assert req.query == "texto"

    def test_query_request_rejects_empty_query(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="", kb_ids=["kb_demo_a"])

    def test_query_request_rejects_blank_query(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="   ", kb_ids=["kb_demo_a"])

    def test_query_request_rejects_empty_kb_ids(self):
        with pytest.raises(ValidationError):
            QueryRequest(query="algo", kb_ids=[])

    def test_effort_mode_values(self):
        req_n = QueryRequest(query="q", kb_ids=["x"], effort_mode="normal")
        req_h = QueryRequest(query="q", kb_ids=["x"], effort_mode="alto")
        assert req_n.effort_mode == "normal"
        assert req_h.effort_mode == "alto"

    def test_chat_turn_roles(self):
        ChatTurn(role="user", content="hola")
        ChatTurn(role="assistant", content="hola")
        with pytest.raises(ValidationError):
            ChatTurn(role="system", content="x")  # type: ignore[arg-type]

    def test_source_item(self):
        s = SourceItem(
            kb_id="kb_demo_a",
            kb_name="Demo A",
            document="doc.txt",
            location="Sección 1",
            snippet="texto",
            score=0.85,
        )
        assert s.kb_id == "kb_demo_a"

    def test_ingest_result(self):
        r = IngestResult(
            kb_id="kb_demo_a",
            documents_processed=1,
            chunks_indexed=10,
            embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        )
        assert r.chunks_indexed == 10

    def test_kb_config_overlap_validation(self):
        with pytest.raises(ValidationError):
            KBConfig(
                kb_id="x",
                name="X",
                description="X",
                is_active=True,
                embedding_provider="huggingface",
                embedding_model="model",
                chunk_size=100,
                chunk_overlap=100,  # igual a chunk_size → error
                normal_mode=ModeConfig(top_k=3, min_score=0.25, max_tokens=500, temperature=0.1),
                high_mode=ModeConfig(top_k=8, min_score=0.20, max_tokens=1200, temperature=0.2),
                system_prompt="x",
            )


# ---------------------------------------------------------------------------
# Registry — listado y carga
# ---------------------------------------------------------------------------

class TestRegistry:
    def test_list_kbs_returns_both_demos(self):
        kbs = list_kbs()
        ids = {kb.id for kb in kbs}
        assert "kb_demo_a" in ids
        assert "kb_demo_b" in ids

    def test_list_kbs_returns_kb_summary(self):
        kbs = list_kbs()
        for kb in kbs:
            assert isinstance(kb, KBSummary)
            assert kb.name
            assert kb.description

    def test_get_kb_demo_a(self):
        config, secrets = get_kb("kb_demo_a")
        assert config.kb_id == "kb_demo_a"
        assert config.is_active is True
        assert config.embedding_provider == "huggingface"

    def test_get_kb_demo_b(self):
        config, secrets = get_kb("kb_demo_b")
        assert config.kb_id == "kb_demo_b"
        assert config.is_active is True

    def test_get_kb_missing_raises(self):
        with pytest.raises(KeyError):
            get_kb("kb_inexistente")

    def test_secrets_isolation(self):
        """
        Los secretos de kb_demo_a y kb_demo_b deben cargarse de forma
        independiente sin contaminar os.environ global.
        """
        import os
        _, secrets_a = get_kb("kb_demo_a")
        _, secrets_b = get_kb("kb_demo_b")
        # Ambos deben ser dicts independientes
        assert isinstance(secrets_a, dict)
        assert isinstance(secrets_b, dict)
        # Las claves KB-específicas no deben haberse inyectado en os.environ
        # (verificamos que no hay contaminación de entorno)
        for key in secrets_a:
            if key.startswith("KB_") or key.startswith("EMBEDDING_"):
                assert os.environ.get(key) != secrets_a[key], (
                    f"La variable {key} contaminó os.environ"
                )

    def test_validate_kb_ids_valid(self):
        configs = validate_kb_ids(["kb_demo_a", "kb_demo_b"])
        assert len(configs) == 2

    def test_validate_kb_ids_empty_raises(self):
        with pytest.raises(ValueError):
            validate_kb_ids([])

    def test_validate_kb_ids_missing_raises(self):
        with pytest.raises(ValueError, match="no encontrada"):
            validate_kb_ids(["kb_no_existe"])

    def test_validate_kb_ids_mixed_valid_invalid_raises(self):
        with pytest.raises(ValueError):
            validate_kb_ids(["kb_demo_a", "kb_fantasma"])

    def test_check_index_no_manifest_raises(self):
        """Sin ingesta previa, check_index_compatibility debe lanzar RuntimeError."""
        # Aseguramos que no hay manifest (puede existir si se corrió ingest antes)
        from pathlib import Path
        manifest = (
            Path(__file__).resolve().parent.parent
            / "knowledge_bases" / "kb_demo_a" / "vector_store" / "index_manifest.json"
        )
        if not manifest.exists():
            with pytest.raises(RuntimeError, match="no tiene índice vectorial"):
                check_index_compatibility("kb_demo_a")
        else:
            # Si ya existe (tras ingest), solo verificamos que no lanza
            check_index_compatibility("kb_demo_a")
