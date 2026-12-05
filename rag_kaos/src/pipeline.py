"""
pipeline.py — Orquestación de la capa RAG mediante LangGraph StateGraph.

Grafo de nodos:
  validate_and_load → prepare_query → retrieve_multi_kb → generate_answer

Bifurcación:
  - En modo 'normal': prepare_query pasa la consulta sin modificar.
  - En modo 'alto': prepare_query enriquece la consulta usando chat_history.

La función pública es:
    run_rag_query(request: QueryRequest) -> QueryResponse
"""
from __future__ import annotations

import logging
import time
import warnings
from typing import Annotated, Any, Optional

warnings.filterwarnings("ignore")

from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict

from .contracts import (
    ChatTurn,
    EffortMode,
    KBConfig,
    QueryRequest,
    QueryResponse,
    SourceItem,
)
from .generator import generate
from .registry import validate_kb_ids
from .retriever import _expand_query, retrieve

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Estado del grafo
# ---------------------------------------------------------------------------

class RAGState(TypedDict):
    # Entrada
    request: QueryRequest
    # Cargado en validate_and_load
    kb_configs: list[KBConfig]
    # Generado en prepare_query
    effective_query: str
    # Generado en retrieve_multi_kb
    sources: list[SourceItem]
    # Generado en generate_answer
    answer: str
    # Métricas de latencia por etapa
    timings: dict[str, float]
    # Errores controlados
    error: Optional[str]


# ---------------------------------------------------------------------------
# Nodos
# ---------------------------------------------------------------------------

def _node_validate_and_load(state: RAGState) -> RAGState:
    t0 = time.perf_counter()
    request = state["request"]
    try:
        kb_configs = validate_kb_ids(request.kb_ids)
    except (ValueError, RuntimeError) as exc:
        return {**state, "error": str(exc), "kb_configs": [], "timings": {**state.get("timings", {}), "validate_ms": round((time.perf_counter() - t0) * 1000, 1)}}
    return {
        **state,
        "kb_configs": kb_configs,
        "timings": {**state.get("timings", {}), "validate_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }


def _node_prepare_query(state: RAGState) -> RAGState:
    t0 = time.perf_counter()
    if state.get("error"):
        return state
    request = state["request"]
    if request.effort_mode == "alto" and request.chat_history:
        effective_query = _expand_query(request.query, request.chat_history)
    else:
        effective_query = request.query
    return {
        **state,
        "effective_query": effective_query,
        "timings": {**state.get("timings", {}), "prepare_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }


def _node_retrieve_multi_kb(state: RAGState) -> RAGState:
    t0 = time.perf_counter()
    if state.get("error"):
        return {**state, "sources": []}
    request = state["request"]
    try:
        sources = retrieve(
            query=state["effective_query"],
            kb_ids=request.kb_ids,
            effort_mode=request.effort_mode,
            chat_history=list(request.chat_history),
        )
    except (ValueError, RuntimeError) as exc:
        return {
            **state,
            "sources": [],
            "error": str(exc),
            "timings": {**state.get("timings", {}), "retrieve_ms": round((time.perf_counter() - t0) * 1000, 1)},
        }
    return {
        **state,
        "sources": sources,
        "timings": {**state.get("timings", {}), "retrieve_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }


def _node_generate_answer(state: RAGState) -> RAGState:
    t0 = time.perf_counter()
    request = state["request"]
    if state.get("error"):
        answer = f"Error en el pipeline: {state['error']}"
    else:
        answer = generate(
            query=request.query,
            sources=state["sources"],
            effort_mode=request.effort_mode,
            kb_configs=state["kb_configs"],
            chat_history=list(request.chat_history),
        )
    return {
        **state,
        "answer": answer,
        "timings": {**state.get("timings", {}), "generate_ms": round((time.perf_counter() - t0) * 1000, 1)},
    }


# ---------------------------------------------------------------------------
# Compilación del grafo (una sola vez)
# ---------------------------------------------------------------------------

def _build_graph() -> Any:
    graph = StateGraph(RAGState)
    graph.add_node("validate_and_load", _node_validate_and_load)
    graph.add_node("prepare_query", _node_prepare_query)
    graph.add_node("retrieve_multi_kb", _node_retrieve_multi_kb)
    graph.add_node("generate_answer", _node_generate_answer)

    graph.set_entry_point("validate_and_load")
    graph.add_edge("validate_and_load", "prepare_query")
    graph.add_edge("prepare_query", "retrieve_multi_kb")
    graph.add_edge("retrieve_multi_kb", "generate_answer")
    graph.add_edge("generate_answer", END)

    return graph.compile()


_GRAPH = _build_graph()


# ---------------------------------------------------------------------------
# Función pública
# ---------------------------------------------------------------------------

def run_rag_query(request: QueryRequest) -> QueryResponse:
    """
    Punto de entrada de la capa de IA.
    Orquesta validación, preparación de consulta, recuperación y generación.

    Args:
        request: QueryRequest validado con query, kb_ids, effort_mode y chat_history.

    Returns:
        QueryResponse con answer, sources y metadata de latencia.
    """
    t_total = time.perf_counter()

    initial_state: RAGState = {
        "request": request,
        "kb_configs": [],
        "effective_query": request.query,
        "sources": [],
        "answer": "",
        "timings": {},
        "error": None,
    }

    final_state = _GRAPH.invoke(initial_state)

    total_ms = round((time.perf_counter() - t_total) * 1000, 1)
    timings = final_state.get("timings", {})
    timings["total_ms"] = total_ms

    return QueryResponse(
        answer=final_state["answer"],
        effort_mode=request.effort_mode,
        used_kb_ids=request.kb_ids,
        sources=final_state.get("sources", []),
        metadata={
            "timings_ms": timings,
            "effective_query": final_state.get("effective_query", request.query),
            "sources_count": len(final_state.get("sources", [])),
            "error": final_state.get("error"),
        },
    )
