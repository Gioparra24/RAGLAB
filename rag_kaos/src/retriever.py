"""
retriever.py — Recuperación multi-KB con soporte de modos normal y alto.

Flujo:
  1. Valida que todas las kb_ids existan, estén activas y el índice sea compatible.
  2. Para cada base, carga el FAISS local con su modelo de embeddings propio.
  3. Recupera top_k fragmentos filtrados por min_score.
  4. En modo 'alto': expande la consulta con chat_history y aplica
     reordenamiento léxico + deduplicación antes de devolver.
  5. Devuelve list[SourceItem] ordenado por relevancia descendente.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

from .contracts import EffortMode, SourceItem
from .ingest import _build_embeddings, _vector_store_dir
from .registry import check_index_compatibility, get_kb, validate_kb_ids

_HERE = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Expansión de consulta (modo alto)
# ---------------------------------------------------------------------------

def _expand_query(query: str, chat_history: list) -> str:
    """
    Enriquece la consulta con el contexto reciente del historial.
    Extrae las últimas dos preguntas del usuario y los sustantivos clave
    del último turno del asistente para ampliar el vocabulario de búsqueda.
    No llama a ningún LLM: es una normalización determinista y ligera.
    """
    extra_terms: list[str] = []

    # Últimos 4 turnos del historial (máximo)
    recent = chat_history[-4:] if len(chat_history) > 4 else chat_history

    for turn in recent:
        if turn.role == "user":
            # Agrega fragmentos de las preguntas previas del usuario
            words = re.findall(r"\b[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{4,}\b", turn.content)
            extra_terms.extend(words[:6])
        elif turn.role == "assistant":
            # Sustantivos largos de la respuesta anterior (heurística simple)
            words = re.findall(r"\b[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{6,}\b", turn.content)
            extra_terms.extend(words[:4])

    if not extra_terms:
        return query

    # Deduplicar preservando orden, ignorando términos ya en la query
    query_lower = query.lower()
    unique = []
    seen = set()
    for t in extra_terms:
        tl = t.lower()
        if tl not in query_lower and tl not in seen:
            unique.append(t)
            seen.add(tl)

    if unique:
        return query + " " + " ".join(unique[:8])
    return query


# ---------------------------------------------------------------------------
# Reordenamiento léxico (modo alto)
# ---------------------------------------------------------------------------

def _keyword_overlap(query: str, text: str) -> float:
    """Fracción de palabras clave de la query (≥4 letras) presentes en el texto."""
    words = set(re.findall(r"\b[a-záéíóúüñA-ZÁÉÍÓÚÜÑ]{4,}\b", query.lower()))
    if not words:
        return 0.0
    text_lower = text.lower()
    matches = sum(1 for w in words if w in text_lower)
    return matches / len(words)


def _rerank(items: list[SourceItem], query: str, top_k: int) -> list[SourceItem]:
    """
    Reordena combinando similitud semántica (score) y solapamiento léxico.
    Elimina duplicados por similitud de snippet (solapamiento >85%).
    """
    # Deduplicar: retiene el item de mayor score cuando los snippets son muy similares
    seen_snippets: list[str] = []
    deduped: list[SourceItem] = []
    for item in items:
        norm = item.snippet.lower().strip()
        is_dup = any(
            len(set(norm.split()) & set(s.split())) / max(len(norm.split()), 1) > 0.85
            for s in seen_snippets
        )
        if not is_dup:
            deduped.append(item)
            seen_snippets.append(norm)

    # Puntaje combinado: 70% semántico + 30% léxico
    def combined_score(item: SourceItem) -> float:
        lex = _keyword_overlap(query, item.snippet)
        return 0.70 * item.score + 0.30 * lex

    ranked = sorted(deduped, key=combined_score, reverse=True)
    return ranked[:top_k]


# ---------------------------------------------------------------------------
# Función principal
# ---------------------------------------------------------------------------

def retrieve(
    query: str,
    kb_ids: list[str],
    effort_mode: EffortMode,
    chat_history: list | None = None,
) -> list[SourceItem]:
    """
    Recupera fragmentos relevantes de una o varias bases de conocimiento.

    Args:
        query:        Consulta del usuario.
        kb_ids:       Bases a consultar.
        effort_mode:  'normal' o 'alto'.
        chat_history: Historial previo de la sesión (ChatTurn list).

    Returns:
        list[SourceItem] ordenado por relevancia.

    Raises:
        ValueError:   Si alguna kb_id no existe o está inactiva.
        RuntimeError: Si el índice vectorial es incompatible o inexistente.
    """
    from langchain_community.vectorstores import FAISS
    import warnings
    warnings.filterwarnings("ignore")

    if chat_history is None:
        chat_history = []

    # 1. Validar bases
    configs = validate_kb_ids(kb_ids)
    for config in configs:
        check_index_compatibility(config.kb_id)

    # 2. Expandir consulta en modo alto
    effective_query = query
    if effort_mode == "alto" and chat_history:
        effective_query = _expand_query(query, chat_history)

    # 3. Recuperar desde cada base
    all_items: list[SourceItem] = []

    for config in configs:
        _, secrets = get_kb(config.kb_id)
        mode_cfg = config.high_mode if effort_mode == "alto" else config.normal_mode
        top_k = mode_cfg.top_k
        min_score = mode_cfg.min_score

        embeddings = _build_embeddings(config, secrets)
        vs_dir = _vector_store_dir(config.kb_id)

        vectorstore = FAISS.load_local(
            str(vs_dir),
            embeddings,
            allow_dangerous_deserialization=True,
        )

        # similarity_search_with_relevance_scores devuelve (Document, float)
        # El score es similitud coseno (0–1 tras normalización)
        results = vectorstore.similarity_search_with_relevance_scores(
            effective_query,
            k=top_k,
        )

        for doc, score in results:
            if score < min_score:
                continue
            meta = doc.metadata
            all_items.append(
                SourceItem(
                    kb_id=meta.get("kb_id", config.kb_id),
                    kb_name=meta.get("kb_name", config.name),
                    document=meta.get("document", "desconocido"),
                    location=meta.get("location", ""),
                    snippet=doc.page_content,
                    score=round(float(score), 4),
                )
            )

    # 4. En modo alto, reranking global + deduplicación
    if effort_mode == "alto":
        # top_k global = máximo high_mode.top_k de todas las bases
        global_top_k = max(c.high_mode.top_k for c in configs)
        all_items = _rerank(all_items, effective_query, top_k=global_top_k)
    else:
        # Modo normal: solo ordenar por score
        all_items.sort(key=lambda x: x.score, reverse=True)

    return all_items
