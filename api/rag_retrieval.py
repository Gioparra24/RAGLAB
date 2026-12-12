from __future__ import annotations

import math
from uuid import uuid4

from api.rag_embeddings import embed_query
from api.rag_store import DocumentStore

TOP_K = 4
MIN_COSINE_SIMILARITY = 0.30


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Los vectores de embeddings tienen dimensiones distintas.")
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    dot_product = sum(a * b for a, b in zip(left, right))
    return dot_product / (left_norm * right_norm)


def retrieve(
    query: str,
    document_ids: list[str],
    store: DocumentStore,
) -> list[dict]:
    query_vector = embed_query(query)
    candidates = []
    for document_id in document_ids:
        metadata = store.get(document_id)
        if metadata is None or metadata["status"] != "ready":
            continue
        fragments, vectors = store.load_index(document_id)
        if len(fragments) != len(vectors):
            raise ValueError("El índice del documento está incompleto.")
        for fragment, vector in zip(fragments, vectors):
            score = cosine_similarity(query_vector, vector)
            if score > MIN_COSINE_SIMILARITY:
                candidates.append(
                    {
                        "id": fragment["id"],
                        "document_id": document_id,
                        "name": metadata["name"],
                        "page": fragment["page"],
                        "text": fragment["text"],
                        "score": score,
                    }
                )
    candidates.sort(key=lambda result: result["score"], reverse=True)
    return candidates[:TOP_K]


def add_fragment_ids(fragments: list[dict]) -> list[dict]:
    return [{**fragment, "id": str(uuid4())} for fragment in fragments]
