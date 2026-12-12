from __future__ import annotations

from threading import Lock

from api.rag_config import get_rag_config

_model = None
_model_lock = Lock()
_encode_lock = Lock()


def _get_model():
    global _model
    if _model is None:
        with _model_lock:
            if _model is None:
                from langchain_huggingface import HuggingFaceEmbeddings

                config = get_rag_config()
                _model = HuggingFaceEmbeddings(
                    model_name=config["embedding_model"],
                    model_kwargs={"device": config["embedding_device"]},
                    encode_kwargs={
                        "normalize_embeddings": config["normalize_embeddings"]
                    },
                )
    return _model


def embed_documents(texts: list[str]) -> list[list[float]]:
    model = _get_model()
    with _encode_lock:
        return model.embed_documents(texts)


def embed_query(text: str) -> list[float]:
    model = _get_model()
    with _encode_lock:
        return model.embed_query(text)
