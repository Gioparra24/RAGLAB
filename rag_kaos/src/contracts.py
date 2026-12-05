"""
contracts.py — Modelos Pydantic v2 que definen el contrato oficial de entrada/salida
de la capa de IA rag_kaos. Ningún otro módulo duplica estas definiciones.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ---------------------------------------------------------------------------
# Tipos base
# ---------------------------------------------------------------------------

EffortMode = Literal["normal", "alto"]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


# ---------------------------------------------------------------------------
# Configuración de base de conocimiento
# ---------------------------------------------------------------------------

class ModeConfig(BaseModel):
    top_k: int = Field(ge=1)
    min_score: float = Field(ge=0.0, le=1.0)
    max_tokens: int = Field(ge=1)
    temperature: float = Field(ge=0.0, le=2.0)
    rerank: bool = False


class KBConfig(BaseModel):
    kb_id: str
    name: str
    description: str
    is_active: bool
    embedding_provider: Literal["huggingface", "openai"]
    embedding_model: str
    chunk_size: int = Field(ge=1)
    chunk_overlap: int = Field(ge=0)
    normal_mode: ModeConfig
    high_mode: ModeConfig
    system_prompt: str

    @model_validator(mode="after")
    def overlap_lt_chunk(self) -> "KBConfig":
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")
        return self


class KBSummary(BaseModel):
    id: str
    name: str
    description: str
    is_active: bool


# ---------------------------------------------------------------------------
# Petición de consulta
# ---------------------------------------------------------------------------

class QueryRequest(BaseModel):
    query: str
    kb_ids: list[str]
    effort_mode: EffortMode = "normal"
    chat_history: list[ChatTurn] = Field(default_factory=list)

    @field_validator("query")
    @classmethod
    def query_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("query no puede estar vacía")
        return v.strip()

    @field_validator("kb_ids")
    @classmethod
    def kb_ids_not_empty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("kb_ids no puede estar vacía; especifica al menos una base de conocimiento")
        return v


# ---------------------------------------------------------------------------
# Respuesta y trazabilidad
# ---------------------------------------------------------------------------

class SourceItem(BaseModel):
    kb_id: str
    kb_name: str
    document: str
    location: str
    snippet: str
    score: float


class QueryResponse(BaseModel):
    answer: str
    effort_mode: EffortMode
    used_kb_ids: list[str]
    sources: list[SourceItem]
    metadata: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Resultado de ingesta
# ---------------------------------------------------------------------------

class IngestResult(BaseModel):
    kb_id: str
    documents_processed: int
    chunks_indexed: int
    embedding_model: str
