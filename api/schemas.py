"""
Modelos Pydantic para la validación de peticiones y respuestas de la API.

Reglas de negocio aplicadas aquí:
- question: 1-8000 caracteres, recortado de espacios en los extremos.
- history: lista opcional, vacía por defecto; máximo 10 turnos completos (20 mensajes).
  Cada turno es un mensaje user seguido de uno assistant, en ese orden.
  Cada texto de turno: 1-8000 caracteres, recortado.
- Campos extra en la petición se rechazan (model_config extra='forbid').
"""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

MAX_TEXT_LEN = 8000
MAX_TURNS = 10
MAX_HISTORY_LEN = MAX_TURNS * 2  # 20 mensajes


class HistoryMessage(BaseModel):
    """Un mensaje individual de historial: role + content."""

    model_config = {"extra": "forbid"}

    role: Literal["user", "assistant"]
    content: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LEN)]

    @field_validator("content", mode="before")
    @classmethod
    def strip_content(cls, v):
        """Recorta espacios en los extremos antes de validar la longitud."""
        if isinstance(v, str):
            return v.strip()
        return v


class ChatRequest(BaseModel):
    """Cuerpo de la petición POST /api/chat."""

    model_config = {"extra": "forbid"}

    question: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LEN)]
    history: list[HistoryMessage] = Field(default_factory=list)
    kb_id: str | None = None  # identificador de base de conocimiento (pre-RAG: ignorado)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, v):
        """Recorta espacios en los extremos antes de validar la longitud."""
        if isinstance(v, str):
            return v.strip()
        return v

    @model_validator(mode="after")
    def validate_history(self):
        """
        Valida el historial completo:
        1. No puede tener más de MAX_HISTORY_LEN mensajes (10 turnos = 20 mensajes).
        2. Debe estar organizado en pares alternados: user, assistant, user, assistant...
           Un historial con número impar de mensajes implica un turno incompleto.
        """
        msgs = self.history
        if len(msgs) > MAX_HISTORY_LEN:
            raise ValueError(
                f"El historial supera el máximo de {MAX_TURNS} turnos completos "
                f"({MAX_HISTORY_LEN} mensajes)."
            )
        if len(msgs) % 2 != 0:
            raise ValueError(
                "El historial tiene un turno incompleto: el número de mensajes "
                "debe ser par (pares user + assistant)."
            )
        for i, msg in enumerate(msgs):
            expected_role = "user" if i % 2 == 0 else "assistant"
            if msg.role != expected_role:
                raise ValueError(
                    f"Turno incompleto o desordenado en el historial: se esperaba "
                    f"'{expected_role}' en la posición {i}, pero se recibió '{msg.role}'."
                )
        return self


class ChatResponse(BaseModel):
    """Cuerpo de la respuesta de POST /api/chat."""

    answer: str
    sources: list = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Cuerpo de la respuesta de GET /api/health."""

    status: Literal["ok"]
    service: Literal["RAGLAB"]


class ErrorDetail(BaseModel):
    """Estructura de error uniforme para todos los endpoints."""

    error: str
    code: str
    message: str
