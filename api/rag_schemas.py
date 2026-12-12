from __future__ import annotations

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from api.schemas import MAX_TEXT_LEN, MAX_TURNS


class RagHistoryTurn(BaseModel):
    model_config = {"extra": "forbid"}

    user: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LEN)]
    assistant: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LEN)]

    @field_validator("user", "assistant", mode="before")
    @classmethod
    def strip_text(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value


class RagChatRequest(BaseModel):
    model_config = {"extra": "forbid"}

    question: Annotated[str, Field(min_length=1, max_length=MAX_TEXT_LEN)]
    history: list[RagHistoryTurn] = Field(default_factory=list, max_length=MAX_TURNS)
    document_ids: list[str] = Field(min_length=1, max_length=30)

    @field_validator("question", mode="before")
    @classmethod
    def strip_question(cls, value):
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("document_ids")
    @classmethod
    def validate_document_ids(cls, values: list[str]) -> list[str]:
        normalized = []
        for value in values:
            try:
                normalized.append(str(UUID(value)))
            except (TypeError, ValueError, AttributeError) as exc:
                raise ValueError("Cada document_id debe ser un UUID válido.") from exc
        if len(set(normalized)) != len(normalized):
            raise ValueError("document_ids no puede contener ids duplicados.")
        return normalized


class DocumentStatus(BaseModel):
    id: str
    name: str
    size_bytes: int
    fragment_count: int
    status: Literal["queued", "processing", "ready", "failed"]
    error: str | None


class SourceCitation(BaseModel):
    id: str
    document_id: str
    name: str
    page: int | None
    excerpt: str


class RagChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation]
    abstained: bool
