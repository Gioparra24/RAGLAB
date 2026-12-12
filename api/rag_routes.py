from __future__ import annotations

import logging
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, Request, Response
from fastapi.responses import JSONResponse

from api.config import settings
from api.model_client import (
    LLMAuthError,
    LLMBadResponseError,
    LLMConfigError,
    LLMConnectionError,
    LLMQuotaError,
    LLMTimeoutError,
    LLMUnavailableError,
)
from api.rag_errors import RagAPIError
from api.rag_schemas import DocumentStatus, RagChatRequest, RagChatResponse
from api.rag_service import answer_with_documents, model_error_response, process_document
from api.rag_store import DocumentStore
from api.rag_validation import parse_multipart_files

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/rag", tags=["rag"])
store = DocumentStore(settings.rag_data_dir)


@router.post("/documents", status_code=202)
async def upload_documents(
    request: Request,
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    uploads = await parse_multipart_files(request)
    document_ids = [str(uuid4()) for _ in uploads]
    documents = store.create_documents(uploads, document_ids)
    for document in documents:
        background_tasks.add_task(process_document, document["id"], store)
    return JSONResponse(
        status_code=202,
        content={
            "documents": [
                DocumentStatus.model_validate(document).model_dump()
                for document in documents
            ]
        },
    )


@router.get("/documents")
async def list_documents() -> dict:
    documents = [
        DocumentStatus.model_validate(document).model_dump()
        for document in store.list_documents()
    ]
    return {"documents": documents}


@router.get("/documents/{document_id}")
async def get_document(document_id: str) -> dict:
    document = store.get(document_id)
    if document is None:
        raise RagAPIError(404, "document_not_found", "El documento no existe.")
    return DocumentStatus.model_validate(document).model_dump()


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(document_id: str) -> Response:
    if not store.delete(document_id):
        raise RagAPIError(404, "document_not_found", "El documento no existe.")
    return Response(status_code=204)


@router.post("/chat")
async def rag_chat(request: RagChatRequest) -> dict:
    try:
        response = await answer_with_documents(request, store)
    except RagAPIError:
        raise
    except (
        LLMAuthError,
        LLMBadResponseError,
        LLMConfigError,
        LLMConnectionError,
        LLMQuotaError,
        LLMTimeoutError,
        LLMUnavailableError,
    ) as exc:
        raise model_error_response(exc) from exc
    except Exception as exc:
        logger.error("rag_chat_failed error_type=%s", type(exc).__name__)
        raise RagAPIError(
            502,
            "rag_error",
            "No se pudo completar la consulta RAG.",
        ) from exc
    return RagChatResponse.model_validate(response).model_dump()
