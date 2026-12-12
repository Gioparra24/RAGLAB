"""
Rutas de la API: GET /api/health y POST /api/chat.

Responsabilidades:
- Declarar los endpoints y sus contratos HTTP.
- Construir la lista de mensajes para el modelo respetando el orden requerido.
- Traducir los errores del cliente LLM a respuestas HTTP con la estructura estándar.
- No exponer secretos en respuestas ni en registros.
"""
from __future__ import annotations

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from api.model_client import (
    LLMAuthError,
    LLMBadResponseError,
    LLMConfigError,
    LLMConnectionError,
    LLMQuotaError,
    LLMTimeoutError,
    LLMUnavailableError,
    chat_completion,
)
from api.schemas import ChatRequest, ChatResponse, ErrorDetail, HealthResponse

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/api/health", summary="Comprueba que el servicio está activo")
async def health() -> HealthResponse:
    """
    Devuelve 200 con status 'ok' y service 'RAGLAB'.
    No requiere clave de API ni modelo configurado.
    """
    return HealthResponse(status="ok", service="RAGLAB")


@router.post("/api/chat", summary="Envía una pregunta al modelo y recibe una respuesta")
async def chat(request: ChatRequest) -> JSONResponse:
    """
    Recibe 'question' y 'history' (lista opcional de pares user/assistant).

    Orden de mensajes que se envía al modelo:
        [user, assistant] × turnos del historial   +   [user: question actual]

    Devuelve 200 con 'answer' (texto) y 'sources' (lista vacía).
    Devuelve 422 si la validación falla (Pydantic).
    Devuelve 503/502/504 según el tipo de error del proveedor.
    """
    messages = []
    for msg in request.history:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": request.question})

    try:
        answer = await chat_completion(messages)
    except LLMConfigError as exc:
        logger.warning("LLM config error: %s", type(exc).__name__)
        return _error(503, "config_error", "El servicio no está configurado correctamente.")
    except LLMAuthError as exc:
        logger.warning("LLM auth error: %s", type(exc).__name__)
        return _error(503, "auth_error", "La autenticación con el proveedor falló.")
    except LLMQuotaError as exc:
        logger.warning("LLM quota error: %s", type(exc).__name__)
        return _error(503, "quota_error", "Se alcanzó el límite de cuota o de tasa del proveedor.")
    except LLMUnavailableError as exc:
        logger.warning("LLM unavailable: %s", type(exc).__name__)
        return _error(503, "provider_unavailable", "El proveedor no está disponible en este momento.")
    except LLMConnectionError as exc:
        logger.warning("LLM connection error: %s", type(exc).__name__)
        return _error(502, "connection_error", "No se pudo conectar con el proveedor.")
    except LLMBadResponseError as exc:
        logger.warning("LLM bad response: %s", type(exc).__name__)
        return _error(502, "bad_response", "El proveedor devolvió una respuesta inesperada.")
    except LLMTimeoutError as exc:
        logger.warning("LLM timeout: %s", type(exc).__name__)
        return _error(504, "timeout", "La petición al proveedor superó el tiempo límite.")

    return JSONResponse(
        status_code=200,
        content=ChatResponse(answer=answer, sources=[]).model_dump(),
    )


def _error(status: int, code: str, message: str) -> JSONResponse:
    """Construye una respuesta de error con la estructura estándar."""
    body = ErrorDetail(error="error", code=code, message=message)
    return JSONResponse(status_code=status, content=body.model_dump())
