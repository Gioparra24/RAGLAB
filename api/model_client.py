"""
Cliente asíncrono reutilizable para el proveedor LLM (OpenAI-compatible).

Responsabilidades:
- Mantener una instancia AsyncOpenAI por proceso (patrón singleton).
- Enviar mensajes al modelo con timeout finito y sin reintentos automáticos.
- Traducir las excepciones del SDK a errores tipados de la API.
- No imprimir nada en consola ni exponer secretos.
"""
from __future__ import annotations

import httpx
import openai

from api.config import settings


class LLMConfigError(Exception):
    """Clave ausente, modelo no válido u otro problema de configuración."""


class LLMAuthError(Exception):
    """La clave fue rechazada por el proveedor (401/403)."""


class LLMQuotaError(Exception):
    """Límite de cuota o de tasa alcanzado en el proveedor (429)."""


class LLMUnavailableError(Exception):
    """El proveedor devolvió 5xx o no está disponible."""


class LLMConnectionError(Exception):
    """No se pudo conectar al proveedor (red, DNS, TLS)."""


class LLMBadResponseError(Exception):
    """El proveedor respondió con un formato inesperado o contenido vacío."""


class LLMTimeoutError(Exception):
    """La petición superó el tiempo límite configurado."""


_client: openai.AsyncOpenAI | None = None


def _get_client() -> openai.AsyncOpenAI:
    """Devuelve la instancia reutilizable, creándola si no existe todavía."""
    global _client
    if _client is None:
        if not settings.api_key_configured:
            raise LLMConfigError(
                "OPENAI_API_KEY no está configurada. "
                "Añade la clave al archivo .env de la raíz del proyecto."
            )
        _client = openai.AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
            timeout=httpx.Timeout(settings.llm_timeout),
        )
    return _client


async def chat_completion(messages: list[dict]) -> str:
    """
    Llama al modelo con la lista de mensajes y devuelve el texto de la respuesta.

    Parámetros
    ----------
    messages:
        Lista de dicts con 'role' y 'content', en el orden en que deben enviarse.

    Devuelve
    --------
    El texto de la respuesta del modelo (str no vacío).

    Lanza
    -----
    LLMConfigError, LLMAuthError, LLMQuotaError, LLMUnavailableError,
    LLMConnectionError, LLMBadResponseError, LLMTimeoutError.
    """
    if not settings.api_key_configured:
        raise LLMConfigError("OPENAI_API_KEY no está configurada.")

    client = _get_client()

    try:
        response = await client.chat.completions.create(
            model=settings.model,
            messages=messages,
        )
    except openai.APITimeoutError:
        raise LLMTimeoutError("La petición al proveedor superó el tiempo límite.")
    except openai.AuthenticationError:
        raise LLMAuthError("La clave de API fue rechazada por el proveedor.")
    except openai.RateLimitError:
        raise LLMQuotaError("Límite de cuota o de tasa alcanzado en el proveedor.")
    except openai.APIStatusError as exc:
        status = exc.status_code
        if status >= 500:
            raise LLMUnavailableError(f"El proveedor devolvió un error de servidor ({status}).")
        raise LLMBadResponseError(f"El proveedor rechazó la petición ({status}).")
    except openai.APIConnectionError:
        raise LLMConnectionError(
            "No se pudo conectar con el proveedor. Verifica la red o la URL base."
        )

    try:
        text = response.choices[0].message.content
    except (IndexError, AttributeError):
        raise LLMBadResponseError("El proveedor devolvió una respuesta sin contenido de texto.")

    if not text or not text.strip():
        raise LLMBadResponseError("El proveedor devolvió un texto de respuesta vacío.")

    return text
