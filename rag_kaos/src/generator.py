"""
generator.py — Generación de respuestas a partir de fragmentos recuperados.

Estrategia dual:
  - Si OPENAI_API_KEY está configurada: llama al LLM via ChatOpenAI (OpenRouter)
    con reintentos automáticos usando tenacity.
  - Si no hay API key: activa el sintetizador extractivo determinista que
    construye la respuesta directamente desde los SourceItem recuperados,
    permitiendo que el flujo E2E sea completamente testeable offline.
"""
from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Optional

warnings.filterwarnings("ignore")

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

from .contracts import EffortMode, SourceItem
from .registry import _load_global_env

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent.parent

# Modelos por defecto — usar modelos gratuitos disponibles en OpenRouter
_DEFAULT_MODEL = "google/gemma-4-31b-it:free"
_HIGH_MODEL = "google/gemma-4-31b-it:free"
_BASE_URL = "https://openrouter.ai/api/v1"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt(system_prompts: list[str], kb_names: list[str]) -> str:
    base = (
        "Eres un asistente de IA que responde ÚNICAMENTE con base en los fragmentos "
        "de documentos recuperados que se te proporcionan a continuación. "
        "NUNCA inventes información que no esté respaldada en los fragmentos. "
        "Si la información solicitada no aparece en los fragmentos, responde exactamente: "
        "'No encontré información suficiente en las bases seleccionadas para responder esta consulta.' "
        "Cita siempre la fuente entre corchetes con el formato [Nombre de la base — documento]. "
        f"Las bases consultadas son: {', '.join(kb_names)}.\n\n"
    )
    if system_prompts:
        base += "Instrucciones adicionales del dominio:\n"
        for prompt in system_prompts:
            base += f"- {prompt}\n"
    return base


def _build_user_prompt(query: str, sources: list[SourceItem], chat_history: list) -> str:
    context_parts: list[str] = []
    for i, src in enumerate(sources, start=1):
        context_parts.append(
            f"[Fragmento {i}] [{src.kb_name} — {src.document}] "
            f"(sección: {src.location}, relevancia: {src.score:.2f})\n{src.snippet}"
        )

    context = "\n\n".join(context_parts) if context_parts else "(sin fragmentos relevantes)"

    history_text = ""
    if chat_history:
        lines = []
        for turn in chat_history[-6:]:  # últimos 6 turnos
            role = "Usuario" if turn.role == "user" else "Asistente"
            lines.append(f"{role}: {turn.content}")
        history_text = "\n".join(lines) + "\n\n"

    return (
        f"{history_text}"
        f"Fragmentos recuperados:\n\n{context}\n\n"
        f"Pregunta del usuario: {query}\n\n"
        "Responde en español, de forma clara y completa, citando los fragmentos usados."
    )


# ---------------------------------------------------------------------------
# Sintetizador extractivo (fallback sin API key)
# ---------------------------------------------------------------------------

def _extractive_response(query: str, sources: list[SourceItem]) -> str:
    """
    Construye una respuesta determinista sin LLM seleccionando y ordenando
    los fragmentos más relevantes para la consulta.
    """
    if not sources:
        return (
            "No encontré información suficiente en las bases seleccionadas "
            "para responder esta consulta."
        )

    lines = [
        f"Basado en los documentos recuperados, se encontró la siguiente información "
        f"relacionada con «{query}»:\n"
    ]
    for src in sources[:5]:  # máximo 5 fragmentos en respuesta extractiva
        lines.append(
            f"• [{src.kb_name} — {src.document}] "
            f"(relevancia: {src.score:.2f}):\n  {src.snippet.strip()}"
        )

    lines.append(
        "\n[Respuesta generada de forma extractiva — sin LLM activo. "
        "Configura OPENAI_API_KEY en secrets/llm_providers.env para respuestas generativas.]"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Llamada al LLM con reintentos
# ---------------------------------------------------------------------------

@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    reraise=True,
)
def _call_llm(
    system_prompt: str,
    user_prompt: str,
    model: str,
    max_tokens: int,
    temperature: float,
    api_key: str,
    base_url: str,
) -> str:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage
    import warnings
    warnings.filterwarnings("ignore")

    # Detectar versión de langchain-openai: 0.x usa openai_api_key/openai_api_base,
    # 1.x usa api_key/base_url
    try:
        import langchain_openai
        lc_version = tuple(int(x) for x in langchain_openai.__version__.split(".")[:2])
    except Exception:
        lc_version = (1, 0)

    if lc_version[0] == 0:
        llm = ChatOpenAI(
            model_name=model,
            openai_api_key=api_key,
            openai_api_base=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    else:
        llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    response = llm.invoke(messages)
    return response.content.strip()


# ---------------------------------------------------------------------------
# Función principal
# ---------------------------------------------------------------------------

def generate(
    query: str,
    sources: list[SourceItem],
    effort_mode: EffortMode,
    kb_configs: list,                # list[KBConfig]
    chat_history: list | None = None,
) -> str:
    """
    Genera la respuesta final a partir de los SourceItem recuperados.

    Args:
        query:       Consulta del usuario.
        sources:     Fragmentos recuperados por retriever.py.
        effort_mode: 'normal' o 'alto'.
        kb_configs:  Configuraciones de las bases consultadas.
        chat_history: Historial previo (ChatTurn list).

    Returns:
        Texto de respuesta en español.
    """
    if chat_history is None:
        chat_history = []

    global_secrets = _load_global_env()
    api_key = global_secrets.get("OPENAI_API_KEY", "").strip()
    base_url = global_secrets.get("OPENAI_BASE_URL", _BASE_URL).strip() or _BASE_URL

    system_prompts = [cfg.system_prompt for cfg in kb_configs]
    kb_names = [cfg.name for cfg in kb_configs]

    # Si no hay API key, usa el sintetizador extractivo
    if not api_key or api_key.startswith("sk-or-v1-..."):
        logger.info("Sin API key configurada — usando sintetizador extractivo")
        return _extractive_response(query, sources)

    # Selecciona modelo según esfuerzo
    if effort_mode == "alto":
        model = global_secrets.get("HIGH_EFFORT_LLM_MODEL", _HIGH_MODEL) or _HIGH_MODEL
        # Usa max_tokens del high_mode de la primera KB (o 1200 por defecto)
        max_tokens = kb_configs[0].high_mode.max_tokens if kb_configs else 1200
        temperature = kb_configs[0].high_mode.temperature if kb_configs else 0.2
    else:
        model = global_secrets.get("DEFAULT_LLM_MODEL", _DEFAULT_MODEL) or _DEFAULT_MODEL
        max_tokens = kb_configs[0].normal_mode.max_tokens if kb_configs else 500
        temperature = kb_configs[0].normal_mode.temperature if kb_configs else 0.1

    system_prompt = _build_system_prompt(system_prompts, kb_names)
    user_prompt = _build_user_prompt(query, sources, chat_history)

    try:
        return _call_llm(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url,
        )
    except Exception as exc:
        logger.warning("LLM falló tras reintentos: %s — usando sintetizador extractivo", exc)
        return _extractive_response(query, sources)
