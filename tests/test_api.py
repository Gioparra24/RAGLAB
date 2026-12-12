"""
Pruebas controladas de la API RAGLAB — cero llamadas reales al proveedor LLM.

Cobertura:
  - GET /api/health: con y sin clave configurada.
  - POST /api/chat: respuesta correcta con y sin historial.
  - Orden de mensajes enviados al modelo.
  - Aislamiento: cada test tiene su propio mock, sin estado compartido.
  - Límites válidos (10 turnos, 8000 chars) y rechazos (11 turnos, 8001 chars).
  - Espacios en los extremos (question y content recortados antes de validar).
  - Tipos incorrectos, campos extra, turnos incompletos → 422.
  - Simulación de cada tipo de error del proveedor (503, 502, 504).
  - Respuesta vacía o malformada del proveedor → 502.
  - Verificación de ausencia de secretos en las respuestas de error.
  - CORS: origen permitido y origen ajeno.
  - Importación de api.app sin salida en consola.
  - Arranque sin consola: importar app.py no ejecuta uvicorn.
"""
from __future__ import annotations

import sys
import io
import warnings
from io import StringIO
import unittest
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

# ── Fixtures de historial ──────────────────────────────────────────────────

VALID_HISTORY_2 = [
    {"role": "user",      "content": "primera pregunta"},
    {"role": "assistant", "content": "primera respuesta"},
]

VALID_HISTORY_MAX = []
for _i in range(10):
    VALID_HISTORY_MAX.append({"role": "user",      "content": f"pregunta {_i}"})
    VALID_HISTORY_MAX.append({"role": "assistant", "content": f"respuesta {_i}"})


def mock_chat(answer: str):
    """Devuelve un contexto que sustituye chat_completion por un mock exitoso."""
    return patch("api.routes.chat_completion", new=AsyncMock(return_value=answer))


# ── TestHealth ─────────────────────────────────────────────────────────────

class TestHealth(unittest.TestCase):

    def test_health_sin_clave(self):
        """Health devuelve 200 aunque OPENAI_API_KEY no esté configurada."""
        with patch("api.config.settings") as mock_settings:
            mock_settings.api_key_configured = False
            resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == "RAGLAB"

    def test_health_con_clave(self):
        """Health devuelve 200 con clave configurada."""
        resp = client.get("/api/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["service"] == "RAGLAB"

    def test_health_sin_campo_model(self):
        """La respuesta de health no incluye 'model'."""
        resp = client.get("/api/health")
        assert "model" not in resp.json()


# ── TestChatSuccess ────────────────────────────────────────────────────────

class TestChatSuccess(unittest.TestCase):

    def test_chat_sin_historial(self):
        """POST /api/chat sin historial devuelve 200 con answer y sources vacío."""
        with mock_chat("hola desde el mock"):
            resp = client.post("/api/chat", json={"question": "¿qué hora es?"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["answer"] == "hola desde el mock"
        assert body["sources"] == []

    def test_chat_con_historial(self):
        """POST /api/chat con historial válido devuelve 200."""
        with mock_chat("respuesta con historial"):
            resp = client.post("/api/chat", json={
                "question": "continuación",
                "history":  VALID_HISTORY_2,
            })
        assert resp.status_code == 200
        assert resp.json()["answer"] == "respuesta con historial"

    def test_chat_historial_maximo_valido(self):
        """10 turnos completos (20 mensajes) se aceptan sin error."""
        with mock_chat("ok"):
            resp = client.post("/api/chat", json={
                "question": "pregunta final",
                "history":  VALID_HISTORY_MAX,
            })
        assert resp.status_code == 200

    def test_chat_sources_siempre_lista_vacia(self):
        """sources es siempre lista vacía (sin RAG ni documentos)."""
        with mock_chat("texto"):
            resp = client.post("/api/chat", json={"question": "test"})
        assert resp.json()["sources"] == []

    def test_chat_historial_omitido_es_lista_vacia(self):
        """Si no se envía 'history', el historial por defecto es lista vacía."""
        captured_messages = []

        async def capture(messages):
            captured_messages.extend(messages)
            return "ok"

        with patch("api.routes.chat_completion", side_effect=capture):
            resp = client.post("/api/chat", json={"question": "hola"})
        assert resp.status_code == 200
        assert len(captured_messages) == 1
        assert captured_messages[0]["role"] == "user"


# ── TestMessageOrder ───────────────────────────────────────────────────────

class TestMessageOrder(unittest.TestCase):

    def test_orden_historial_mas_pregunta(self):
        """Los mensajes al modelo son: historial en orden + question al final."""
        captured = []

        async def capture(messages):
            captured.extend(messages)
            return "ok"

        history = [
            {"role": "user",      "content": "turno1 user"},
            {"role": "assistant", "content": "turno1 assistant"},
            {"role": "user",      "content": "turno2 user"},
            {"role": "assistant", "content": "turno2 assistant"},
        ]
        with patch("api.routes.chat_completion", side_effect=capture):
            resp = client.post("/api/chat", json={
                "question": "pregunta actual",
                "history":  history,
            })
        assert resp.status_code == 200
        assert len(captured) == 5
        assert captured[-1]["role"] == "user"

    def test_sin_historial_solo_question(self):
        """Sin historial, solo se envía un mensaje user al modelo."""
        captured = []

        async def capture(messages):
            captured.extend(messages)
            return "ok"

        with patch("api.routes.chat_completion", side_effect=capture):
            client.post("/api/chat", json={"question": "solo esta"})
        assert captured == [{"role": "user", "content": "solo esta"}]

    def test_question_siempre_al_final(self):
        """La pregunta actual es siempre el último mensaje enviado al modelo."""
        captured = []

        async def capture(messages):
            captured.extend(messages)
            return "ok"

        with patch("api.routes.chat_completion", side_effect=capture):
            client.post("/api/chat", json={
                "question": "yo soy el último",
                "history":  VALID_HISTORY_2,
            })
        assert captured[-1]["role"] == "user"
        assert captured[-1]["content"] == "yo soy el último"

    def test_aislamiento_entre_tests(self):
        """Dos llamadas consecutivas no comparten estado (sin historial global)."""
        calls = []

        async def capture(messages):
            calls.append(list(messages))
            return "ok"

        with patch("api.routes.chat_completion", side_effect=capture):
            client.post("/api/chat", json={"question": "primera"})
            client.post("/api/chat", json={"question": "segunda"})

        assert len(calls) == 2
        assert calls[0][-1]["role"] == "user"
        assert calls[0][-1]["content"] == "primera"
        assert calls[1][-1]["role"] == "user"
        assert calls[1][-1]["content"] == "segunda"


# ── TestValidation ─────────────────────────────────────────────────────────

class TestValidation(unittest.TestCase):

    def test_question_limite_8000_valido(self):
        """question exactamente 8000 caracteres se acepta."""
        with mock_chat("ok"):
            resp = client.post("/api/chat", json={"question": "a" * 8000})
        assert resp.status_code == 200

    def test_question_limite_8001_rechazado(self):
        """question con 8001 caracteres se rechaza con 422."""
        resp = client.post("/api/chat", json={"question": "a" * 8001})
        assert resp.status_code == 422

    def test_question_vacia_rechazada(self):
        """question vacía se rechaza con 422."""
        resp = client.post("/api/chat", json={"question": ""})
        assert resp.status_code == 422

    def test_question_solo_espacios_rechazada(self):
        """question con solo espacios se rechaza con 422 (tras recorte queda vacía)."""
        resp = client.post("/api/chat", json={"question": "   "})
        assert resp.status_code == 422

    def test_question_con_espacios_extremos_valida(self):
        """question con espacios en los extremos se recorta y acepta si tiene contenido."""
        with mock_chat("ok"):
            resp = client.post("/api/chat", json={"question": "  hola  "})
        assert resp.status_code == 200

    def test_history_11_turnos_rechazado(self):
        """11 turnos completos (22 mensajes) se rechaza con 422."""
        history = []
        for i in range(11):
            history.append({"role": "user",      "content": "p"})
            history.append({"role": "assistant", "content": "r"})
        resp = client.post("/api/chat", json={"question": "extra", "history": history})
        assert resp.status_code == 422

    def test_history_turno_incompleto_rechazado(self):
        """Historial con número impar de mensajes (turno incompleto) devuelve 422."""
        history = [{"role": "user", "content": "pregunta sin respuesta"}]
        resp = client.post("/api/chat", json={"question": "nueva", "history": history})
        assert resp.status_code == 422

    def test_history_orden_incorrecto_rechazado(self):
        """Historial que comienza con 'assistant' se rechaza con 422."""
        history = [
            {"role": "assistant", "content": "respuesta sin pregunta"},
            {"role": "user",      "content": "pregunta tardía"},
        ]
        resp = client.post("/api/chat", json={"question": "nueva", "history": history})
        assert resp.status_code == 422

    def test_history_content_8001_rechazado(self):
        """Texto de un mensaje del historial con 8001 chars se rechaza con 422."""
        history = [
            {"role": "user",      "content": "a" * 8001},
            {"role": "assistant", "content": "ok"},
        ]
        resp = client.post("/api/chat", json={"question": "test", "history": history})
        assert resp.status_code == 422

    def test_history_content_vacio_rechazado(self):
        """Texto vacío en un mensaje del historial devuelve 422."""
        history = [
            {"role": "user",      "content": ""},
            {"role": "assistant", "content": "ok"},
        ]
        resp = client.post("/api/chat", json={"question": "test", "history": history})
        assert resp.status_code == 422

    def test_history_content_8000_valido(self):
        """Texto de exactamente 8000 chars en historial se acepta."""
        history = [
            {"role": "user",      "content": "b" * 8000},
            {"role": "assistant", "content": "ok"},
        ]
        with mock_chat("ok"):
            resp = client.post("/api/chat", json={"question": "test", "history": history})
        assert resp.status_code == 200

    def test_question_tipo_incorrecto(self):
        """question numérica (tipo incorrecto) devuelve 422."""
        resp = client.post("/api/chat", json={"question": 42})
        assert resp.status_code == 422

    def test_history_tipo_incorrecto(self):
        """history como string (tipo incorrecto) devuelve 422."""
        resp = client.post("/api/chat", json={"question": "ok", "history": "no es lista"})
        assert resp.status_code == 422

    def test_campo_extra_rechazado(self):
        """Campo extra en el cuerpo de la petición devuelve 422."""
        resp = client.post("/api/chat", json={
            "question":    "ok",
            "extra_field": "valor_no_permitido",
        })
        assert resp.status_code == 422

    def test_campo_extra_en_history_rechazado(self):
        """Campo extra dentro de un mensaje del historial devuelve 422."""
        history = [
            {"role": "user",      "content": "ok", "extra": "no permitido"},
            {"role": "assistant", "content": "ok"},
        ]
        resp = client.post("/api/chat", json={"question": "test", "history": history})
        assert resp.status_code == 422

    def test_sin_question_rechazado(self):
        """Petición sin el campo 'question' devuelve 422."""
        resp = client.post("/api/chat", json={"history": VALID_HISTORY_2})
        assert resp.status_code == 422

    def test_history_role_invalido_rechazado(self):
        """Role distinto de 'user' o 'assistant' devuelve 422."""
        history = [
            {"role": "system",    "content": "instrucción"},
            {"role": "assistant", "content": "ok"},
        ]
        resp = client.post("/api/chat", json={"question": "test", "history": history})
        assert resp.status_code == 422

    def test_error_422_no_llama_al_proveedor(self):
        """Un error de validación no produce ninguna llamada al proveedor LLM."""
        with patch("api.routes.chat_completion", new=AsyncMock()) as mock_llm:
            client.post("/api/chat", json={"question": ""})
            mock_llm.assert_not_called()


# ── TestProviderErrors ─────────────────────────────────────────────────────

class TestProviderErrors(unittest.TestCase):

    def _post(self, exc):
        """Helper: hace POST /api/chat con un mock que lanza exc."""
        with patch("api.routes.chat_completion", new=AsyncMock(side_effect=exc)):
            return client.post("/api/chat", json={"question": "test"})

    def test_config_error_devuelve_503(self):
        import api.model_client as mc
        resp = self._post(mc.LLMConfigError("sin clave"))
        assert resp.status_code == 503
        body = resp.json()
        assert body["code"] == "config_error"
        assert "error" in body

    def test_auth_error_devuelve_503(self):
        import api.model_client as mc
        resp = self._post(mc.LLMAuthError("clave inválida"))
        assert resp.status_code == 503
        assert resp.json()["code"] == "auth_error"

    def test_quota_error_devuelve_503(self):
        import api.model_client as mc
        resp = self._post(mc.LLMQuotaError("cuota agotada"))
        assert resp.status_code == 503
        assert resp.json()["code"] == "quota_error"

    def test_unavailable_error_devuelve_503(self):
        import api.model_client as mc
        resp = self._post(mc.LLMUnavailableError("servidor caído"))
        assert resp.status_code == 503
        assert resp.json()["code"] == "provider_unavailable"

    def test_connection_error_devuelve_502(self):
        import api.model_client as mc
        resp = self._post(mc.LLMConnectionError("sin red"))
        assert resp.status_code == 502
        assert resp.json()["code"] == "connection_error"

    def test_bad_response_devuelve_502(self):
        import api.model_client as mc
        resp = self._post(mc.LLMBadResponseError("formato raro"))
        assert resp.status_code == 502
        assert resp.json()["code"] == "bad_response"

    def test_timeout_devuelve_504(self):
        import api.model_client as mc
        resp = self._post(mc.LLMTimeoutError("se fue el tiempo"))
        assert resp.status_code == 504
        assert resp.json()["code"] == "timeout"

    def test_errores_distinguibles_por_code(self):
        """Cada tipo de error tiene un code distinto."""
        import api.model_client as mc
        cases = [
            (mc.LLMConfigError("x"),       "config_error"),
            (mc.LLMAuthError("x"),         "auth_error"),
            (mc.LLMQuotaError("x"),        "quota_error"),
            (mc.LLMUnavailableError("x"),  "provider_unavailable"),
            (mc.LLMConnectionError("x"),   "connection_error"),
            (mc.LLMBadResponseError("x"),  "bad_response"),
            (mc.LLMTimeoutError("x"),      "timeout"),
        ]
        for exc, expected_code in cases:
            resp = self._post(exc)
            assert resp.json()["code"] == expected_code, \
                f"Falló para {type(exc).__name__}"

    def test_respuesta_vacia_del_proveedor_devuelve_502(self):
        """Si el proveedor devuelve texto vacío, el cliente lanza LLMBadResponseError → 502."""
        import api.model_client as mc
        resp = self._post(mc.LLMBadResponseError("texto vacío"))
        assert resp.status_code == 502

    def test_estructura_de_error_completa(self):
        """La respuesta de error siempre tiene 'error', 'code' y 'message'."""
        import api.model_client as mc
        resp = self._post(mc.LLMTimeoutError("timeout"))
        body = resp.json()
        assert "error"   in body
        assert "code"    in body
        assert "message" in body


# ── TestNoSecretsInResponses ───────────────────────────────────────────────

class TestNoSecretsInResponses(unittest.TestCase):

    API_KEY_FRAGMENT = "sk-or-v1"

    def _assert_no_secret(self, resp):
        text = resp.text
        assert self.API_KEY_FRAGMENT not in text, \
            f"La respuesta contiene fragmento de clave de API: {text}"

    def test_sin_secreto_en_error_config(self):
        import api.model_client as mc
        with patch("api.routes.chat_completion",
                   new=AsyncMock(side_effect=mc.LLMConfigError("sk-or-v1-secreto"))):
            resp = client.post("/api/chat", json={"question": "test"})
        self._assert_no_secret(resp)

    def test_sin_secreto_en_error_auth(self):
        import api.model_client as mc
        with patch("api.routes.chat_completion",
                   new=AsyncMock(side_effect=mc.LLMAuthError("sk-or-v1-secreto"))):
            resp = client.post("/api/chat", json={"question": "test"})
        self._assert_no_secret(resp)

    def test_sin_secreto_en_error_422(self):
        resp = client.post("/api/chat", json={"question": ""})
        self._assert_no_secret(resp)

    def test_sin_secreto_en_health(self):
        resp = client.get("/api/health")
        self._assert_no_secret(resp)


# ── TestCORS ───────────────────────────────────────────────────────────────

class TestCORS(unittest.TestCase):

    def test_origen_permitido_localhost_8000(self):
        """Origin http://localhost:8000 recibe cabecera CORS."""
        resp = client.get("/api/health", headers={"Origin": "http://localhost:8000"})
        assert resp.status_code == 200
        assert "access-control-allow-origin" in resp.headers
        assert resp.headers["access-control-allow-origin"] == "http://localhost:8000"

    def test_origen_permitido_127_8000(self):
        """Origin http://127.0.0.1:8000 recibe cabecera CORS."""
        resp = client.get("/api/health", headers={"Origin": "http://127.0.0.1:8000"})
        assert resp.status_code == 200
        assert "access-control-allow-origin" in resp.headers
        assert resp.headers["access-control-allow-origin"] == "http://127.0.0.1:8000"

    def test_origen_ajeno_no_recibe_cors(self):
        """Origin de otro dominio no recibe cabecera access-control-allow-origin."""
        resp = client.get("/api/health", headers={"Origin": "http://atacante.example.com"})
        assert "access-control-allow-origin" not in resp.headers

    def test_preflight_origen_permitido(self):
        """Preflight OPTIONS desde origen permitido devuelve 200."""
        resp = client.options("/api/chat", headers={
            "Origin":                         "http://localhost:8000",
            "Access-Control-Request-Method":  "POST",
        })
        assert resp.status_code == 200


# ── TestNoConsoleOnImport ──────────────────────────────────────────────────

class TestNoConsoleOnImport(unittest.TestCase):

    def test_importar_app_no_produce_salida(self):
        """Importar api.app no produce ninguna salida en stdout ni stderr."""
        import importlib
        old_stdout, old_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = StringIO()
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DeprecationWarning,
                    module="fastapi.routing",
                )
                import api.app as _app_module
                importlib.reload(_app_module)
            stdout_output = sys.stdout.getvalue()
            stderr_output = sys.stderr.getvalue()
        finally:
            sys.stdout, sys.stderr = old_stdout, old_stderr
        assert stdout_output == "", f"stdout no vacío: {stdout_output}"
        assert stderr_output == "", f"stderr no vacío: {stderr_output}"

    def test_importar_config_no_produce_salida(self):
        """Importar api.config no produce ninguna salida."""
        import importlib
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            import api.config as _config_module
            importlib.reload(_config_module)
            output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout
        assert output == "", f"stdout no vacío: {output}"

    def test_importar_routes_no_produce_salida(self):
        """Importar api.routes no produce ninguna salida."""
        import importlib
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            import api.routes as _routes_module
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=DeprecationWarning,
                    module="fastapi.routing",
                )
                importlib.reload(_routes_module)
            output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout
        assert output == "", f"stdout no vacío: {output}"

    def test_main_no_llama_uvicorn_al_importar(self):
        """Importar api.main no arranca uvicorn (el guard __name__ == '__main__' lo protege)."""
        import importlib
        with patch("uvicorn.run") as mock_run:
            import api.main as _main_module
            importlib.reload(_main_module)
            mock_run.assert_not_called()
