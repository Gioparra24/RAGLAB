"""
Fábrica de la aplicación FastAPI.

Importar este módulo no produce ninguna salida en consola ni
llama a ningún servidor. La aplicación solo arranca cuando
main.py invoca uvicorn.run().
"""
from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.rag_errors import RagAPIError
from api.rag_routes import router as rag_router
from api.routes import router

ALLOWED_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]


def create_app() -> FastAPI:
    """Crea y configura la instancia de FastAPI."""
    app = FastAPI(
        title="RAGLAB API",
        description="API de chat con historial para el entorno RAGLAB.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["*"],
    )

    from fastapi.exceptions import RequestValidationError

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        if request.url.path.startswith("/api/rag/"):
            return JSONResponse(
                status_code=422,
                content={
                    "error": {
                        "code": "validation_error",
                        "message": "La solicitud no cumple el contrato.",
                    }
                },
            )
        messages = []
        for error in exc.errors():
            loc = " → ".join(str(x) for x in error.get("loc", []))
            msg = error.get("msg", "")
            messages.append(f"{loc}: {msg}" if loc else msg)
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": messages},
        )

    @app.exception_handler(RagAPIError)
    async def rag_error_handler(request: Request, exc: RagAPIError):
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.message}},
        )

    app.include_router(router)
    app.include_router(rag_router)

    def recover_rag_documents() -> None:
        from api import rag_routes

        rag_routes.store.recover_interrupted()

    app.add_event_handler("startup", recover_rag_documents)

    return app


app = create_app()
