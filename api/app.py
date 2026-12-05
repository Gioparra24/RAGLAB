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
        allow_methods=["*"],
        allow_headers=["*"],
    )

    from fastapi.exceptions import RequestValidationError

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        messages = []
        for error in exc.errors():
            loc = " → ".join(str(x) for x in error.get("loc", []))
            msg = error.get("msg", "")
            messages.append(f"{loc}: {msg}" if loc else msg)
        return JSONResponse(
            status_code=422,
            content={"error": "validation_error", "detail": messages},
        )

    app.include_router(router)

    return app


app = create_app()
