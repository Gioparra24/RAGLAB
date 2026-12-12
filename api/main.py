"""
Punto de entrada de la API RAGLAB.

Arranca el servidor uvicorn solo cuando este archivo se ejecuta directamente:
    python api/main.py
    uvicorn api.app:app --host 0.0.0.0 --port 8010 --reload

No produce ninguna salida al ser importado.
"""
import uvicorn

if __name__ == "__main__":
    uvicorn.run("api.app:app", host="0.0.0.0", port=8010)
