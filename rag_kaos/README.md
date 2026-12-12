# rag_kaos — Capa de IA Multi-RAG

Sistema RAG empresarial multi-base de conocimiento, desacoplado y listo para conectarse con un backend multiusuario y un frontend web.

---

## Características principales

- **Multi-KB simultáneo**: consulta una o varias bases al mismo tiempo, cada una físicamente y lógicamente aislada (carpeta, índice vectorial, configuración y secretos propios).
- **Dos modos de esfuerzo**: `normal` (top-k=3, respuesta ágil) y `alto` (top-k=8, expansión de consulta con historial, reranking semántico+léxico y análisis profundo).
- **Trazabilidad completa**: cada respuesta incluye `kb_id`, nombre de la base, documento origen, sección y fragmento recuperado con su score de relevancia.
- **Fallback sin API key**: si no hay credenciales configuradas el sistema genera respuestas extractivas deterministas sobre los fragmentos recuperados, permitiendo que todo el flujo E2E sea testeable offline.
- **Orquestado con LangGraph**: grafo `StateGraph` con 4 nodos secuenciales y bifurcación por `effort_mode`.
- **Embeddings locales**: `sentence-transformers/all-MiniLM-L6-v2` vía HuggingFace (CPU, sin clave), con soporte para OpenAI Embeddings cuando se configure.

---

## Estructura del proyecto

```
rag_kaos/
├── .gitignore
├── README.md
├── secrets/
│   ├── .gitkeep
│   ├── llm_providers.env.example     ← plantilla de credenciales LLM
│   ├── kb_demo_a.env.example         ← plantilla de secretos por base
│   └── kb_demo_b.env.example
├── knowledge_bases/
│   ├── kb_demo_a/                    ← Protocolo de Sanidad Animal
│   │   ├── config.json
│   │   ├── raw_docs/protocolo_sanidad.txt
│   │   ├── processed_chunks/         ← generado por ingesta
│   │   └── vector_store/             ← generado por ingesta (FAISS)
│   └── kb_demo_b/                    ← Guía de Logística y Distribución
│       ├── config.json
│       ├── raw_docs/guia_logistica.txt
│       ├── processed_chunks/
│       └── vector_store/
├── src/
│   ├── __init__.py
│   ├── contracts.py    ← modelos Pydantic v2 (contrato oficial E/S)
│   ├── registry.py     ← descubrimiento y carga aislada de bases
│   ├── ingest.py       ← ingesta, chunking, embeddings, FAISS
│   ├── retriever.py    ← recuperación multi-KB con reranking
│   ├── generator.py    ← generación LLM + fallback extractivo
│   ├── pipeline.py     ← grafo LangGraph (orquestación)
│   └── dev_server.py   ← FastAPI dev server
├── mock_frontend/
│   └── index.html      ← interfaz HTML/JS autocontenida
└── tests/
    ├── __init__.py
    ├── test_phase1_registry.py   ← contratos y registro (21 tests)
    ├── test_phase2_ingest.py     ← ingesta aislada (24 tests)
    ├── test_phase3_rag_modes.py  ← retriever, generator, pipeline (22 tests)
    └── test_phase4_e2e.py        ← servidor + E2E + concurrencia (26 tests)
```

---

## Configuración de credenciales

La clave API se lee desde `secrets/.env` del repositorio raíz `RAGLAB` (misma convención que `Chat.py`). No es necesario copiar nada si ya existe ese archivo.

Para configurar credenciales específicas de `rag_kaos`:

```bash
# 1. Credenciales del LLM (OpenRouter/OpenAI)
cp rag_kaos/secrets/llm_providers.env.example rag_kaos/secrets/llm_providers.env
# Editar con tu OPENAI_API_KEY real

# 2. Secretos por base (opcional, solo si la base los necesita)
cp rag_kaos/secrets/kb_demo_a.env.example rag_kaos/secrets/kb_demo_a.env
```

Los secretos se cargan de forma **aislada** con `dotenv_values` (nunca contaminan `os.environ` global).

---

## Instalación de dependencias

```bash
# Desde la raíz del repositorio RAGLAB, con el venv activo:
.venv\Scripts\pip.exe install langchain langchain-core langchain-community langchain-openai langchain-text-splitters langchain-huggingface langgraph langgraph-checkpoint sentence-transformers pypdf tiktoken tenacity faiss-cpu
```

---

## Ingesta de bases de conocimiento

La ingesta construye el índice vectorial FAISS, guarda los chunks procesados y escribe `index_manifest.json`.

```bash
# Desde rag_kaos/
cd rag_kaos

# Ingestar una base
python -m src.ingest --kb kb_demo_a

# Ingestar la otra
python -m src.ingest --kb kb_demo_b

# Ingestar todas las bases activas de una vez
python -m src.ingest --all

# Forzar reconstrucción aunque el índice ya exista
python -m src.ingest --kb kb_demo_a --rebuild
```

La primera ejecución descarga el modelo `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) desde HuggingFace Hub.

---

## Ejecución de pruebas

```bash
cd rag_kaos

# Suite completa (93 tests, ~2 min por la descarga del modelo en frío)
python -m pytest tests/ -v

# Por fase individual
python -m pytest tests/test_phase1_registry.py -v    # 21 tests — contratos y registro
python -m pytest tests/test_phase2_ingest.py -v      # 24 tests — ingesta
python -m pytest tests/test_phase3_rag_modes.py -v   # 22 tests — RAG modos
python -m pytest tests/test_phase4_e2e.py -v         # 26 tests — E2E y servidor
```

Resultado esperado: **93 passed** en todas las fases.

---

## Levantar el servidor de desarrollo

```bash
cd rag_kaos

# Opción A: como módulo Python
python -m src.dev_server

# Opción B: con uvicorn (con hot-reload)
uvicorn src.dev_server:app --reload --port 8000
```

El servidor queda disponible en `http://localhost:8000`.

**Endpoints disponibles:**

| Método | Ruta | Descripción |
|--------|------|-------------|
| `GET` | `/health` | Estado del servidor |
| `GET` | `/api/kbs` | Lista de bases de conocimiento |
| `POST` | `/api/ingest/{kb_id}` | Ingestar una base |
| `POST` | `/api/query` | Ejecutar consulta RAG |

**Documentación interactiva (Swagger):** `http://localhost:8000/docs`

---

## Usar el Mock Frontend

Abre `mock_frontend/index.html` directamente en el navegador (doble clic o `file://`). La interfaz se conecta a `http://localhost:8000` y:

1. Carga la lista de bases disponibles vía `GET /api/kbs`.
2. Permite seleccionar una o varias bases con checkboxes.
3. Ofrece selector de modo `Normal` / `Alto`.
4. Muestra la respuesta con tarjetas desplegables de fuentes (kb, documento, sección, score, fragmento).
5. Incluye botón de ingesta rápida por base.
6. Mantiene historial de sesión en memoria.
7. Si el servidor no está activo, muestra un mensaje de error descriptivo.

---

## Ejemplo de consulta directa a la API

```bash
curl -X POST http://localhost:8000/api/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "¿Cuál es el período de cuarentena para animales importados?",
    "kb_ids": ["kb_demo_a"],
    "effort_mode": "normal"
  }'
```

Respuesta de ejemplo:
```json
{
  "answer": "Según [Protocolo de Sanidad Animal — protocolo_sanidad.txt], ...",
  "effort_mode": "normal",
  "used_kb_ids": ["kb_demo_a"],
  "sources": [
    {
      "kb_id": "kb_demo_a",
      "kb_name": "Protocolo de Sanidad Animal",
      "document": "protocolo_sanidad.txt",
      "location": "protocolo_sanidad.txt — chunk 5",
      "snippet": "Todo animal ingresado a un establecimiento productivo...",
      "score": 0.2341
    }
  ],
  "metadata": {
    "timings_ms": {"validate_ms": 1.2, "prepare_ms": 0.1, "retrieve_ms": 180.4, "generate_ms": 850.2, "total_ms": 1032.1},
    "effective_query": "¿Cuál es el período de cuarentena para animales importados?",
    "sources_count": 3,
    "error": null
  }
}
```

---

## Añadir una nueva base de conocimiento

1. Crea `knowledge_bases/<kb_id>/` con subdirectorios `raw_docs/`, `processed_chunks/`, `vector_store/`.
2. Crea `knowledge_bases/<kb_id>/config.json` siguiendo la estructura de `kb_demo_a/config.json`.
3. Coloca los documentos (`.txt`, `.md`, `.pdf`) en `raw_docs/`.
4. Ejecuta la ingesta: `python -m src.ingest --kb <kb_id>`.
5. La base aparece automáticamente en `GET /api/kbs` y está disponible para consultas.

---

## Decisiones de diseño

| Decisión | Justificación |
|----------|---------------|
| **FAISS local** en lugar de DeepLake | DeepLake no estaba instalado; FAISS es más estable, offline y sin credenciales externas |
| **`dotenv_values`** para secretos | Nunca contamina `os.environ` global — aislamiento real entre bases |
| **Fallback extractivo** sin API key | El flujo E2E completo es testeable sin depender de credenciales externas |
| **Scores ajustados a ≥0.10** | FAISS con distancia L2 y embeddings normalizados produce scores en rango ~0.10–0.30 para texto en español; el umbral 0.25 original era demasiado restrictivo |
| **LangGraph StateGraph** | Permite bifurcación por `effort_mode`, trazabilidad de latencia por nodo y extensibilidad futura con checkpoints |
| **httpx.ASGITransport** en tests | La API `app=` de httpx fue eliminada en v0.24+; `ASGITransport` es la forma correcta actual |
