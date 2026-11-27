# Grounded RAG API

API de preguntas y respuestas sobre documentos propios (RAG) que **solo responde con evidencia y cita la fuente exacta** de cada afirmación. Hecha con Python, FastAPI, Qdrant, modelos multilingües de embeddings y re-ranking, y Claude.

```
pregunta ──► embeddings ──► Qdrant (top 20) ──► re-ranker cross-encoder (top 5)
                                                        │
                                  ¿score ≥ umbral? ──no──► "No encontré información" (sin llamar al LLM)
                                                        │ sí
                                                        ▼
                                Claude + citas nativas ──► respuesta + fragmentos citados
```

## Qué resuelve

- **Chunking por secciones:** divide Markdown, texto y PDF por encabezados y párrafos (máximo 800 caracteres), con solapamiento de un párrafo. Cada fragmento guarda su archivo y su sección (o página, en PDF).
- **Recuperación en dos etapas:** búsqueda vectorial para no perder candidatos (`paraphrase-multilingual-MiniLM-L12-v2`) y re-ranking con cross-encoder para quedarse con los más precisos (`bge-reranker-v2-m3`). Los dos corren en local con ONNX (fastembed), sin GPU ni API.
- **Grounding:** si ningún fragmento supera el umbral de relevancia, responde "no encontré información" **sin llamar al modelo**, y así evita inventar respuestas.
- **Trazabilidad:** usa las [citas nativas de Claude](https://platform.claude.com/docs/en/build-with-claude/citations). Cada parte de la respuesta trae el texto exacto citado y el documento de origen.
- **Defensa ante prompt injection:** el system prompt trata los documentos como datos, nunca como instrucciones.
- **Fallback del modelo:** si un clasificador de seguridad rechaza la petición, la API reintenta en otro modelo (`fallbacks: "default"`).
- **Evaluación:** [`eval/run.py`](eval/run.py) mide hit@1 sobre preguntas con respuesta conocida y calcula el umbral que mejor separa las preguntas respondibles de las que no lo son.

## Resultados de la evaluación (documentos de ejemplo)

| Re-ranker | hit@1 (10 preguntas con respuesta) | Separación con las 4 preguntas sin respuesta |
|---|---|---|
| `jina-reranker-v2-base-multilingual` | 9/10 | Estrecha: el peor acierto saca −0.95 y la mejor sin respuesta −1.30 |
| **`bge-reranker-v2-m3`** (elegido) | **10/10** | Amplia: el peor acierto saca −0.02 y la mejor sin respuesta −4.59 |

El umbral por defecto (`MIN_RERANK_SCORE=-2.0`) queda en medio de esa brecha. Con documentos propios hay que volver a correr la evaluación y ajustarlo.

## Uso

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
$env:ANTHROPIC_API_KEY = "sk-ant-..."     # solo /ask lo necesita
.venv\Scripts\uvicorn app.main:app --reload
```

Abre http://localhost:8000/docs y llama, en orden:

1. `POST /ingest`: indexa la carpeta `docs/`. La primera vez descarga los modelos.
2. `POST /search` con `{"question": "..."}`: devuelve los fragmentos con su puntaje vectorial y de re-ranking. No usa el LLM.
3. `POST /ask` con `{"question": "..."}`: devuelve la respuesta, las citas y las fuentes.

Para usar tus documentos, pon archivos `.md`, `.txt` o `.pdf` en `docs/` (o define `DOCS_DIR`) y vuelve a llamar a `/ingest`.

**Docker:**

```powershell
docker build -t grounded-rag-api .
docker run -p 8000:8000 -e ANTHROPIC_API_KEY -v rag-data:/app/data grounded-rag-api
```

**Pruebas y evaluación:**

```powershell
.venv\Scripts\python -m pytest -q    # rápidas: sin descargas de modelos ni llamadas a la API
.venv\Scripts\python -m eval.run     # usa los modelos reales
```

## Configuración (variables de entorno)

| Variable | Por defecto |
|---|---|
| `EMBED_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` |
| `RERANK_MODEL` | `BAAI/bge-reranker-v2-m3` |
| `MIN_RERANK_SCORE` | `-2.0` |
| `CLAUDE_MODEL` | `claude-opus-5-5` |
| `DOCS_DIR` / `INDEX_PATH` | `docs` / `data/qdrant` |

Los documentos de `docs/` son de un banco **ficticio** ("Banco Demo") y solo sirven para probar el sistema.
