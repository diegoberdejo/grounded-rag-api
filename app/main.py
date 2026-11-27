"""HTTP API: /ingest, /search, /ask."""
import os
from functools import lru_cache
from pathlib import Path

import anthropic
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app import rag

DOCS_DIR = Path(os.getenv("DOCS_DIR", "docs"))
INDEX_PATH = os.getenv("INDEX_PATH", "data/qdrant")

app = FastAPI(title="Grounded RAG API", version="0.1.0")


@lru_cache  # models load once, on first use
def get_index() -> rag.Index:
    return rag.Index(INDEX_PATH, rag.fastembed_embedder(), rag.fastembed_reranker())


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ingest")
def ingest():
    if not DOCS_DIR.is_dir():
        raise HTTPException(400, f"No existe la carpeta de documentos: {DOCS_DIR}")
    return {"chunks": get_index().ingest(DOCS_DIR)}


@app.post("/search")
def search(q: Query):
    return [
        {**vars(h.chunk), "vector_score": round(h.vector_score, 4), "rerank_score": round(h.rerank_score, 4)}
        for h in get_index().search(q.question)
    ]


@app.post("/ask")
def ask(q: Query):
    try:
        result = rag.answer(get_index(), q.question)
    except anthropic.AuthenticationError:
        raise HTTPException(503, "La credencial de Anthropic no es válida (ANTHROPIC_API_KEY).")
    except TypeError as e:  # the SDK raises TypeError when no credential is configured at all
        if "authentication" not in str(e):
            raise
        raise HTTPException(503, "Falta configurar ANTHROPIC_API_KEY para generar respuestas; /search funciona sin ella.")
    except anthropic.RateLimitError:
        raise HTTPException(429, "Límite de uso de la API alcanzado; intenta de nuevo en un momento.")
    except anthropic.APIConnectionError:
        raise HTTPException(502, "No se pudo conectar con la API de Anthropic.")
    except anthropic.APIStatusError as e:
        raise HTTPException(502, f"Error de la API de Anthropic ({e.status_code}).")
    return {
        "answer": result.answer,
        "citations": result.citations,
        "sources": [{"source": h.chunk.source, "section": h.chunk.section, "rerank_score": round(h.rerank_score, 4)} for h in result.sources],
    }
