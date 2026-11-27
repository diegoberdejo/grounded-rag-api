"""Fast tests: no model downloads, no API calls (fake embedder, reranker and Claude client)."""
from pathlib import Path
from types import SimpleNamespace

from app import rag
from app.chunking import chunk_text

WORDS = ["tarjeta", "reclamo", "transferencia"]


def fake_embed(texts):
    # One axis per keyword: lets cosine search find the right document deterministically.
    return [[float(w in t.lower()) for w in WORDS] + [0.01] for t in texts]


def fake_rerank(query, docs):
    q = set(query.lower().split())
    return [len(q & set(d.lower().split())) - 0.5 for d in docs]  # negative = unrelated


def make_index(tmp_path: Path) -> rag.Index:
    (tmp_path / "a.md").write_text("# Tarjetas\n\nBloquea tu tarjeta desde la app.", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Reclamos\n\nUn reclamo se responde en 15 días.", encoding="utf-8")
    index = rag.Index(None, fake_embed, fake_rerank)
    assert index.ingest(tmp_path) == 2
    return index


def test_chunking_keeps_sections_and_size():
    text = "# A\n\n" + "\n\n".join(f"párrafo {i} " + "x" * 300 for i in range(5)) + "\n\n## B\n\nfinal"
    chunks = chunk_text(text, "doc.md", max_chars=800)
    assert all(len(c.text) <= 800 for c in chunks)
    assert chunks[0].section == "A" and chunks[-1].section == "B"
    assert chunks[-1].text == "final"
    # overlap: each chunk after the first in a section starts with the previous chunk's last paragraph
    assert chunks[1].text.split("\n\n")[0] == chunks[0].text.split("\n\n")[-1]


def test_search_ranks_the_right_document(tmp_path):
    hits = make_index(tmp_path).search("cómo bloquear la tarjeta")
    assert hits[0].chunk.source == "a.md" and hits[0].chunk.section == "Tarjetas"


def test_reingest_on_disk_replaces_instead_of_duplicating(tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("# Tarjetas\n\nBloquea tu tarjeta desde la app.", encoding="utf-8")
    index = rag.Index(str(tmp_path / "qdrant"), fake_embed, fake_rerank)
    index.ingest(docs)
    index.ingest(docs)
    assert index.db.count(rag.COLLECTION).count == 1


def test_refuses_without_calling_the_model_when_nothing_is_relevant(tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "MIN_RERANK_SCORE", 0.0)

    class Boom:
        @property
        def beta(self):
            raise AssertionError("the model must not be called without evidence")

    result = rag.answer(make_index(tmp_path), "horario de agencias", client=Boom())
    assert result.answer == rag.NO_ANSWER and not result.citations


def test_answer_returns_text_and_citations(tmp_path):
    citation = SimpleNamespace(cited_text="Bloquea tu tarjeta desde la app.", document_title="a.md — Tarjetas", document_index=0)
    response = SimpleNamespace(
        stop_reason="end_turn",
        content=[
            SimpleNamespace(type="thinking", thinking=""),
            SimpleNamespace(type="text", text="Bloquéala desde la app.", citations=[citation]),
        ],
    )
    sent = {}

    def create(**kwargs):
        sent.update(kwargs)
        return response

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    result = rag.answer(make_index(tmp_path), "bloquear tarjeta", client=client)

    assert result.answer == "Bloquéala desde la app."
    assert result.citations == [{"cited_text": "Bloquea tu tarjeta desde la app.", "document": "a.md — Tarjetas", "rank": 1}]
    docs = [b for b in sent["messages"][0]["content"] if b["type"] == "document"]
    assert docs and all(d["citations"] == {"enabled": True} for d in docs)
