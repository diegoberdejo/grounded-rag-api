"""Split documents into overlapping, heading-aware chunks."""
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Chunk:
    text: str
    source: str  # file name
    section: str  # nearest markdown heading, or "p. N" for PDFs


def load_text(path: Path) -> list[tuple[str, str]]:
    """Return (section_hint, text) blocks. PDFs keep their page number."""
    if path.suffix.lower() == ".pdf":
        return [(f"p. {i}", page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages, 1)]
    return [("", path.read_text(encoding="utf-8"))]


def chunk_text(text: str, source: str, section: str = "", max_chars: int = 800) -> list[Chunk]:
    """Pack paragraphs up to max_chars; each new chunk repeats the previous paragraph as overlap.

    Headings ("# ...") start a new section and are not chunk content on their own.
    """
    chunks: list[Chunk] = []
    buf: list[str] = []

    def flush():
        if buf:
            chunks.append(Chunk("\n\n".join(buf), source, section))

    for para in (p.strip() for p in text.split("\n\n")):
        if not para:
            continue
        if para.startswith("#"):
            flush()
            buf = []
            first, _, rest = para.partition("\n")
            section = first.lstrip("#").strip()
            if not rest.strip():
                continue
            para = rest.strip()
        if buf and len("\n\n".join(buf + [para])) > max_chars:
            flush()
            buf = [buf[-1]] if len(buf[-1]) + len(para) <= max_chars else []  # overlap
        buf.append(para)
    flush()
    return chunks


def chunk_file(path: Path, max_chars: int = 800) -> list[Chunk]:
    return [c for hint, text in load_text(path) for c in chunk_text(text, path.name, hint, max_chars)]
