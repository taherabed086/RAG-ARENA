"""Chunking: split long text into small overlapping pieces."""
from rag_arena.config import CHUNK_OVERLAP, CHUNK_SIZE


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split `text` into pieces of `size` characters.

    Each piece repeats the last `overlap` characters of the previous one,
    so a sentence cut at a border still has some context on both sides.
    """
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
    return chunks


def chunk_pages(
    pages: list[dict], size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[dict]:
    """Split every page into chunks: {"id", "text", "source", "page"}.

    Each chunk keeps its page's source and number for citations, and gets
    a stable unique id like "file.pdf-p7-c2" for the vector database.
    """
    chunks = []
    for p in pages:
        for i, text in enumerate(chunk_text(p["text"], size, overlap)):
            chunks.append({
                "id": f"{p['source']}-p{p['page']}-c{i}",
                "text": text,
                "source": p["source"],
                "page": p["page"],
            })
    return chunks
