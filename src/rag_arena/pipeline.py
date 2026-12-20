"""Pipeline: connect retrieval and generation into one call."""
import chromadb

from rag_arena.config import TOP_K
from rag_arena.generation import build_prompt, generate
from rag_arena.retrievers import retrieve


def answer(question: str, collection: chromadb.Collection, k: int = TOP_K) -> dict:
    """Answer `question` from the indexed chunks: {"answer", "hits"}.

    "hits" is returned too, so a wrong answer can be traced to either
    retrieval (wrong chunks) or generation (right chunks, wrong answer).
    """
    hits = retrieve(question, collection, k)
    prompt = build_prompt(question, hits)
    return {"answer": generate(prompt), "hits": hits}
