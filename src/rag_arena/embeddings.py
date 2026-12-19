"""Embeddings: turn text into vectors that capture its meaning."""
import numpy as np
from sentence_transformers import SentenceTransformer

from rag_arena.config import EMBED_MODEL

_model = None  # loaded on the first call to embed(), then reused


def embed(texts: list[str], kind: str) -> np.ndarray:
    """Return one normalized vector per text.

    The e5 model expects a prefix: kind="query" for questions,
    kind="passage" for the chunks we search in.
    """
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    prefixed = [f"{kind}: {t}" for t in texts]
    return _model.encode(prefixed, normalize_embeddings=True)
