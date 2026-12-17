"""
STEP 2: Embeddings.

Same pipeline as Step 1, but retrieval works by MEANING:
every chunk and the question become vectors, and we rank chunks
by how close their vector is to the question's vector.

Run:  python step2_embeddings.py "What are the two phases of a RAG pipeline?"
"""
import sys

import numpy as np
from sentence_transformers import SentenceTransformer

from step1_naive_rag import (
    DATA_DIR, TOP_K, build_prompt, chunk_documents, generate, load_documents,
)
from step1_naive_rag import retrieve as keyword_retrieve

MODEL_NAME = "intfloat/multilingual-e5-small"
model = SentenceTransformer(MODEL_NAME)


# ---------------------------------------------------------------------
# EMBED
# Turn a list of texts into vectors (one vector per text).
# The e5 model expects a prefix: "query: " for questions,
# "passage: " for the chunks we search in.
# ---------------------------------------------------------------------
def embed(texts: list[str], kind: str) -> list:
    prefixed = [f"{kind}: {t}" for t in texts]
    return model.encode(prefixed, normalize_embeddings=True)


# ---------------------------------------------------------------------
# COSINE SIMILARITY
# Score how close the question vector is to EVERY chunk vector.
# Vectors are normalized (length 1), so cosine similarity = dot product.
# Returns one score per chunk: 1 = same meaning, ~0 = unrelated.
# ---------------------------------------------------------------------
def cosine_similarity(query_vec: np.ndarray, chunk_vecs: np.ndarray) -> np.ndarray:
    return chunk_vecs @ query_vec


# ---------------------------------------------------------------------
# RETRIEVE (by meaning)
# Same idea as Step 1: score every chunk, sort, keep the top k.
# Only the score changes: cosine similarity instead of shared words.
# `chunk_vecs` is computed ONCE (indexing), the question every time (query).
# ---------------------------------------------------------------------
def retrieve(question: str, chunks: list[dict], chunk_vecs: np.ndarray, k: int = TOP_K) -> list[dict]:
    query_vec = embed([question], "query")[0]
    scores = cosine_similarity(query_vec, chunk_vecs)
    best = np.argsort(scores)[::-1][:k]
    return [{**chunks[i], "score": round(float(scores[i]), 3)} for i in best]


def main():
    question = " ".join(sys.argv[1:]) or "What are the two phases of a RAG pipeline?"
    chunks = chunk_documents(load_documents(DATA_DIR))
    chunk_vecs = embed([c["text"] for c in chunks], "passage")  # indexing: once
    print(f"Indexed {len(chunks)} chunks -> vectors {chunk_vecs.shape}")
    print(f"\nQUESTION: {question}")

    print("\n=== STEP 1 (shared words) ===")
    for h in keyword_retrieve(question, chunks):
        print(f"score={h['score']:<6} {h['source']}#{h['chunk_id']}: {h['text'][:60]!r}")

    print("\n=== STEP 2 (embeddings) ===")
    hits = retrieve(question, chunks, chunk_vecs)
    for h in hits:
        print(f"score={h['score']:<6} {h['source']}#{h['chunk_id']}: {h['text'][:60]!r}")

    print("\n=== ANSWER (Step 2 chunks) ===\n" + generate(build_prompt(question, hits)))


if __name__ == "__main__":
    main()
