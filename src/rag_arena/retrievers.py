"""Retrievers: store chunks in a vector database and search them."""
from pathlib import Path

import chromadb

from rag_arena.config import COLLECTION_NAME, DB_DIR, TOP_K
from rag_arena.embeddings import embed


def build_index(chunks: list[dict], db_dir: Path = DB_DIR) -> chromadb.Collection:
    """Save chunk vectors, text and metadata on disk, and return the collection.

    If the stored chunks already match `chunks`, embedding is skipped.
    Otherwise the collection is rebuilt, so no old chunks are left behind.
    """
    client = chromadb.PersistentClient(path=str(db_dir))
    settings = {
        "name": COLLECTION_NAME,
        "configuration": {"hnsw": {"space": "cosine"}},
        "embedding_function": None,  # we compute the vectors ourselves
    }
    collection = client.get_or_create_collection(**settings)

    stored = collection.get(include=["documents"])
    if dict(zip(stored["ids"], stored["documents"])) == {c["id"]: c["text"] for c in chunks}:
        print(f"Index is up to date ({len(chunks)} chunks), skipping embedding")
        return collection

    vectors = embed([c["text"] for c in chunks], kind="passage")
    client.delete_collection(COLLECTION_NAME)
    collection = client.create_collection(**settings)
    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    print(f"Indexed {collection.count()} chunks into {db_dir.name}/")
    return collection


def retrieve(question: str, collection: chromadb.Collection, k: int = TOP_K) -> list[dict]:
    """Return the k chunks closest in meaning to `question`, best first.

    Each hit is {"id", "text", "source", "page", "score"}. Chroma returns a
    cosine distance (0 = same direction), so score = 1 - distance.
    """
    query_vec = embed([question], kind="query")
    result = collection.query(query_embeddings=query_vec, n_results=k)

    # Chroma returns one inner list per question; we asked only one, so [0].
    hits = []
    for id_, text, meta, distance in zip(
        result["ids"][0],
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        hits.append({
            "id": id_,
            "text": text,
            "source": meta["source"],
            "page": meta["page"],
            "score": 1 - distance,
        })
    return hits


def retrieve_keyword(question: str, chunks: list[dict], k: int = TOP_K) -> list[dict]:
    """Return the k chunks sharing the most words with `question`, best first.

    This is the Step 1 baseline: exact words only, no meaning.
    """
    q_words = set(question.lower().split())
    scored = [
        {**c, "score": len(q_words & set(c["text"].lower().split()))} for c in chunks
    ]
    return sorted(scored, key=lambda c: c["score"], reverse=True)[:k]
