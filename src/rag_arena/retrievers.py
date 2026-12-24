"""Retrievers: store chunks in a vector database and search them."""
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi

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


# Arabic short-vowel marks (tashkeel): fathatan ... sukun.
ARABIC_DIACRITICS = re.compile(r"[\u064B-\u0652]")


def tokenize(text: str) -> list[str]:
    r"""Split text into lowercase words for keyword search (BM25).

    Arabic diacritics are removed first: `\w` does not match them, so they
    would cut a word in two. Then `\w+` keeps runs of letters and digits in
    any script and drops punctuation, so "intelligence," == "intelligence".
    """
    text = ARABIC_DIACRITICS.sub("", text.lower())
    return re.findall(r"\w+", text)


def build_bm25(chunks: list[dict]) -> BM25Okapi:
    """Build a BM25 keyword index over the chunks, once.

    The index stores each word's IDF and each chunk's length, so a search
    only has to score the question. Chunk i in `chunks` is document i in
    the index, so the order of `chunks` must not change afterwards.

    epsilon=0: words in more than half of the chunks (like "the") get
    IDF 0. The default floor (0.25 * average IDF) gave "the" a higher IDF
    than "intelligence".
    """
    return BM25Okapi([tokenize(c["text"]) for c in chunks], epsilon=0)


def retrieve_bm25(
    question: str, bm25: BM25Okapi, chunks: list[dict], k: int = TOP_K
) -> list[dict]:
    """Return the k chunks with the highest BM25 score for `question`, best first.

    `bm25` must be built from the same `chunks`, in the same order.
    Chunks with score 0 share no useful word with the question, so they
    are dropped: fewer than k hits can come back.
    """
    scores = bm25.get_scores(tokenize(question))  # one score per chunk
    best = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)[:k]
    return [{**chunks[i], "score": float(scores[i])} for i in best if scores[i] > 0]


def rrf_merge(rankings: list[list[dict]], rrf_k: int = 60) -> list[dict]:
    """Merge several ranked hit lists with Reciprocal Rank Fusion, best first.

    Scores from different retrievers are on different scales (cosine ~0.8,
    BM25 ~12), so they are ignored: only each chunk's rank is used.
    A chunk gets 1 / (rrf_k + rank) from every list it appears in, so chunks
    that several retrievers agree on rise to the top.
    """
    fused: dict[str, dict] = {}
    for hits in rankings:
        for rank, hit in enumerate(hits, start=1):
            if hit["id"] not in fused:
                fused[hit["id"]] = {**hit, "score": 0.0}
            fused[hit["id"]]["score"] += 1 / (rrf_k + rank)
    return sorted(fused.values(), key=lambda h: h["score"], reverse=True)


def retrieve_hybrid(
    question: str,
    collection: chromadb.Collection,
    bm25: BM25Okapi,
    chunks: list[dict],
    k: int = TOP_K,
    candidates: int = 10,
) -> list[dict]:
    """Return the top k chunks from BM25 and vector search merged with RRF.

    Each retriever returns `candidates` hits (more than k), so a chunk
    ranked 4th by both can still beat one ranked 1st by only one.
    """
    keyword_hits = retrieve_bm25(question, bm25, chunks, k=candidates)
    vector_hits = retrieve(question, collection, k=candidates)
    return rrf_merge([keyword_hits, vector_hits])[:k]
