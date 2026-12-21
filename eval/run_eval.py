"""Score the retriever on the test set."""
import json
import time
from pathlib import Path

from rag_arena.chunking import chunk_pages
from rag_arena.config import DATA_DIR, TOP_K
from rag_arena.loaders import load_pdfs
from rag_arena.retrievers import build_index, retrieve, retrieve_keyword

TEST_SET = Path(__file__).parent / "test_set.json"


def first_hit_rank(hits: list[dict], sources: list[dict]) -> int | None:
    """Return the position (1 = best) of the first hit from a correct page.

    Return None if no hit comes from a correct page.
    """
    correct = {(s["source"], s["page"]) for s in sources}
    for rank, hit in enumerate(hits, start=1):
        if (hit["source"], hit["page"]) in correct:
            return rank
    return None


def mean_reciprocal_rank(ranks: list[int | None]) -> float:
    """Average of 1/rank over all questions; a miss (None) counts as 0."""
    return sum(1 / r if r is not None else 0 for r in ranks) / len(ranks)


if __name__ == "__main__":
    test_set = json.loads(TEST_SET.read_text(encoding="utf-8"))
    # Unanswerable questions have no correct page, so they are not scored here.
    answerable = [t for t in test_set if t["sources"]]

    chunks = chunk_pages(load_pdfs(DATA_DIR))
    collection = build_index(chunks)
    techniques = {
        "keyword": lambda q: retrieve_keyword(q, chunks),
        "embeddings": lambda q: retrieve(q, collection),
    }

    for name, search in techniques.items():
        search("warm up")  # load the model first, so it is not counted in the time
        ranks = []
        start = time.perf_counter()
        for t in answerable:
            ranks.append(first_hit_rank(search(t["question"]), t["sources"]))
        ms = (time.perf_counter() - start) / len(answerable) * 1000

        print(f"\n=== {name} ===")
        for t, rank in zip(answerable, ranks):
            print(f"rank={rank}  {t['question']}")
        found = [r for r in ranks if r is not None]
        print(
            f"Hit rate@{TOP_K}: {len(found) / len(ranks):.0%}  "
            f"MRR@{TOP_K}: {mean_reciprocal_rank(ranks):.2f}  "
            f"time: {ms:.0f} ms/question"
        )
