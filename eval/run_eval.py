"""Score each technique's retrieval and answers on the test set."""
import json
import time
from datetime import date
from pathlib import Path

from judge import judge_correctness, judge_faithfulness, says_idk
from rag_arena.chunking import chunk_pages
from rag_arena.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    EMBED_MODEL,
    LLM_MODEL,
    TOP_K,
)
from rag_arena.generation import build_prompt, generate
from rag_arena.loaders import load_pdfs
from rag_arena.retrievers import (
    build_bm25,
    build_index,
    retrieve,
    retrieve_bm25,
    retrieve_hybrid,
    retrieve_keyword,
)

TEST_SET = Path(__file__).parent / "test_set.json"
RESULTS_DIR = Path(__file__).parent / "results"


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


def grade_answer(item: dict, hits: list[dict]) -> dict:
    """Answer one test question from `hits`, then grade the answer.

    "correct" is only checked for answerable questions, because an
    unanswerable question has no reference answer to compare with.
    """
    answer = generate(build_prompt(item["question"], hits))
    grade = {
        "answer": answer,
        "idk": says_idk(answer),
        "faithful": judge_faithfulness(answer, hits),
    }
    if item["sources"]:
        grade["correct"] = judge_correctness(item["question"], item["answer"], answer)
    return grade


def answer_metrics(test_set: list[dict], grades: list[dict]) -> dict:
    """Turn the per-question grades of one technique into percentages."""
    answerable = [g for t, g in zip(test_set, grades) if t["sources"]]
    unanswerable = [g for t, g in zip(test_set, grades) if not t["sources"]]
    return {
        "correct": sum(g["correct"] for g in answerable) / len(answerable),
        "faithful": sum(g["faithful"] for g in grades) / len(grades),
        # High is good: it refused the questions that have no answer.
        "idk_unanswerable": sum(g["idk"] for g in unanswerable) / len(unanswerable),
        # Low is good: it did not refuse the questions that have an answer.
        "idk_answerable": sum(g["idk"] for g in answerable) / len(answerable),
    }


def save_results(name: str, summary: dict, questions: list[dict]) -> Path:
    """Write one technique's scores, settings and per-question grades to JSON.

    The settings are saved too, so a score can always be traced back to
    the exact setup that produced it.
    """
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.json"
    data = {
        "technique": name,
        "date": date.today().isoformat(),
        "config": {
            "top_k": TOP_K,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embed_model": EMBED_MODEL,
            "llm_model": LLM_MODEL,
        },
        "summary": summary,
        "questions": questions,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    test_set = json.loads(TEST_SET.read_text(encoding="utf-8"))
    # Unanswerable questions have no correct page, so they are not scored here.
    answerable = [t for t in test_set if t["sources"]]

    chunks = chunk_pages(load_pdfs(DATA_DIR))
    collection = build_index(chunks)
    bm25 = build_bm25(chunks)
    techniques = {
        "keyword": lambda q: retrieve_keyword(q, chunks),
        "bm25": lambda q: retrieve_bm25(q, bm25, chunks),
        "embeddings": lambda q: retrieve(q, collection),
        "hybrid": lambda q: retrieve_hybrid(q, collection, bm25, chunks),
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
            print(f"rank={rank}  [{t['type']}] {t['question']}")
        found = [r for r in ranks if r is not None]
        print(
            f"Hit rate@{TOP_K}: {len(found) / len(ranks):.0%}  "
            f"MRR@{TOP_K}: {mean_reciprocal_rank(ranks):.2f}  "
            f"time: {ms:.0f} ms/question"
        )
        for kind in dict.fromkeys(t["type"] for t in answerable):
            of_kind = [r for t, r in zip(answerable, ranks) if t["type"] == kind]
            hits = sum(r is not None for r in of_kind)
            print(f"  {kind}: {hits}/{len(of_kind)}")

        # Answers are graded in a second loop, so the slow LLM calls
        # are not counted in the retrieval time above.
        grades = [grade_answer(t, search(t["question"])) for t in test_set]
        for t, g in zip(test_set, grades):
            if not g.get("correct", True) or not g["faithful"]:
                print(f"  check: {g}  <- {t['question']}")
        m = answer_metrics(test_set, grades)
        print(
            f"Correct: {m['correct']:.0%}  Faithful: {m['faithful']:.0%}  "
            f"IDK on unanswerable: {m['idk_unanswerable']:.0%} (high is good)  "
            f"IDK on answerable: {m['idk_answerable']:.0%} (low is good)"
        )

        summary = {
            "hit_rate": len(found) / len(ranks),
            "mrr": mean_reciprocal_rank(ranks),
            "ms_per_question": ms,
            **m,
        }
        rank_of = {t["question"]: r for t, r in zip(answerable, ranks)}
        questions = [
            {"question": t["question"], "type": t["type"], "expected": t["answer"],
             "rank": rank_of.get(t["question"]), **g}
            for t, g in zip(test_set, grades)
        ]
        print(f"Saved to {save_results(name, summary, questions)}")
