"""
STEP 1: Naive RAG from scratch.

You will write 4 small functions. Each TODO says what to do.
Work on one at a time, run the file, and check the printed output.

Run:  python step1_naive_rag.py "What are the two phases of a RAG pipeline?"
"""
import json
import sys
import urllib.request
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
CHUNK_SIZE = 400     # how many characters in each chunk
CHUNK_OVERLAP = 80   # how many characters two neighbouring chunks share
TOP_K = 3            # how many chunks we give to the LLM


# ---------------------------------------------------------------------
# TASK 1: LOAD
# Read every .txt file in `folder`.
# Return a list of dicts like: [{"source": "rag_intro.txt", "text": "..."}, ...]
# Hint: folder.glob("*.txt") and path.read_text(encoding="utf-8")
# ---------------------------------------------------------------------
def load_documents(folder: Path) -> list[dict]:
    docs = []
    for path in sorted(folder.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        docs.append({"source": path.name, "text": text})
    return docs


# ---------------------------------------------------------------------
# TASK 2: CHUNK
# Split `text` into pieces of `size` characters.
# Each new piece starts (size - overlap) characters after the previous one.
# Example with size=10, overlap=3: chunk 1 = text[0:10], chunk 2 = text[7:17], ...
# ---------------------------------------------------------------------
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    chunks = []
    step = size - overlap
    for start in range(0, len(text), step):
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
    return chunks


# Already done for you: uses your chunk_text on every document.
def chunk_documents(docs: list[dict]) -> list[dict]:
    out = []
    for doc in docs:
        for i, c in enumerate(chunk_text(doc["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            out.append({"source": doc["source"], "chunk_id": i, "text": c})
    return out


# ---------------------------------------------------------------------
# TASK 3: RETRIEVE (the heart of RAG)
# Give every chunk a score: how many words does it share with the question?
# Return the TOP_K chunks with the highest scores, best first.
# Each returned item: the chunk dict plus a "score" key.
# Hint: set(question.lower().split()) & set(chunk["text"].lower().split())
# ---------------------------------------------------------------------
def retrieve(question: str, chunks: list[dict], k: int = TOP_K) -> list[dict]:
    q_words = set(question.lower().split())
    scored = []
    for chunk in chunks:
        c_words = set(chunk["text"].lower().split())
        score = len(q_words & c_words)
        scored.append({**chunk, "score": score})
    scored.sort(key=lambda c: c["score"], reverse=True)
    return scored[:k]


# ---------------------------------------------------------------------
# TASK 4: AUGMENT
# Build the prompt we will send to the LLM:
#   - an instruction: answer ONLY from the context, cite sources like [1],
#     say "I don't know" if the answer is not there
#   - the chunks, numbered [1], [2], ... with their source file
#   - the question
# ---------------------------------------------------------------------
def build_prompt(question: str, hits: list[dict]) -> str:
    instruction = (
        "Answer the question using ONLY the context below.\n"
        "Cite the sources you use like [1], [2].\n"
        "If the answer is not in the context, say \"I don't know\"."
    )
    context_lines = []
    for i, hit in enumerate(hits, start=1):
        context_lines.append(f"[{i}] (source: {hit['source']})\n{hit['text']}")
    context = "\n\n".join(context_lines)
    return f"{instruction}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


# ---------------------------------------------------------------------
# STEP 1b: GENERATE
# Send the prompt to a local LLM running in Ollama and return its answer.
# ---------------------------------------------------------------------
def generate(prompt: str, model: str = "qwen2.5:7b") -> str:
    payload = {"model": model, "prompt": prompt, "stream": False}
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read().decode("utf-8"))
    return result["response"]


def main():
    question = " ".join(sys.argv[1:]) or "What are the two phases of a RAG pipeline?"
    docs = load_documents(DATA_DIR)
    print(f"Loaded {len(docs)} documents")

    chunks = chunk_documents(docs)
    print(f"Made {len(chunks)} chunks\n")

    hits = retrieve(question, chunks)
    print("=== RETRIEVED CHUNKS ===")
    for h in hits:
        print(f"score={h['score']}  {h['source']}#{h['chunk_id']}: {h['text'][:80]!r}...")

    prompt = build_prompt(question, hits)
    print("\n=== PROMPT ===\n" + prompt)

    print("\n=== ANSWER ===\n" + generate(prompt))


if __name__ == "__main__":
    main()
