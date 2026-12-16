"""
STEP 1: Naive RAG from scratch.

You will write 4 small functions. Each TODO says what to do.
Work on one at a time, run the file, and check the printed output.

Run:  python step1_naive_rag.py "What are the two phases of a RAG pipeline?"
"""
import sys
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
    # TODO
    return []


# ---------------------------------------------------------------------
# TASK 2: CHUNK
# Split `text` into pieces of `size` characters.
# Each new piece starts (size - overlap) characters after the previous one.
# Example with size=10, overlap=3: chunk 1 = text[0:10], chunk 2 = text[7:17], ...
# ---------------------------------------------------------------------
def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    # TODO
    return []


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
    # TODO
    return []


# ---------------------------------------------------------------------
# TASK 4: AUGMENT
# Build the prompt we will send to the LLM:
#   - an instruction: answer ONLY from the context, cite sources like [1],
#     say "I don't know" if the answer is not there
#   - the chunks, numbered [1], [2], ... with their source file
#   - the question
# ---------------------------------------------------------------------
def build_prompt(question: str, hits: list[dict]) -> str:
    # TODO
    return ""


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

    print("\n=== PROMPT ===\n" + build_prompt(question, hits))
    # Step 1b (later): send this prompt to a real LLM.


if __name__ == "__main__":
    main()
