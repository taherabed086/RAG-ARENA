"""
STEP 3: Vector database + real PDFs.

Read PDFs page by page (keeping the page number for citations),
store chunk vectors in Chroma on disk, and search them by meaning.

Run:  python step3_vector_db.py "Who coined the term artificial intelligence?"
"""
import sys
import unicodedata
from pathlib import Path

import chromadb
from pypdf import PdfReader

from step1_naive_rag import CHUNK_OVERLAP, CHUNK_SIZE, TOP_K, chunk_text, generate
from step2_embeddings import embed

DATA_DIR = Path(__file__).parent / "data"
DB_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "pdf_chunks"


# ---------------------------------------------------------------------
# LOAD PDFS
# Read every PDF in data/ one page at a time.
# Returns one dict per page: {"text", "source", "page"}.
# Keeping "page" lets the final answer cite "file.pdf, p.7".
# NFKC turns Arabic "presentation form" glyphs (e.g. U+FEDF) that PDFs
# often store back into normal letters, so search can match them.
# ---------------------------------------------------------------------
def load_pdfs(folder: Path) -> list[dict]:
    pages = []
    for path in sorted(folder.glob("*.pdf")):
        reader = PdfReader(path)
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = unicodedata.normalize("NFKC", text)
            if text.strip():
                pages.append({"text": text, "source": path.name, "page": page_number})
    return pages


# ---------------------------------------------------------------------
# CHUNK PAGES
# Split every page into overlapping chunks (reusing Step 1's chunk_text).
# Each chunk copies its page's "source" and "page", and gets a unique
# "id" like "file.pdf-p7-c2" (the vector database needs one per item).
# ---------------------------------------------------------------------
def chunk_pages(pages: list[dict]) -> list[dict]:
    chunks = []
    for p in pages:
        for i, text in enumerate(chunk_text(p["text"], CHUNK_SIZE, CHUNK_OVERLAP)):
            chunks.append({
                "id": f"{p['source']}-p{p['page']}-c{i}",
                "text": text,
                "source": p["source"],
                "page": p["page"],
            })
    return chunks


# ---------------------------------------------------------------------
# BUILD INDEX
# Embed every chunk ONCE and save vectors + text + metadata in Chroma,
# which lives in the chroma_db/ folder on disk.
# On later runs the collection is already full, so we skip the slow
# embedding step entirely.
# ---------------------------------------------------------------------
def build_index(chunks: list[dict]):
    client = chromadb.PersistentClient(path=str(DB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        configuration={"hnsw": {"space": "cosine"}},
        embedding_function=None,
    )
    if collection.count() == len(chunks):
        print(f"Index already built ({collection.count()} chunks), skipping embedding")
        return collection

    vectors = embed([c["text"] for c in chunks], kind="passage")
    collection.upsert(
        ids=[c["id"] for c in chunks],
        embeddings=vectors,
        documents=[c["text"] for c in chunks],
        metadatas=[{"source": c["source"], "page": c["page"]} for c in chunks],
    )
    print(f"Indexed {collection.count()} chunks into {DB_DIR.name}/")
    return collection


# ---------------------------------------------------------------------
# RETRIEVE
# Embed the question and ask Chroma for the k nearest chunk vectors.
# Chroma returns a cosine DISTANCE (0 = same direction), so
# score = 1 - distance gives the same similarity we used in Step 2.
# ---------------------------------------------------------------------
def retrieve(question: str, collection, k: int = TOP_K) -> list[dict]:
    query_vec = embed([question], kind="query")
    result = collection.query(query_embeddings=query_vec, n_results=k)
    hits = []
    for i in range(len(result["ids"][0])):
        meta = result["metadatas"][0][i]
        hits.append({
            "id": result["ids"][0][i],
            "text": result["documents"][0][i],
            "source": meta["source"],
            "page": meta["page"],
            "score": 1 - result["distances"][0][i],
        })
    return hits


# ---------------------------------------------------------------------
# BUILD PROMPT
# Like Step 1, but every chunk is labelled with its file AND page,
# e.g. [Artificial_intelligenceAR.pdf, p.2], and the model must cite
# those labels. It must also answer in the question's language and
# say "I don't know" when the context does not contain the answer.
# ---------------------------------------------------------------------
def build_prompt(question: str, hits: list[dict]) -> str:
    instruction = (
        "Answer the question using ONLY the context below.\n"
        "After each fact, cite its source label exactly as written, e.g. [file.pdf, p.3].\n"
        "Answer in the same language as the question.\n"
        "If the answer is not in the context, say \"I don't know\"."
    )
    context_lines = []
    for hit in hits:
        context_lines.append(f"[{hit['source']}, p.{hit['page']}]\n{hit['text']}")
    context = "\n\n".join(context_lines)
    return f"{instruction}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


if __name__ == "__main__":
    import time

    collection = build_index(chunk_pages(load_pdfs(DATA_DIR)))

    questions = sys.argv[1:] or [
        "Who coined the term artificial intelligence?",
        "من صاغ مصطلح الذكاء الاصطناعي؟",
    ]
    for question in questions:
        start = time.perf_counter()
        hits = retrieve(question, collection)
        ms = (time.perf_counter() - start) * 1000
        print(f"\n=== Q: {question}  ({ms:.0f} ms)")
        for rank, h in enumerate(hits, start=1):
            snippet = " ".join(h["text"].split())[:110]
            print(f"{rank}. {h['score']:.3f}  [{h['source']}, p.{h['page']}]  {snippet}")

        prompt = build_prompt(question, hits)
        if question == questions[0]:
            print("\n--- PROMPT (first question only) ---\n" + prompt + "\n---")
        start = time.perf_counter()
        answer = generate(prompt)
        print(f"\nANSWER ({time.perf_counter() - start:.1f} s):\n{answer}")
