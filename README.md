# RAG Arena

A lab that runs the same questions through different RAG techniques and **measures** which one works best. Built step by step while learning RAG.

## Roadmap

Each step adds one technique as a toggle, plus a score that shows whether it helped.

| Step | Technique | In one sentence |
|------|-----------|-----------------|
| 1 | Naive RAG (TF-IDF) | Find passages that share words with the question, give them to the LLM. |
| 2 | Embeddings | Find passages that share *meaning* with the question, even with different words. |
| 3 | Vector database + real PDFs | Save the embeddings so we don't recompute them, and keep page numbers for citations. |
| 4 | Evaluation | A list of questions with known answers, so every later step gets a score. |
| 5 | Hybrid search | Combine word matching (step 1) and meaning matching (step 2). |
| 6 | Reranking | A second, smarter model re-sorts the top results. |
| 7 | Query rewriting | The LLM rewrites a vague question into a better search query first. |
| 8 | Agentic RAG | The system checks its own answer and searches again if it is weak. |
| 9 | GraphRAG | Build a map of entities and their relations for questions that span many documents. |
| 10 | Web app + dashboard + Docker | Toggles in a UI, a scores chart, and one command to run it anywhere. |

Every new term is explained when we reach its step. No need to understand step 5 before finishing step 4.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Step 1: run

```bash
python step1_naive_rag.py "What are the two phases of a RAG pipeline?"
```
