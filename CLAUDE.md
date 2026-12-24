# CLAUDE.md — RAG Arena

## Who I am and what this project is
I am an AI student who is new to RAG. I am building **RAG Arena** to learn RAG properly and to have a portfolio project for my CV.

**RAG Arena** is a lab that runs the same questions through different RAG techniques and **measures** which one works best (retrieval scores, answer quality, latency). Each technique is added as a toggle, and every step is evaluated against the same test set.

The goal is learning first. Working code that I don't understand is a failure, even if it runs.

## Language
- Always reply in **Arabic**.
- Keep every technical term in **English** (function, chunk, embedding, vector, prompt, commit, ...). Do not translate them.
- Code, comments in code, variable names, commit messages and README stay in English.

## How to work with me (very important)
1. **One function at a time.** Never write a whole file or several functions in one go.
2. Before writing code, explain in 2–3 simple sentences **what** this function does and **why** we need it in the RAG pipeline. Use a real-life example.
3. Write the function, then explain it **line by line** in simple Arabic. Assume I know basic Python but not RAG.
4. Explain **why it works** and what would go wrong with a different choice (for example: chunks too big or too small).
5. **Run it** and show me the output. Explain what the output means.
6. **Stop and wait** until I say "next" (or «التالي») before moving to the next function.
7. After each function, encourage me to delete it and **rewrite it myself** from memory, then review my version.
8. When I write code myself, review it: say what is correct, what can be improved, and why. Don't just rewrite it for me.
9. If I ask about a new term, explain it simply with an example before continuing.
10. Keep things simple. No new library, folder or abstraction unless the current step needs it. Explain any new library before installing it (and add it to `requirements.txt`).
11. Theory and big-picture planning are discussed with my main Claude assistant. Here, focus on the **code and its explanation**.
12. At the end of each step, suggest a commit message and remind me to `git commit` and `git push`.

## Environment
- Windows, VS Code, Python with a virtual environment in `.venv` (activate with `.venv\Scripts\activate`).
- Hardware: 16 GB RAM, NVIDIA RTX 5070 (12 GB VRAM).
- Local LLM: Ollama (e.g. `qwen2.5:7b`, good with Arabic). No paid APIs unless I ask.

## The full plan (10 steps)
Each step adds one technique, and from Step 4 onward every step is scored with the evaluation.

| Step | Technique | What it adds |
|------|-----------|--------------|
| 1 | **Naive RAG** | Load `.txt` files, split into chunks with overlap, score chunks by shared words with the question, take top-k, build a prompt with citations. File: `step1_naive_rag.py` (4 TASKs). Then 1b: send the prompt to Ollama. |
| 2 | **Embeddings** | Turn text into vectors with a multilingual embedding model (e.g. `intfloat/multilingual-e5-small`) and rank by cosine similarity, so search works by meaning, not exact words. Compare with Step 1. |
| 3 | **Vector database + real PDFs** | Store vectors in Chroma (persisted on disk). Load PDFs with page numbers as metadata for citations. Reorganise code into `src/rag_arena/` (loaders, chunking, retrievers, generation). |
| 4 | **Evaluation** | A test set (~50 questions with the correct answer and the chunk that contains it, plus some unanswerable questions). Retrieval metrics: Hit rate / Recall@k, MRR. Answer metrics: correctness, faithfulness, "I don't know" handling, using LLM-as-a-judge. Results saved per technique. Folder: `eval/`. |
| 5 | **Hybrid search** | Combine BM25 (keyword) with vector search and merge results (e.g. Reciprocal Rank Fusion). Measure the gain. |
| 6 | **Reranking** | Retrieve top ~20, then re-sort with a cross-encoder reranker (e.g. `BAAI/bge-reranker-v2-m3`). Measure the gain and the extra latency. |
| 7 | **Query rewriting** | The LLM rewrites vague questions before search (query rewriting, multi-query, HyDE). Measure. |
| 8 | **Agentic / self-correcting RAG** | The system grades retrieved chunks and its own answer, and searches again if they are weak. Measure. |
| 9 | **GraphRAG** | Extract entities and relations into a knowledge graph for questions that span many documents. Measure. |
| 10 | **Web app + dashboard + Docker** | UI (Streamlit) with a toggle per technique, an evaluation dashboard comparing all techniques (scores, latency), FastAPI backend, Dockerfile, polished README with architecture diagram, results table and demo GIF. Folder: `app/`. |

Data: start with the small files in `data/`, then use a public dataset with ready questions and answers (e.g. SQuAD or SciFact) for evaluation, and let users upload their own PDFs in the demo.

## Current status
- [x] Step 1 — TASK 1 `load_documents`
- [x] Step 1 — TASK 2 `chunk_text`
- [x] Step 1 — TASK 3 `retrieve`
- [x] Step 1 — TASK 4 `build_prompt`
- [x] Step 1b — connect to Ollama
- [x] Step 2 — `embed` (sentence-transformers, multilingual-e5-small)
- [x] Step 2 — cosine similarity
- [x] Step 2 — `retrieve` by meaning + compare with Step 1
- [x] Step 3 — `load_pdfs` (pypdf, page metadata, NFKC for Arabic)
- [x] Step 3 — `chunk_pages` (per-page chunks, stable ids like `file.pdf-p7-c2`)
- [x] Step 3 — `build_index` (Chroma PersistentClient in `chroma_db/`, cosine, skip if already built)
- [x] Step 3 — `retrieve` from Chroma (score = 1 - distance)
- [x] Step 3 — `build_prompt` with `[file.pdf, p.N]` citations + Ollama answer
- [x] Step 3 — reorganise code into `src/rag_arena/` (`answer` in `pipeline.py`, installed with `pip install -e .`)
- [x] Step 4 — first 10 questions in `eval/test_set.json` (8 answerable + 2 unanswerable; grow to ~50 later)
- [x] Step 4 — retrieval metrics in `eval/run_eval.py` (Hit rate@k, MRR, latency, hits per question type); test set grown to 23
- [x] Step 4 — judges in `eval/judge.py`: `judge_correctness`, `judge_faithfulness` (LLM-as-a-judge), `says_idk` (rule-based)
- [x] Step 4 — `grade_answer` + `answer_metrics` in `run_eval.py` (correct, faithful, IDK on unanswerable / answerable)
- [x] Step 4 — `save_results`: scores, config and per-question grades in `eval/results/<technique>.json`
- [x] Step 4 — judge validation: I agreed with 19/19 correctness verdicts, so no jury / bigger judge for now (faithfulness not validated yet)
- [x] Step 4 — test set grown to 50 (11 easy, 15 cross_lingual, 7 vague, 7 detail, 10 unanswerable). Baseline: embeddings 65% hit, 50% correct; keyword 42% hit, 38% correct
- [x] Step 5 — `tokenize` in `retrievers.py` (lowercase, strip Arabic diacritics, `\w+` drops punctuation)
- [x] Step 5 — `build_bm25` + `retrieve_bm25` (`rank_bm25`, epsilon=0). BM25: 50% hit, MRR 0.45, 40% correct (better than keyword, below embeddings)
- [x] Step 5 — `rrf_merge` + `retrieve_hybrid` (BM25 + embeddings, 10 candidates each, rrf_k=60). Hybrid is WORSE than embeddings: 60% hit, 40% correct, 68% faithful. Cause: pypdf glues Arabic words (`أكتوبرالإمارات`), so BM25 returns wrong chunks that RRF rewards
- [x] Step 5 — `load_pdfs` now uses PyMuPDF (pypdf glued Arabic words; long tokens 66 → 6, English unchanged). Re-measured: hybrid 65% hit, MRR 0.58, 50% correct = ties embeddings (65%, 0.62, 50%), not better yet. BM25 53% hit. Embeddings unchanged. BM25 still blind on cross_lingual (1/15)
- Note: LLM judge noise is about ±8% (keyword faithful moved 78% → 86% with identical retrieval). Trust hit/MRR more than small faithful changes
- [ ] Step 5 — then `arabic_light_stem` as a separate toggle (strip ال / وال / بال / لل ..., min length), measured on its own
- Known issues found by eval: cross_lingual retrieval is weak (2/15 hits); Arabic PDF text still has some line parts in the wrong order and words glued to digits (`وتولاه2017`, 250 tokens), even with PyMuPDF

Update this checklist as steps are finished.
