"""Generation: turn retrieved chunks into an answer with citations."""
import json
import urllib.request

from rag_arena.config import LLM_MODEL, OLLAMA_URL

INSTRUCTION = """\
Answer the question using ONLY the context below.
After each fact, cite its source label exactly as written, e.g. [file.pdf, p.3].
Answer in the same language as the question.
If the answer is not in the context, say "I don't know"."""


def build_prompt(question: str, hits: list[dict]) -> str:
    """Combine the instruction, the labelled chunks and the question.

    Each chunk gets a label like [file.pdf, p.2] that the LLM can cite.
    """
    context = "\n\n".join(
        f"[{hit['source']}, p.{hit['page']}]\n{hit['text']}" for hit in hits
    )
    return f"{INSTRUCTION}\n\nContext:\n{context}\n\nQuestion: {question}\nAnswer:"


def generate(prompt: str, model: str = LLM_MODEL) -> str:
    """Send `prompt` to the local Ollama server and return the LLM's answer.

    temperature=0 makes answers as repeatable as possible, so techniques
    can be compared fairly.
    """
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0},
    }
    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())["response"]
