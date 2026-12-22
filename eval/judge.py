"""LLM-as-a-judge: use the LLM to grade the RAG system's answers."""
from rag_arena.generation import generate

CORRECTNESS_PROMPT = """\
You are grading an answer to a question.
The answer is correct if it states the same fact as the reference answer,
even if the wording or the language is different.
Extra details are fine if they do not contradict the reference.
If the answer says "I don't know" or does not answer the question, it is incorrect.

Question: {question}
Reference answer: {expected}
Answer to grade: {answer}

Reply with exactly one word: correct or incorrect."""

FAITHFULNESS_PROMPT = """\
You are checking whether an answer is based only on the given context.
The answer is faithful if every fact in it can be found in the context.
It is unfaithful if it adds any fact that is not in the context,
even if that fact is true in the real world.
Ignore citation labels like [file.pdf, p.3]; check only the facts.
If the answer only says "I don't know", it is faithful, because it adds no facts.

Context:
{context}

Answer to check: {answer}

Reply with exactly one word: faithful or unfaithful."""


def judge_correctness(question: str, expected: str, answer: str) -> bool:
    """Ask the LLM whether `answer` means the same as `expected`."""
    prompt = CORRECTNESS_PROMPT.format(
        question=question, expected=expected, answer=answer
    )
    verdict = generate(prompt).strip().lower()
    # Check "incorrect" first, because the word "correct" is inside it.
    return "incorrect" not in verdict and "correct" in verdict


def judge_faithfulness(answer: str, hits: list[dict]) -> bool:
    """Ask the LLM whether every fact in `answer` is in the retrieved chunks."""
    # The judge reads plain text, so keep only each chunk's text.
    context = "\n\n".join(hit["text"] for hit in hits)
    prompt = FAITHFULNESS_PROMPT.format(context=context, answer=answer)
    verdict = generate(prompt).strip().lower()
    # Check "unfaithful" first, because the word "faithful" is inside it.
    return "unfaithful" not in verdict and "faithful" in verdict


# The generation prompt asks for "I don't know"; the Arabic phrase is a fallback.
IDK_PHRASES = ("i don't know", "لا أعرف")


def says_idk(answer: str) -> bool:
    """Return True if the answer refuses to answer ("I don't know")."""
    answer = answer.lower()
    return any(phrase in answer for phrase in IDK_PHRASES)
