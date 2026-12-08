"""Retrieve the most relevant chunks for a question and have the LLM answer from them."""
from __future__ import annotations

from dataclasses import dataclass

from llama_index.core import VectorStoreIndex

PROMPT = """You are answering questions about a source code repository.
Use only the excerpts below. Cite the file path for every claim, like [src/app.py].
If the excerpts do not contain the answer, say so instead of guessing.

{context}

Question: {question}
Answer:"""


@dataclass
class Source:
    file_path: str
    score: float
    text: str


@dataclass
class Answer:
    text: str
    sources: list[Source]


def retrieve(index: VectorStoreIndex, question: str, top_k: int) -> list[Source]:
    """Embed the question and return the top_k chunks by cosine similarity."""
    retriever = index.as_retriever(similarity_top_k=top_k)
    return [
        Source(
            file_path=hit.node.metadata.get("file_path", "unknown"),
            score=float(hit.score or 0.0),
            text=hit.node.get_content(),
        )
        for hit in retriever.retrieve(question)
    ]


def build_prompt(question: str, sources: list[Source]) -> str:
    context = "\n\n".join(f"--- {s.file_path} ---\n{s.text}" for s in sources)
    return PROMPT.format(context=context, question=question)


def answer(index: VectorStoreIndex, llm, question: str, top_k: int) -> Answer:
    sources = retrieve(index, question, top_k)
    if not sources:
        return Answer("Nothing in the index matched that question.", [])
    completion = llm.complete(build_prompt(question, sources))
    return Answer(str(completion).strip(), sources)
