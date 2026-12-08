"""End-to-end pipeline with a deterministic fake embedder and a fake LLM, so the
tests need neither PyTorch nor Ollama."""
import hashlib
import math
import re

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import MockLLM

from ghrag.config import Settings
from ghrag.engine import answer, build_prompt, retrieve
from ghrag.index import build_index, index_exists, load_index
from ghrag.loader import load_documents


class BagOfWordsEmbedding(BaseEmbedding):
    """Hashes each word into one of 256 buckets. Texts that share words get
    similar vectors, which is enough to test that retrieval ranks correctly."""

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 256] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def _get_text_embedding(self, text): return self._embed(text)
    def _get_query_embedding(self, query): return self._embed(query)
    async def _aget_query_embedding(self, query): return self._embed(query)


def make_repo(root):
    (root / "auth.py").write_text(
        "def verify_password(password, hashed):\n    return bcrypt.checkpw(password, hashed)\n")
    (root / "billing.py").write_text(
        "def charge_invoice(customer, amount):\n    return stripe.Charge.create(amount=amount)\n")
    return root


def test_retrieval_ranks_the_relevant_file_first(tmp_path):
    index = build_index(load_documents(make_repo(tmp_path)), BagOfWordsEmbedding(), Settings())
    hits = retrieve(index, "where do we verify a password", top_k=2)
    assert hits[0].file_path == "auth.py"
    assert hits[0].score >= hits[1].score


def test_prompt_contains_question_and_labelled_excerpts(tmp_path):
    index = build_index(load_documents(make_repo(tmp_path)), BagOfWordsEmbedding(), Settings())
    prompt = build_prompt("how are invoices charged", retrieve(index, "charge invoice", top_k=1))
    assert "--- billing.py ---" in prompt and "charge_invoice" in prompt
    assert "Question: how are invoices charged" in prompt


def test_answer_returns_llm_text_with_sources(tmp_path):
    index = build_index(load_documents(make_repo(tmp_path)), BagOfWordsEmbedding(), Settings())
    result = answer(index, MockLLM(max_tokens=20), "verify password", top_k=2)
    assert result.text
    assert {s.file_path for s in result.sources} == {"auth.py", "billing.py"}


def test_index_round_trips_through_disk(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    store = tmp_path / "index"
    assert not index_exists(store)
    build_index(load_documents(make_repo(repo)), BagOfWordsEmbedding(), Settings(), store)
    assert index_exists(store)
    reloaded = load_index(store, BagOfWordsEmbedding())
    assert retrieve(reloaded, "charge invoice amount", top_k=1)[0].file_path == "billing.py"


def test_long_files_are_split_into_overlapping_chunks(tmp_path):
    (tmp_path / "long.py").write_text("\n".join(f"def function_{i}(): return {i}" for i in range(600)))
    index = build_index(load_documents(tmp_path), BagOfWordsEmbedding(),
                        Settings(chunk_size=128, chunk_overlap=16))
    assert len(index.docstore.docs) > 5
