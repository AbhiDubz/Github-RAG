"""The two local models. Imported lazily so the rest of the package (and the
tests) work without PyTorch or a running Ollama server."""
from __future__ import annotations

from .config import Settings


def local_embedder(settings: Settings):
    """HuggingFace sentence-embedding model, run in-process on this machine."""
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding

    return HuggingFaceEmbedding(model_name=settings.embed_model)


def local_llm(settings: Settings):
    """Chat model served by Ollama on localhost."""
    from llama_index.llms.ollama import Ollama

    return Ollama(
        model=settings.llm_model,
        base_url=settings.ollama_url,
        request_timeout=180.0,
        temperature=0.1,
    )
