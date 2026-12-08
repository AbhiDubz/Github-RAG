"""Chunk documents, embed the chunks, and persist the vector index to disk."""
from __future__ import annotations

from pathlib import Path

from llama_index.core import Document, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.node_parser import SentenceSplitter

from .config import Settings


def build_index(documents: list[Document], embed_model, settings: Settings,
                persist_dir: Path | None = None) -> VectorStoreIndex:
    """Split each document into overlapping chunks, embed them, and store the vectors."""
    splitter = SentenceSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    index = VectorStoreIndex.from_documents(
        documents, transformations=[splitter], embed_model=embed_model, show_progress=False
    )
    if persist_dir is not None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(persist_dir))
    return index


def load_index(persist_dir: Path, embed_model) -> VectorStoreIndex:
    """Reload a previously built index. The same embedding model must be used
    for queries as for indexing, or the vectors are not comparable."""
    storage = StorageContext.from_defaults(persist_dir=str(persist_dir))
    return load_index_from_storage(storage, embed_model=embed_model)


def index_exists(persist_dir: Path) -> bool:
    return (persist_dir / "docstore.json").exists()
