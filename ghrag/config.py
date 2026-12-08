"""Settings for the pipeline. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    # Local embedding model (downloaded once by sentence-transformers, then runs offline).
    embed_model: str = os.getenv("GHRAG_EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    # Model served by a local Ollama instance.
    llm_model: str = os.getenv("GHRAG_LLM_MODEL", "llama3.2")
    ollama_url: str = os.getenv("GHRAG_OLLAMA_URL", "http://localhost:11434")
    # Chunking: sizes are in tokens. Overlap keeps a definition that straddles
    # a chunk boundary retrievable from either side.
    chunk_size: int = int(os.getenv("GHRAG_CHUNK_SIZE", "512"))
    chunk_overlap: int = int(os.getenv("GHRAG_CHUNK_OVERLAP", "64"))
    # How many chunks are retrieved and handed to the LLM per question.
    top_k: int = int(os.getenv("GHRAG_TOP_K", "5"))
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("GHRAG_DATA_DIR", "data")))

    @property
    def repos_dir(self) -> Path:
        return self.data_dir / "repos"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"
