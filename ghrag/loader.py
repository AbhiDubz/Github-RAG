"""Turn a GitHub URL or local path into a list of LlamaIndex Documents."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Iterator

from llama_index.core import Document

# File types worth indexing, mapped to a language label stored in metadata.
LANGUAGES = {
    ".py": "python", ".js": "javascript", ".jsx": "javascript", ".ts": "typescript",
    ".tsx": "typescript", ".go": "go", ".rs": "rust", ".java": "java", ".kt": "kotlin",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp", ".cs": "csharp",
    ".swift": "swift", ".rb": "ruby", ".php": "php", ".sh": "shell", ".sql": "sql",
    ".md": "markdown", ".rst": "text", ".txt": "text", ".toml": "config",
    ".yaml": "config", ".yml": "config", ".json": "config",
}
# Directories that hold dependencies, build output, or VCS data rather than source.
SKIP_DIRS = {
    ".git", "node_modules", ".venv", "venv", "env", "__pycache__", "dist", "build",
    "target", ".next", ".idea", ".vscode", "vendor", ".pytest_cache", ".mypy_cache",
}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock", "uv.lock"}
MAX_FILE_BYTES = 200_000  # skip generated or minified files

_URL = re.compile(r"^(https://|git@)[\w.\-]+[:/][\w.\-]+/[\w.\-]+?(\.git)?/?$")


def is_repo_url(source: str) -> bool:
    return bool(_URL.match(source.strip()))


def repo_name(source: str) -> str:
    """'https://github.com/owner/name.git' -> 'owner__name'; a local path -> its folder name."""
    source = source.strip().rstrip("/")
    if is_repo_url(source):
        owner, name = re.split(r"[:/]", source.removesuffix(".git"))[-2:]
        return f"{owner}__{name}"
    return Path(source).resolve().name


def resolve_repo(source: str, repos_dir: Path) -> Path:
    """Return a local directory for `source`, shallow-cloning it first if it is a URL."""
    if not is_repo_url(source):
        path = Path(source).expanduser().resolve()
        if not path.is_dir():
            raise FileNotFoundError(f"Not a directory or a repository URL: {source}")
        return path
    dest = repos_dir / repo_name(source)
    if dest.exists():
        subprocess.run(["git", "-C", str(dest), "pull", "--ff-only"], check=False)
    else:
        repos_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", source.strip(), str(dest)], check=True)
    return dest


def iter_source_files(root: Path) -> Iterator[Path]:
    """Yield indexable files under `root`, in a stable order."""
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.relative_to(root).parts):
            continue
        if path.name in SKIP_FILES or path.suffix.lower() not in LANGUAGES:
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            continue
        yield path


def load_documents(root: Path) -> list[Document]:
    """Read every indexable file into a Document tagged with its path and language."""
    documents = []
    for path in iter_source_files(root):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not text.strip():
            continue
        rel = path.relative_to(root).as_posix()
        documents.append(
            Document(
                text=text,
                doc_id=rel,
                metadata={"file_path": rel, "language": LANGUAGES[path.suffix.lower()]},
                # The path is useful to the embedder and the LLM; the language label is not.
                excluded_embed_metadata_keys=["language"],
                excluded_llm_metadata_keys=["language"],
            )
        )
    return documents
