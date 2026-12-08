"""Command line: `python -m ghrag index <repo>` then `python -m ghrag ask <repo> "question"`."""
from __future__ import annotations

import argparse

from .config import Settings
from .engine import answer
from .index import build_index, index_exists, load_index
from .loader import load_documents, repo_name, resolve_repo
from .models import local_embedder, local_llm


def main() -> None:
    parser = argparse.ArgumentParser(prog="ghrag", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_index = sub.add_parser("index", help="clone (if needed), chunk, embed, and store a repository")
    p_index.add_argument("repo", help="GitHub URL or local path")
    p_ask = sub.add_parser("ask", help="ask a question about an indexed repository")
    p_ask.add_argument("repo", help="the same URL or path used for `index`")
    p_ask.add_argument("question")
    args = parser.parse_args()

    settings = Settings()
    persist_dir = settings.index_dir / repo_name(args.repo)
    embedder = local_embedder(settings)

    if args.command == "index":
        root = resolve_repo(args.repo, settings.repos_dir)
        documents = load_documents(root)
        build_index(documents, embedder, settings, persist_dir)
        print(f"Indexed {len(documents)} files from {root} into {persist_dir}")
        return

    if not index_exists(persist_dir):
        raise SystemExit(f"No index for {args.repo}. Run: python -m ghrag index {args.repo}")
    result = answer(load_index(persist_dir, embedder), local_llm(settings), args.question, settings.top_k)
    print(result.text)
    print("\nSources:")
    for source in result.sources:
        print(f"  {source.score:.3f}  {source.file_path}")


if __name__ == "__main__":
    main()
