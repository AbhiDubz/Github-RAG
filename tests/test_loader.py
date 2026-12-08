from pathlib import Path

import pytest

from ghrag.loader import is_repo_url, iter_source_files, load_documents, repo_name, resolve_repo


def make_repo(root: Path) -> Path:
    (root / "src").mkdir()
    (root / "src" / "app.py").write_text("def main():\n    return 'hi'\n")
    (root / "README.md").write_text("# Demo\n")
    (root / "empty.py").write_text("   \n")
    (root / "logo.png").write_bytes(b"\x89PNG")
    (root / "package-lock.json").write_text("{}")
    (root / "node_modules" / "dep").mkdir(parents=True)
    (root / "node_modules" / "dep" / "index.js").write_text("module.exports = 1")
    (root / "big.js").write_text("x" * 300_000)
    return root


def test_skips_dependencies_binaries_lockfiles_and_huge_files(tmp_path):
    names = [p.relative_to(tmp_path).as_posix() for p in iter_source_files(make_repo(tmp_path))]
    assert names == ["README.md", "empty.py", "src/app.py"]


def test_documents_carry_path_and_language_and_drop_empty_files(tmp_path):
    documents = load_documents(make_repo(tmp_path))
    assert [d.metadata["file_path"] for d in documents] == ["README.md", "src/app.py"]
    assert documents[1].metadata["language"] == "python"


@pytest.mark.parametrize("source,expected", [
    ("https://github.com/owner/name", "owner__name"),
    ("https://github.com/owner/name.git", "owner__name"),
    ("git@github.com:owner/name.git", "owner__name"),
])
def test_repo_name_from_url(source, expected):
    assert is_repo_url(source)
    assert repo_name(source) == expected


def test_local_path_is_used_in_place(tmp_path):
    assert not is_repo_url(str(tmp_path))
    assert resolve_repo(str(tmp_path), tmp_path / "unused") == tmp_path.resolve()


def test_missing_path_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        resolve_repo(str(tmp_path / "nope"), tmp_path)
