"""Unit and API tests for Phase 1 GitHub ingestion and file filtering."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.ingestion.file_filter import analyze_repository_files
from backend.ingestion.github_client import (
    InvalidRepoURLError,
    RepoNotFoundError,
    RepoTooLargeError,
    UnsafeArchiveError,
    make_repo_id,
    parse_repo_url,
    safe_extract_zip,
)
from backend.main import app


def test_parse_repo_url_valid_variants():
    assert parse_repo_url("https://github.com/pallets/click") == ("pallets", "click")
    assert parse_repo_url("https://github.com/pallets/click/") == ("pallets", "click")
    assert parse_repo_url("https://github.com/pallets/click.git") == ("pallets", "click")
    assert parse_repo_url("  https://github.com/Yashika-855/RepoPilot/  ") == (
        "Yashika-855",
        "RepoPilot",
    )


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "not-a-url",
        "ftp://github.com/pallets/click",
        "https://gitlab.com/pallets/click",
        "https://github.com/pallets",
        "https://github.com/pallets/click/tree/main",
        "https://github.com/pallets/click?tab=readme",
    ],
)
def test_parse_repo_url_rejects_invalid(bad_url: str):
    with pytest.raises(InvalidRepoURLError):
        parse_repo_url(bad_url)


def test_safe_extract_zip_strips_single_root(tmp_path: Path):
    zip_path = tmp_path / "repo.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("owner-repo-1234567/README.md", "# Hello\n")
        zf.writestr("owner-repo-1234567/src/app.py", "print('hi')\n")

    out_dir = tmp_path / "extracted"
    safe_extract_zip(zip_path, out_dir)

    assert (out_dir / "README.md").read_text(encoding="utf-8") == "# Hello\n"
    assert (out_dir / "src" / "app.py").read_text(encoding="utf-8") == "print('hi')\n"


@pytest.mark.parametrize("unsafe_name", ["../escape.txt", "root/../../escape.txt", "/etc/passwd", "C:\\evil.txt"])
def test_safe_extract_zip_rejects_unsafe_paths(tmp_path: Path, unsafe_name: str):
    zip_path = tmp_path / "bad.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr(unsafe_name, "bad")

    with pytest.raises(UnsafeArchiveError):
        safe_extract_zip(zip_path, tmp_path / "out")


def test_safe_extract_zip_skips_symlinks(tmp_path: Path):
    zip_path = tmp_path / "symlink.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("repo/normal.py", "x = 1\n")
        link_info = zipfile.ZipInfo("repo/link.py")
        link_info.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(link_info, "/etc/passwd")

    out_dir = tmp_path / "out"
    safe_extract_zip(zip_path, out_dir)

    assert (out_dir / "normal.py").exists()
    assert not (out_dir / "link.py").exists()


def test_safe_extract_zip_enforces_size_limit(tmp_path: Path):
    zip_path = tmp_path / "big.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("repo/big.txt", "a" * 4096)

    with pytest.raises(RepoTooLargeError):
        safe_extract_zip(zip_path, tmp_path / "out", max_extracted_bytes=1024)


def test_analyze_repository_files_filters_and_parses_metadata(tmp_path: Path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret", encoding="utf-8")
    (tmp_path / "node_modules" / "pkg").mkdir(parents=True)
    (tmp_path / "node_modules" / "pkg" / "index.js").write_text("console.log(1);", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "mod.pyc").write_bytes(b"\x00\x01")
    (tmp_path / ".env").write_text("API_KEY=secret", encoding="utf-8")
    (tmp_path / "package-lock.json").write_text("{}", encoding="utf-8")
    (tmp_path / "binary.py").write_bytes(b"abc\x00def")
    (tmp_path / "huge.py").write_text("x = 1\n" * 50000, encoding="utf-8")

    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "main.py").write_text("print('hello')\nprint('world')\n", encoding="utf-8")
    (tmp_path / "index.js").write_text("const a = 1;\n", encoding="utf-8")
    (tmp_path / "requirements.txt").write_text("fastapi==0.115.0\n# comment\nuvicorn\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["pydantic>=2.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        '{"dependencies": {"express": "^4.18.0"}, "devDependencies": {"vitest": "^1.0.0"}}',
        encoding="utf-8",
    )

    summary = analyze_repository_files(tmp_path, max_file_bytes=200 * 1024)

    assert "backend/main.py" in summary["files"]
    assert "index.js" in summary["files"]
    assert "huge.py" not in summary["files"]
    assert "binary.py" not in summary["files"]
    assert "package-lock.json" not in summary["files"]
    assert ".env" not in summary["files"]
    assert all("node_modules" not in f and ".git" not in f for f in summary["files"])

    assert summary["languages"]["Python"] == 2
    assert summary["languages"]["JavaScript"] == 1
    assert summary["entry_points"] == ["backend/main.py", "index.js"]
    assert "fastapi==0.115.0" in summary["dependencies"]["python"]
    assert "pydantic>=2.0" in summary["dependencies"]["python"]
    assert "express@^4.18.0" in summary["dependencies"]["javascript"]
    assert "vitest@^1.0.0" in summary["dependencies"]["javascript"]


def test_ingest_endpoint_success_and_errors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sample_repo = tmp_path / "sample"
    sample_repo.mkdir()
    (sample_repo / "app.py").write_text("from fastapi import FastAPI\napp = FastAPI()\n", encoding="utf-8")
    (sample_repo / "requirements.txt").write_text("fastapi\n", encoding="utf-8")

    monkeypatch.setattr("backend.api.routes.get_commit_sha", lambda owner, repo: "abcdef1234567890")
    monkeypatch.setattr("backend.api.routes.download_repo", lambda owner, repo, sha: sample_repo)
    # Indexing has its own tests, and this one must not download the model.
    monkeypatch.setattr("backend.api.routes.index_repository", lambda repo_id, path, summary: 3)

    client = TestClient(app)
    resp = client.post("/ingest", json={"repo_url": "https://github.com/octocat/hello-world"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["repo_id"] == make_repo_id("octocat", "hello-world", "abcdef1234567890")
    assert data["repo_id"] == "octocat__hello-world__abcdef1"
    assert data["entry_points"] == ["app.py"]
    assert data["chunk_count"] == 3
    assert data["languages"]["Python"] == 2
    assert data["dependencies"]["python"] == ["fastapi"]

    bad_resp = client.post("/ingest", json={"repo_url": "https://gitlab.com/octocat/hello-world"})
    assert bad_resp.status_code == 400

    def raise_not_found(owner, repo):
        raise RepoNotFoundError("Repository not found.")

    monkeypatch.setattr("backend.api.routes.get_commit_sha", raise_not_found)
    missing_resp = client.post("/ingest", json={"repo_url": "https://github.com/octocat/missing"})
    assert missing_resp.status_code == 404
def test_dependencies_only_read_from_repo_root(tmp_path: Path):
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\nversion = "1.0"\ndependencies = ["colorama"]\n',
        encoding="utf-8",
    )
    nested = tmp_path / "examples" / "demo"
    nested.mkdir(parents=True)
    (nested / "pyproject.toml").write_text(
        '[project]\nname = "ex"\nversion = "1.0"\ndependencies = ["pillow"]\n',
        encoding="utf-8",
    )
    (nested / "package.json").write_text(
        '{"dependencies": {"left-pad": "1.0.0"}}', encoding="utf-8"
    )

    result = analyze_repository_files(tmp_path)

    assert result["dependencies"] == {"python": ["colorama"]}