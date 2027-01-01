"""GitHub repository URL parsing, commit resolution, and safe archive download."""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import requests

from backend import limits

GITHUB_API_BASE = "https://api.github.com"
DEFAULT_REPOS_DIR = Path("data") / "repos"
MAX_DOWNLOAD_BYTES = limits.MAX_REPO_MB * 1024 * 1024  # size of the zip from GitHub
MAX_EXTRACTED_BYTES = 5 * MAX_DOWNLOAD_BYTES  # size after unzipping
REQUEST_TIMEOUT_SECONDS = 30
DOWNLOAD_TIMEOUT_SECONDS = 120
_VALID_SEGMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class GitHubIngestionError(Exception):
    """Base exception for GitHub ingestion failures with an HTTP status hint."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class InvalidRepoURLError(GitHubIngestionError):
    """Raised when a URL is not a valid public github.com repository URL."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


class RepoNotFoundError(GitHubIngestionError):
    """Raised when the repository does not exist or is private."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=404)


class GitHubRateLimitError(GitHubIngestionError):
    """Raised when GitHub API rate limits or access restrictions are hit."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429)


class RepoTooLargeError(GitHubIngestionError):
    """Raised when the downloaded or extracted repository exceeds size limits."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=413)


class UnsafeArchiveError(GitHubIngestionError):
    """Raised when a zip archive contains unsafe path traversal entries."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=400)


def make_repo_id(owner: str, repo: str, sha: str) -> str:
    """Build the canonical repository identifier used across storage and APIs."""
    return f"{owner}__{repo}__{sha[:7]}"


def parse_repo_url(url: str) -> tuple[str, str]:
    """Parse a public github.com repository URL into ``(owner, repo)``."""
    if not url or not isinstance(url, str):
        raise InvalidRepoURLError("Repository URL must be a non-empty string.")

    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise InvalidRepoURLError("Only http:// or https:// github.com URLs are supported.")

    host = (parsed.hostname or "").lower()
    if host not in {"github.com", "www.github.com"}:
        raise InvalidRepoURLError(f"Unsupported host '{host}'. Only github.com URLs are allowed.")

    if parsed.query or parsed.fragment:
        raise InvalidRepoURLError("Repository URL must not include query parameters or fragments.")

    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) != 2:
        raise InvalidRepoURLError(
            "Expected a repository URL in the form https://github.com/<owner>/<repo>."
        )

    owner, repo = parts
    if repo.endswith(".git"):
        repo = repo[:-4]

    for label, value in (("owner", owner), ("repo", repo)):
        if not value or value in {".", ".."} or not _VALID_SEGMENT_RE.match(value):
            raise InvalidRepoURLError(f"Invalid GitHub {label} name: '{value}'.")

    return owner, repo


def _github_headers() -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "RepoPilot",
    }
    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _raise_for_github_status(response: requests.Response, owner: str, repo: str) -> None:
    status = response.status_code
    if status == 404:
        raise RepoNotFoundError(
            f"Repository '{owner}/{repo}' was not found or is private."
        )
    if status in {403, 429}:
        remaining = response.headers.get("X-RateLimit-Remaining")
        if status == 429 or remaining == "0":
            raise GitHubRateLimitError(
                "GitHub API rate limit exceeded. Configure GITHUB_TOKEN in .env or try again later."
            )
        raise GitHubRateLimitError(
            f"GitHub API denied access (HTTP {status}). Check GITHUB_TOKEN permissions or rate limits."
        )
    if status >= 400:
        raise GitHubIngestionError(
            f"GitHub API request failed with HTTP {status}.",
            status_code=502,
        )


def get_commit_sha(owner: str, repo: str) -> str:
    """Fetch the HEAD commit SHA for a public GitHub repository."""
    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/commits/HEAD"
    try:
        response = requests.get(
            url,
            headers=_github_headers(),
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise GitHubIngestionError(
            f"Network error contacting GitHub API: {exc}",
            status_code=502,
        ) from exc

    _raise_for_github_status(response, owner, repo)

    try:
        payload = response.json()
    except ValueError as exc:
        raise GitHubIngestionError("Invalid JSON received from GitHub API.", status_code=502) from exc

    sha = payload.get("sha")
    if not sha or not isinstance(sha, str):
        raise GitHubIngestionError("GitHub API response did not include a commit SHA.", status_code=502)
    return sha


def _is_symlink_zipinfo(info: zipfile.ZipInfo) -> bool:
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _strip_common_root(names: list[str]) -> str | None:
    """Return the single top-level folder prefix shared by all zip entries, if any."""
    top_levels = set()
    for name in names:
        posix = PurePosixPath(name)
        if not posix.parts:
            continue
        top_levels.add(posix.parts[0])
    if len(top_levels) == 1:
        root = next(iter(top_levels))
        if root not in {"", ".", ".."}:
            return root
    return None


def safe_extract_zip(
    zip_path: Path,
    target_dir: Path,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
) -> Path:
    """Safely extract a zip archive into ``target_dir``, enforcing path and size guards."""
    target_dir.mkdir(parents=True, exist_ok=True)
    target_root = target_dir.resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        non_empty_names = [info.filename for info in infos if info.filename]

        # Validate every entry up front before stripping any shared root folder.
        for info in infos:
            raw_name = info.filename
            if not raw_name:
                continue
            posix_path = PurePosixPath(raw_name)
            if posix_path.is_absolute() or "\\" in raw_name or ".." in posix_path.parts:
                raise UnsafeArchiveError(f"Unsafe zip entry path rejected: '{raw_name}'.")
            if len(posix_path.parts) > 0 and ":" in posix_path.parts[0]:
                raise UnsafeArchiveError(f"Unsafe zip entry path rejected: '{raw_name}'.")

        shared_root = _strip_common_root(non_empty_names)
        total_written = 0

        for info in infos:
            if _is_symlink_zipinfo(info):
                continue

            parts = PurePosixPath(info.filename).parts
            if shared_root and parts and parts[0] == shared_root:
                parts = parts[1:]
            if not parts:
                continue

            rel_path = Path(*parts)
            dest = (target_root / rel_path).resolve()
            if not dest.is_relative_to(target_root):
                raise UnsafeArchiveError(
                    f"Zip entry escapes target directory: '{info.filename}'."
                )

            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue

            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, open(dest, "wb") as dst:
                while True:
                    chunk = src.read(65536)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_extracted_bytes:
                        raise RepoTooLargeError(
                            f"Extracted repository exceeds {max_extracted_bytes // (1024 * 1024)} MB limit."
                        )
                    dst.write(chunk)

    return target_dir


def download_repo(
    owner: str,
    repo: str,
    sha: str,
    base_dir: Path | str = DEFAULT_REPOS_DIR,
    max_download_bytes: int = MAX_DOWNLOAD_BYTES,
    max_extracted_bytes: int = MAX_EXTRACTED_BYTES,
) -> Path:
    """Download the repository zipball at ``sha`` and return the extracted root path."""
    repo_id = make_repo_id(owner, repo, sha)
    target_dir = Path(base_dir) / repo_id
    if target_dir.exists() and any(target_dir.iterdir()):
        return target_dir

    url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/zipball/{sha}"
    try:
        response = requests.get(
            url,
            headers=_github_headers(),
            stream=True,
            timeout=DOWNLOAD_TIMEOUT_SECONDS,
        )
    except requests.RequestException as exc:
        raise GitHubIngestionError(
            f"Network error downloading repository archive: {exc}",
            status_code=502,
        ) from exc

    _raise_for_github_status(response, owner, repo)

    content_length = response.headers.get("Content-Length")
    if content_length and content_length.isdigit() and int(content_length) > max_download_bytes:
        response.close()
        raise RepoTooLargeError(
            f"Repository archive exceeds {max_download_bytes // (1024 * 1024)} MB download limit."
        )

    tmp_zip_path: Path | None = None
    staging_dir: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp_file:
            tmp_zip_path = Path(tmp_file.name)
            downloaded = 0
            for chunk in response.iter_content(chunk_size=65536):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > max_download_bytes:
                    raise RepoTooLargeError(
                        f"Repository archive exceeds {max_download_bytes // (1024 * 1024)} MB download limit."
                    )
                tmp_file.write(chunk)

        Path(base_dir).mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=f".{repo_id}.", dir=str(base_dir)))
        safe_extract_zip(tmp_zip_path, staging_dir, max_extracted_bytes=max_extracted_bytes)

        if target_dir.exists():
            shutil.rmtree(target_dir)
        staging_dir.replace(target_dir)
        staging_dir = None
        return target_dir
    except zipfile.BadZipFile as exc:
        raise GitHubIngestionError("Downloaded archive is not a valid zip file.", status_code=502) from exc
    finally:
        response.close()
        if tmp_zip_path and tmp_zip_path.exists():
            tmp_zip_path.unlink(missing_ok=True)
        if staging_dir and staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
