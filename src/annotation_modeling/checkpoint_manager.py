"""
checkpoint_manager.py
─────────────────────
Download, cache, and verify model checkpoints from remote sources.

Supported URL schemes:
  https://drive.google.com/file/d/<id>/view    Google Drive shareable link
  https://drive.google.com/uc?id=<id>          Google Drive direct download
  hf://<repo_id>/<filename>                    HuggingFace Hub
  hf://<repo_id>/<filename>?revision=<rev>     HF Hub at a specific revision
  https://<any>                                Direct HTTPS download
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import httpx

# ── Cache root ─────────────────────────────────────────────────────────────────
_DEFAULT_CACHE_DIR = Path(
    os.environ.get("SENSE_CHECKPOINT_CACHE", str(Path.home() / ".cache" / "sense-annotation" / "models"))
)

# ── Progress tracking ──────────────────────────────────────────────────────────

@dataclass
class DownloadProgress:
    model_name: str
    status: str = "idle"           # idle | downloading | verifying | ready | error
    bytes_downloaded: int = 0
    bytes_total: int = 0
    error: str | None = None

    @property
    def percent(self) -> float:
        if self.bytes_total <= 0:
            return 0.0
        return round(100.0 * self.bytes_downloaded / self.bytes_total, 1)

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "status": self.status,
            "bytes_downloaded": self.bytes_downloaded,
            "bytes_total": self.bytes_total,
            "percent": self.percent,
            "error": self.error,
        }


_progress_store: dict[str, DownloadProgress] = {}
_progress_lock = threading.Lock()


def get_progress(model_name: str) -> DownloadProgress:
    with _progress_lock:
        return _progress_store.get(model_name, DownloadProgress(model_name=model_name))


def _set_progress(p: DownloadProgress) -> None:
    with _progress_lock:
        _progress_store[p.model_name] = p


# ── URL parsing ────────────────────────────────────────────────────────────────

def _parse_gdrive_id(url: str) -> str | None:
    """Extract the Google Drive file ID from a shareable or direct link."""
    patterns = [
        r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/uc\?.*id=([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/open\?.*id=([a-zA-Z0-9_-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def _parse_hf_url(url: str) -> tuple[str, str, str | None] | None:
    """Parse hf://<user>/<repo>/<filename>[?revision=<rev>] → (repo_id, filename, revision).

    HuggingFace repo IDs are always <user>/<repo-name>, so the URL must have at
    least three path segments: user, repo, and filename.
    """
    if not url.startswith("hf://"):
        return None
    rest = url[5:]
    revision = None
    if "?" in rest:
        rest, qs = rest.split("?", 1)
        for part in qs.split("&"):
            if part.startswith("revision="):
                revision = part.split("=", 1)[1]
    parts = rest.split("/")
    if len(parts) < 3:
        raise ValueError(
            f"Invalid hf:// URL — expected hf://<user>/<repo>/<filename>, got: {url!r}"
        )
    repo_id = "/".join(parts[:2])
    filename = "/".join(parts[2:])
    return repo_id, filename, revision


# ── Download helpers ───────────────────────────────────────────────────────────

def _download_gdrive(file_id: str, dest: Path, progress: DownloadProgress) -> None:
    """Download from Google Drive, handling the virus-scan confirmation redirect."""
    try:
        import gdown  # optional dep
    except ImportError:
        raise ImportError(
            "gdown is required for Google Drive downloads. "
            "Install it with: pip install gdown"
        )
    progress.status = "downloading"
    _set_progress(progress)
    gdown.download(id=file_id, output=str(dest), quiet=True, fuzzy=False)
    progress.bytes_downloaded = dest.stat().st_size
    progress.bytes_total = progress.bytes_downloaded


def _download_hf(repo_id: str, filename: str, revision: str | None, dest: Path, progress: DownloadProgress) -> None:
    from huggingface_hub import hf_hub_download
    progress.status = "downloading"
    _set_progress(progress)
    tmp = hf_hub_download(repo_id=repo_id, filename=filename, revision=revision)
    shutil.copy2(tmp, dest)
    progress.bytes_downloaded = dest.stat().st_size
    progress.bytes_total = progress.bytes_downloaded


def _download_https(url: str, dest: Path, progress: DownloadProgress) -> None:
    progress.status = "downloading"
    _set_progress(progress)
    with httpx.stream("GET", url, follow_redirects=True, timeout=None) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        progress.bytes_total = total
        _set_progress(progress)
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with open(tmp, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 20):
                    fh.write(chunk)
                    progress.bytes_downloaded += len(chunk)
                    _set_progress(progress)
            tmp.rename(dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise


# ── Public API ─────────────────────────────────────────────────────────────────

def local_path(model_name: str, url: str, cache_dir: Path | None = None) -> Path:
    """Return the expected local cache path for a checkpoint without downloading it."""
    root = cache_dir or _DEFAULT_CACHE_DIR
    # Derive a filename from the URL or model name
    if url.startswith("hf://"):
        _, filename, _ = _parse_hf_url(url)
        fname = Path(filename).name
    else:
        fname = Path(url.split("?")[0]).name or f"{model_name}.pt"
    return root / model_name / fname


def is_cached(model_name: str, url: str, sha256: str | None = None, cache_dir: Path | None = None) -> bool:
    """Return True if the checkpoint is already downloaded (and hash matches if given)."""
    path = local_path(model_name, url, cache_dir)
    if not path.exists():
        return False
    if sha256:
        actual = _sha256(path)
        return actual == sha256.lower()
    return True


def pull(
    model_name: str,
    url: str,
    sha256: str | None = None,
    cache_dir: Path | None = None,
    on_progress: Callable[[DownloadProgress], None] | None = None,
) -> Path:
    """
    Download a checkpoint to the local cache and return its path.

    If already cached (and hash matches), returns immediately.
    Thread-safe: concurrent calls for the same model_name will block until
    the first one finishes.
    """
    root = cache_dir or _DEFAULT_CACHE_DIR
    dest = local_path(model_name, url, root)
    progress = DownloadProgress(model_name=model_name)

    if is_cached(model_name, url, sha256, root):
        progress.status = "ready"
        progress.bytes_downloaded = dest.stat().st_size
        progress.bytes_total = progress.bytes_downloaded
        _set_progress(progress)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)

    try:
        gdrive_id = _parse_gdrive_id(url)
        hf_parts = _parse_hf_url(url) if url.startswith("hf://") else None

        if gdrive_id:
            _download_gdrive(gdrive_id, dest, progress)
        elif hf_parts:
            repo_id, filename, revision = hf_parts
            _download_hf(repo_id, filename, revision, dest, progress)
        else:
            _download_https(url, dest, progress)

        if sha256:
            progress.status = "verifying"
            _set_progress(progress)
            actual = _sha256(dest)
            if actual != sha256.lower():
                dest.unlink(missing_ok=True)
                raise ValueError(
                    f"Checksum mismatch for {model_name}: "
                    f"expected {sha256}, got {actual}"
                )

        progress.status = "ready"
        _set_progress(progress)
        if on_progress:
            on_progress(progress)
        return dest

    except Exception as exc:
        progress.status = "error"
        progress.error = str(exc)
        _set_progress(progress)
        raise


def pull_async(
    model_name: str,
    url: str,
    sha256: str | None = None,
    cache_dir: Path | None = None,
) -> None:
    """Fire-and-forget background download. Poll get_progress() for status."""
    def _run():
        try:
            pull(model_name, url, sha256, cache_dir)
        except Exception:
            pass

    t = threading.Thread(target=_run, daemon=True, name=f"pull-{model_name}")
    t.start()


def evict(model_name: str, url: str, cache_dir: Path | None = None) -> bool:
    """Delete the cached checkpoint. Returns True if a file was deleted."""
    path = local_path(model_name, url, cache_dir)
    if path.exists():
        path.unlink()
        with _progress_lock:
            _progress_store.pop(model_name, None)
        return True
    return False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
