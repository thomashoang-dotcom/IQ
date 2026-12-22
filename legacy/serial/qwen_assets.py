"""Verified CPU setup for experiment C. No model is loaded at import time.

For offline operation, put Qwen3-8B-Q4_K_M.gguf and
llama-b6750-bin-ubuntu-x64.zip in the local cache directory, then set
IQ_QWEN_OFFLINE=1. The live comparison requires both pinned files.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from time import perf_counter, sleep
import hashlib
import http.client
import os
import platform
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile

from v4_rental_qwen import (
    MODEL_BYTES, MODEL_FILENAME, MODEL_SHA256, MODEL_URL, QwenCPUBackend,
)

RELEASE = "llama-b6750-bin-ubuntu-x64.zip"
RELEASE_URL = "https://github.com/ggml-org/llama.cpp/releases/download/b6750/" + RELEASE
RELEASE_BYTES = 13_070_090
RELEASE_SHA256 = "1fcf42ab24ead83cfaff7bfc6a99cdd584910006fb8ea895eee179bd847671d4"
SERVER_SHA256 = "a0e2bf77b6339e3fa2187048279dcfa76655361ed1069669e850bd4392691acd"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _transfer(target, url, expected):
    """Resume only at a matching byte range. Restart if a server sends a full body."""
    offset = target.stat().st_size if target.exists() else 0
    headers = {"Accept-Encoding": "identity", "User-Agent": "IQ-Colab-CPU/1"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=90) as response:
        if response.status == 200:
            offset = 0
        elif response.status == 206:
            span = response.headers.get("Content-Range", "")
            if not span.startswith(f"bytes {offset}-") or not span.endswith(f"/{expected}"):
                raise ValueError("Unexpected response byte range. Check the model host.")
        else:
            raise OSError(f"Unexpected download status {response.status}")
        with target.open("ab" if offset else "wb") as out:
            next_log = offset + 512 * 1024**2
            while chunk := response.read(2**20):
                if out.tell() + len(chunk) > expected:
                    raise ValueError("Downloaded content exceeds the pinned file size.")
                out.write(chunk)
                if out.tell() >= next_log:
                    print(f"  {out.tell()/1e9:.2f} / {expected/1e9:.2f} GB", flush=True)
                    next_log += 512 * 1024**2
            out.flush()
            os.fsync(out.fileno())


def _asset(root, name, url, size, sha):
    path = root / name
    part = path.with_name(name + ".part")
    for candidate in (path, part):
        if candidate.is_symlink() or (candidate.exists() and not candidate.is_file()):
            raise ValueError(f"Expected a regular local file at {candidate}")
    record = {"filename": name, "expected_bytes": size, "sha256": sha,
              "cache_hit": path.exists(), "download_seconds": 0.0,
              "verification_seconds": 0.0, "attempts": 0,
              "initial_partial_bytes": part.stat().st_size if part.exists() else 0}

    def verified(candidate):
        t = perf_counter()
        good = candidate.stat().st_size == size and _digest(candidate) == sha
        record["verification_seconds"] += perf_counter() - t
        return good

    if path.exists():
        if not verified(path):
            raise ValueError(f"Cached file failed size or SHA-256 verification. Move {path} "
                             "aside and rerun experiment C to restore a verified copy.")
        return path, record
    if part.exists() and part.stat().st_size > size:
        part.unlink()
    for attempt in range(4):
        have = part.stat().st_size if part.exists() else 0
        if have < size:
            if os.environ.get("IQ_QWEN_OFFLINE", "") == "1":
                raise FileNotFoundError(f"Offline experiment C requires {path}. Install both "
                                        f"{MODEL_FILENAME} and {RELEASE} under {root}.")
            if shutil.disk_usage(root).free < size - have + 64 * 1024**2:
                raise OSError(f"Insufficient local disk space for {name} under {root}.")
            print(f"Fetching {name} from byte {have:,} of {size:,}", flush=True)
            t = perf_counter()
            record["attempts"] += 1
            try:
                _transfer(part, url, size)
            except (OSError, http.client.HTTPException) as exc:
                code = getattr(exc, "code", None)
                if code == 416 and have:
                    part.unlink(missing_ok=True)
                if attempt == 3:
                    status = f"HTTP {code}" if code else type(exc).__name__
                    raise RuntimeError(f"Could not fetch {name} ({status}). Rerun to resume, "
                                       f"or cache {MODEL_FILENAME} and {RELEASE} under {root}.") from None
            finally:
                record["download_seconds"] += perf_counter() - t
        if part.exists() and part.stat().st_size == size:
            if verified(part):
                os.replace(part, path)
                return path, record
            part.unlink()
            if have == 0 or attempt == 3:
                raise ValueError(f"{name} failed SHA-256 verification. Check the download source.")
        if attempt < 3:
            sleep(2**attempt)
    raise RuntimeError(f"Incomplete transfer of {name}. Rerun to resume from {part}.")


def _stage(archive, folder):
    """Recreate the server and adjacent libraries from the verified ZIP each time."""
    with zipfile.ZipFile(archive) as bundle:
        for item in bundle.infolist():
            member = PurePosixPath(item.filename)
            if member.parent != PurePosixPath("build/bin") or item.is_dir():
                continue
            if member.name != "llama-server" and member.suffix != ".so":
                continue
            target = folder / member.name
            with bundle.open(item) as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest, 2**20)
    server = folder / "llama-server"
    if not server.is_file() or _digest(server) != SERVER_SHA256:
        raise ValueError("The extracted llama-server does not match the pinned CPU release.")
    server.chmod(0o700)
    return server


@contextmanager
def session(cache_dir, threads=2):
    """Yield (GGUF path, measured setup metadata) for one serial CPU session."""
    if platform.system() != "Linux" or platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("Experiment C uses the pinned x86-64 Linux CPU build. Select a Colab CPU runtime.")
    if type(threads) is not int or threads < 1:
        raise ValueError("Qwen CPU threads must be a positive integer.")
    import fcntl

    started = perf_counter()
    root = Path(cache_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="iq-llama-", dir=root) as stage:
        with (root / ".assets.lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            release, release_info = _asset(root, RELEASE, RELEASE_URL, RELEASE_BYTES, RELEASE_SHA256)
            t = perf_counter()
            server = _stage(release, Path(stage))
            stage_seconds = perf_counter() - t
            gguf, gguf_info = _asset(root, MODEL_FILENAME, MODEL_URL + "?download=true",
                                     MODEL_BYTES, MODEL_SHA256)
        print("Loading Qwen3-8B Q4_K_M on CPU and warming up the local server.", flush=True)
        with QwenCPUBackend(gguf, llama_server=server, threads=threads, slots=1,
                            startup_timeout=300, request_timeout=600) as model:
            setup = model.provenance()
            setup.update(
                assets=[release_info, gguf_info],
                release_url=RELEASE_URL, model_url=MODEL_URL,
                download_seconds=release_info["download_seconds"] + gguf_info["download_seconds"],
                asset_verification_seconds=(release_info["verification_seconds"]
                                            + gguf_info["verification_seconds"]),
                server_staging_seconds=stage_seconds,
                setup_seconds=perf_counter() - started,
                setup_scope="One CPU session. Setup includes all downloads, checks, extraction, model load and warm-up.",
            )
            yield str(gguf), setup
