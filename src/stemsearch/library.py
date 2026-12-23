"""Library folders: index the user's own sample folders in place, without copying any audio.

Scans run one after another on a background thread, which hands the audio analysis to a
pool of worker processes. Only the scan thread adds folder samples to the index.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context
from pathlib import Path

from .index import MemoryIndex, Sample, new_id, normalize_tags, write_atomic
from .worker import analyse_file, init_worker

MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}
# Folder names that say nothing about the sound, so they are not used as tags.
GENERIC_NAMES = {
    "sample", "samples", "sample pack", "sample packs", "pack", "packs", "audio", "sound", "sounds",
    "library", "libraries", "file", "files", "folder", "misc", "other", "new folder",
    "music", "documents", "downloads", "desktop", "wav", "wavs", "mp3", "flac", "ogg", "aiff", "aif",
}
MAX_TAG_LENGTH = 50
MAX_ERRORS = 50  # failed files listed in the scan status
PUBLISH_SECONDS = 1.0  # how often finished files appear in the library during a scan
SAVE_SECONDS = 10.0  # how often a running scan writes the index to disk


class FolderError(ValueError):
    """The path cannot be used as a library folder."""


class FolderConflict(FolderError):
    """The folder is already in the library."""


@dataclass
class Folder:
    id: str
    path: str


def path_key(path: str) -> str:
    """Key for comparing paths (case-insensitive on Windows)."""
    return os.path.normcase(path)


def is_inside(path: str, folder: str) -> bool:
    return path_key(path).startswith(path_key(folder).rstrip(os.sep) + os.sep)


def subfolder(root: str, path: str) -> str:
    """Where a file lives, starting at the library folder's own name: "Packs/Drums/Kicks"."""
    # Plain slicing: every sample path starts with its root, and this runs for each listed sample.
    root = root.rstrip(os.sep)
    rest = os.path.dirname(path)[len(root):].strip(os.sep)
    parts = [os.path.basename(root) or root, *rest.split(os.sep)]
    return "/".join(p for p in parts if p)


def auto_tags(location: str) -> list[str]:
    """Tags from folder names: "Packs/Drums/Kicks" gives ["drums", "kicks"]."""
    names = [n.strip().lower() for part in location.split("/") for n in part.split(",")]
    return normalize_tags(
        n[:MAX_TAG_LENGTH] for n in names
        if n.replace("_", " ").replace("-", " ") not in GENERIC_NAMES and not n.endswith(":")
    )


def worker_count() -> int:
    raw = os.environ.get("STEMSEARCH_WORKERS")
    if raw is None:
        return min(8, max(1, (os.cpu_count() or 2) - 1))  # each worker needs a few hundred MB
    if not raw.isdigit() or not 1 <= int(raw) <= 61:  # 61 is the Windows limit
        raise ValueError(f"STEMSEARCH_WORKERS must be a whole number from 1 to 61, got {raw!r}")
    return int(raw)


def make_pool(workers: int):
    # "spawn" everywhere: forking a process that has running threads is unsafe.
    return ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init_worker)


class Library:
    def __init__(self, data: Path, index: MemoryIndex, exclude: Path):
        self._file = data / "folders.json"
        self._index = index
        self._exclude = os.path.abspath(exclude)  # where uploads are stored
        self._workers = worker_count()
        self._lock = threading.RLock()  # guards everything below
        self._folders: dict[str, Folder] = {}
        self._queue: deque[str] = deque()
        self._scanning: str | None = None  # id of the folder being scanned
        self._thread: threading.Thread | None = None
        self._stop = False
        self._status = self._new_status()
        if self._file.exists():
            for d in json.loads(self._file.read_text(encoding="utf-8")):
                self._folders[d["id"]] = Folder(**d)

    # ---------- folders ----------

    def add(self, raw_path: str) -> Folder:
        """Add a folder and start scanning it."""
        text = raw_path.strip().strip('"').strip()  # Windows "Copy as path" adds quotes
        path = os.path.expanduser(text)
        if not os.path.isabs(path):
            raise FolderError("enter the folder's full path")
        path = os.path.abspath(path)
        if not os.path.isdir(path):
            raise FolderError(f"folder not found: {path}")
        if path_key(path) == path_key(self._exclude):
            raise FolderError("this is where StemSearch stores uploads, which are already in your library")
        with self._lock:
            for f in self._folders.values():
                if path_key(f.path) == path_key(path):
                    raise FolderConflict("this folder is already in your library")
                if is_inside(path, f.path):
                    raise FolderConflict(f"already covered by {f.path}")
            folder = Folder(new_id(), path)
            for inner in [f for f in self._folders.values() if is_inside(f.path, path)]:
                self._absorb(inner, folder)
            self._folders[folder.id] = folder
            self._save()
            self._enqueue(folder.id)
        return folder

    def _absorb(self, inner: Folder, outer: Folder) -> None:
        """Move the samples of a folder into a newly added parent, keeping ids and edited tags."""
        extra = auto_tags(subfolder(outer.path, inner.path))
        self._index.update_many([
            replace(s, folder_id=outer.id, tags=normalize_tags([*extra, *s.tags]))
            for s in self._index.filter() if s.folder_id == inner.id
        ])
        del self._folders[inner.id]

    def remove(self, folder_id: str) -> bool:
        """Forget a folder and its samples. The files on disk are not touched."""
        with self._lock:
            if self._folders.pop(folder_id, None) is None:
                return False
            self._save()
            self._index.remove_many([s.id for s in self._index.filter() if s.folder_id == folder_id])
        return True

    def rescan(self, folder_id: str) -> Folder | None:
        with self._lock:
            folder = self._folders.get(folder_id)
            if folder:
                self._enqueue(folder_id)
        return folder

    def get(self, folder_id: str) -> Folder | None:
        return self._folders.get(folder_id)

    def describe(self) -> list[dict]:
        counts = self._index.folder_counts()
        with self._lock:
            folders = list(self._folders.values())
            busy = {self._scanning, *self._queue}
        return [{**asdict(f), "samples": counts[f.id], "scanning": f.id in busy,
                 "available": os.path.isdir(f.path)} for f in folders]

    def _save(self) -> None:
        write_atomic(self._file, json.dumps([asdict(f) for f in self._folders.values()]).encode())

    # ---------- scanning ----------

    @staticmethod
    def _new_status() -> dict:
        return {"scanning": False, "folder_id": None, "current_file": None,
                "found": 0, "done": 0, "skipped": 0, "failed": 0, "removed": 0, "errors": []}

    def status(self) -> dict:
        with self._lock:
            return {**self._status, "errors": list(self._status["errors"])}

    def close(self) -> None:
        """Stop scanning, keeping what has been analysed so far."""
        with self._lock:
            self._stop = True
            thread = self._thread
        if thread:
            thread.join(timeout=30)

    def _enqueue(self, folder_id: str) -> None:
        if folder_id not in self._queue:
            self._queue.append(folder_id)
        if self._thread is None:
            self._status = {**self._new_status(), "scanning": True}
            self._thread = threading.Thread(target=self._run, name="stemsearch-scan", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                if self._stop or not self._queue:
                    self._scanning = self._thread = None
                    self._status.update(scanning=False, folder_id=None, current_file=None)
                    return
                folder = self._folders.get(self._queue.popleft())
                if folder is None:
                    continue
                self._scanning = folder.id
                self._status["folder_id"] = folder.id
            try:
                self._scan(folder)
            except Exception as exc:  # one bad folder must not stop the queue
                self._error(folder.path, exc)

    def _count(self, **amounts: int) -> None:
        with self._lock:
            for name, n in amounts.items():
                self._status[name] += n

    def _error(self, path: str, exc) -> None:
        with self._lock:
            if len(self._status["errors"]) < MAX_ERRORS:
                self._status["errors"].append({"path": path, "error": str(exc) or type(exc).__name__})

    def _cancelled(self, folder: Folder) -> bool:
        return self._stop or folder.id not in self._folders

    def _scan(self, folder: Folder) -> None:
        if not os.path.isdir(folder.path):  # e.g. an unplugged drive: keep its samples
            raise FileNotFoundError("folder not found")
        known = {path_key(s.path): s for s in self._index.filter() if s.path}
        seen: set[str] = set()
        unreadable: list[str] = []
        todo: list[tuple[str, os.stat_result]] = []

        def on_error(exc: OSError) -> None:
            unreadable.append(exc.filename)
            self._error(exc.filename, exc)

        for directory, subdirs, names in os.walk(folder.path, onerror=on_error):
            if self._cancelled(folder):
                return
            subdirs[:] = sorted(d for d in subdirs
                                if path_key(os.path.join(directory, d)) != path_key(self._exclude))
            for name in sorted(names):
                # "._kick.wav" files are macOS metadata, not audio
                if os.path.splitext(name)[1].lower() not in MEDIA_TYPES or name.startswith("._"):
                    continue
                path = os.path.join(directory, name)
                seen.add(path_key(path))
                self._count(found=1)
                try:
                    st = os.stat(path)
                except OSError as exc:
                    self._count(failed=1)
                    self._error(path, exc)
                    continue
                old = known.get(path_key(path))
                if old and (old.size, old.mtime_ns) == (st.st_size, st.st_mtime_ns):
                    self._count(done=1, skipped=1)
                else:
                    todo.append((path, st))

        gone = [s.id for key, s in known.items() if s.folder_id == folder.id and key not in seen
                and not any(is_inside(s.path, d) for d in unreadable)]
        with self._lock:
            if self._cancelled(folder):
                return
            self._count(removed=self._index.remove_many(gone))
        if todo:
            self._analyse(folder, todo, known)

    def _analyse(self, folder: Folder, todo, known: dict[str, Sample]) -> None:
        stats = dict(todo)
        ready: list[tuple[Sample, object]] = []
        published = saved = time.monotonic()

        def publish() -> None:
            with self._lock:  # so a folder removed meanwhile does not get its samples back
                if folder.id not in self._folders:
                    return
                items = []
                for sample, vector in ready:
                    current = self._index.get(sample.id)  # tags may have been edited since
                    items.append((replace(sample, tags=current.tags) if current else sample, vector))
                self._index.put_many(items, save=False)
                self._status["done"] += len(items)
            ready.clear()

        try:
            for path, result in self._results(folder, [p for p, _ in todo]):
                if isinstance(result, BaseException):
                    self._count(failed=1)
                    self._error(path, result)
                else:
                    old, st = known.get(path_key(path)), stats[path]
                    tags = old.tags if old else auto_tags(subfolder(folder.path, path))
                    ready.append((Sample(
                        old.id if old else new_id(), os.path.basename(path), result.duration, result.bpm,
                        result.key, tags, path, folder.id, st.st_size, st.st_mtime_ns), result.vector))
                now = time.monotonic()
                if now - published >= PUBLISH_SECONDS:
                    publish()
                    published = now
                if now - saved >= SAVE_SECONDS:
                    self._index.save()
                    saved = time.monotonic()
        finally:
            publish()
            self._index.save()

    def _results(self, folder: Folder, paths: list[str]):
        """Analyse files in parallel, yielding (path, Analysis or exception) as each finishes."""
        workers = min(self._workers, len(paths))
        waiting = deque(paths)
        running: dict = {}  # future -> path, oldest first
        pool = make_pool(workers)
        try:
            while waiting or running:
                if self._cancelled(folder):
                    return
                broken: list[str] = []
                pool_died = False
                try:
                    while waiting and len(running) < workers * 2:
                        running[pool.submit(analyse_file, waiting[0])] = waiting[0]
                        waiting.popleft()
                except BrokenProcessPool:
                    pool_died = True
                with self._lock:
                    self._status["current_file"] = next(iter(running.values()), None)
                finished, _ = wait(running, timeout=0.5, return_when=FIRST_COMPLETED)
                for future in finished:
                    path, exc = running.pop(future), future.exception()
                    if isinstance(exc, BrokenProcessPool):
                        broken.append(path)
                    else:
                        yield path, exc or future.result()
                if broken or pool_died:
                    # A file crashed its worker process, which takes the whole pool down.
                    # Retry the files that were in progress one by one to find out which.
                    broken += running.values()
                    running.clear()
                    pool.shutdown(wait=False, cancel_futures=True)
                    yield from self._one_by_one(folder, broken)
                    pool = make_pool(workers)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)

    def _one_by_one(self, folder: Folder, paths: list[str]):
        crashes = 0
        pool = make_pool(1)
        try:
            for path in paths:
                if self._cancelled(folder):
                    return
                with self._lock:
                    self._status["current_file"] = path
                future = pool.submit(analyse_file, path)
                exc = future.exception()
                if isinstance(exc, BrokenProcessPool):
                    crashes += 1
                    pool.shutdown(wait=False)
                    pool = make_pool(1)
                    exc = RuntimeError("the audio reader crashed on this file")
                yield path, exc or future.result()
        finally:
            pool.shutdown(wait=False)
        if crashes == len(paths) > 1:  # not the files' fault, so don't grind through the rest
            raise RuntimeError("analysis processes keep crashing; scan stopped")
