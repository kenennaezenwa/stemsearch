"""The Linked Folder: index one of the user's own folders in place, without copying any audio.

Nothing here ever writes to the linked folder or to the uploads.

Scans run one after another on a background thread, which hands the audio analysis to a
pool of worker processes. Only the scan thread adds linked samples to the index.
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
    """The path cannot be linked."""


class AlreadyLinked(FolderError):
    """Another folder is linked, and the caller did not ask to replace it."""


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
    """Where a file lives, starting at the linked folder's own name: "Packs/Drums/Kicks"."""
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


class TagMemory:
    """Tags the user edited on linked files, by path, so they survive unlinking and linking again."""

    def __init__(self, file: Path):
        self._file = file
        self._lock = threading.Lock()
        self._tags: dict[str, list[str]] = {}
        if file.exists():
            self._tags = json.loads(file.read_text(encoding="utf-8"))

    def get(self, path: str) -> list[str] | None:
        return self._tags.get(path_key(path))

    def remember(self, tags_by_path: dict[str, list[str]]) -> None:
        with self._lock:
            self._tags.update({path_key(p): list(t) for p, t in tags_by_path.items()})
            write_atomic(self._file, json.dumps(self._tags).encode())


class LinkedFolder:
    def __init__(self, data: Path, index: MemoryIndex, uploads: Path, in_collection=lambda sample_id: False):
        self._file = data / "linked_folder.json"
        self._index = index
        self._uploads = os.path.abspath(uploads)
        self._in_collection = in_collection  # tells which samples must be kept when they leave the folder
        self._workers = worker_count()
        self.tag_memory = TagMemory(data / "linked_tags.json")
        self._lock = threading.RLock()  # guards everything below
        self._folder: Folder | None = None
        self._requested = False  # a scan is waiting to start
        self._thread: threading.Thread | None = None
        self._stop = False
        self._status = self._new_status()
        if self._file.exists():
            saved = json.loads(self._file.read_text(encoding="utf-8"))
            self._folder = Folder(**saved) if saved else None
        # Left over if the app stopped halfway through replacing the folder.
        current = self._folder.id if self._folder else None
        self.drop([s for s in index.filter(area="linked") if s.folder_id != current])

    # ---------- the folder ----------

    @property
    def folder(self) -> Folder | None:
        return self._folder

    def link(self, raw_path: str, replace_current: bool = False) -> Folder:
        """Link a folder and start scanning it. Only one folder is linked at a time."""
        path = self._check(raw_path)
        with self._lock:
            old = self._folder
            if old and path_key(old.path) == path_key(path):
                raise FolderError("this folder is already linked; use Rescan to pick up changes")
            if old and not replace_current:
                raise AlreadyLinked(f"{old.path} is linked already")
            folder = Folder(new_id(), path)
            self._folder = folder
            self._save()
            self.drop([s for s in self._index.filter(area="linked") if s.folder_id != folder.id], old)
            self._request_scan()
        return folder

    def _check(self, raw_path: str) -> str:
        text = raw_path.strip().strip('"').strip()  # Windows "Copy as path" adds quotes
        path = os.path.expanduser(text)
        if not os.path.isabs(path):
            raise FolderError("enter the folder's full path")
        path = os.path.abspath(path)
        if not os.path.isdir(path):
            raise FolderError(f"folder not found: {path}")
        real, uploads = os.path.realpath(path), os.path.realpath(self._uploads)
        if path_key(real) == path_key(uploads) or is_inside(real, uploads) or is_inside(uploads, real):
            raise FolderError("this folder overlaps with StemSearch's own uploads folder; choose another one")
        return path

    def unlink(self) -> bool:
        """Forget the folder and its samples. The files on disk are not touched."""
        with self._lock:
            if self._folder is None:
                return False
            old, self._folder = self._folder, None
            self._requested = False
            self._save()
            self.drop(self._index.filter(area="linked"), old)
            if self._thread is None:
                self._status = self._new_status()
        return True

    def drop(self, samples: list[Sample], folder: Folder | None = None) -> int:
        """Take samples out of the linked folder. Those in a collection are kept there, detached."""
        folder = folder or self._folder
        kept = {s.id: subfolder(folder.path if folder else os.path.dirname(s.path), s.path)
                for s in samples if self._in_collection(s.id)}
        self._index.detach(kept)
        self._index.remove_many([s.id for s in samples if s.id not in kept])
        return len(samples)

    def rescan(self) -> bool:
        with self._lock:
            if self._folder is None:
                return False
            self._request_scan()
        return True

    def describe(self) -> dict | None:
        with self._lock:
            folder, scanning = self._folder, self._thread is not None
        if folder is None:
            return None
        samples = self._index.filter(area="linked")
        return {**asdict(folder), "samples": len(samples), "bytes": sum(s.size or 0 for s in samples),
                "scanning": scanning, "available": os.path.isdir(folder.path)}

    def _save(self) -> None:
        write_atomic(self._file, json.dumps(asdict(self._folder) if self._folder else None).encode())

    # ---------- scanning ----------

    @staticmethod
    def _new_status() -> dict:
        return {"scanning": False, "current_file": None,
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

    def _request_scan(self) -> None:
        self._requested = True
        if self._thread is None:
            self._status = {**self._new_status(), "scanning": True}
            self._thread = threading.Thread(target=self._run, name="stemsearch-scan", daemon=True)
            self._thread.start()

    def _run(self) -> None:
        while True:
            with self._lock:
                folder = self._folder
                if self._stop or not self._requested or folder is None:
                    self._thread = None
                    self._status = self._new_status() if folder is None else {
                        **self._status, "scanning": False, "current_file": None}
                    return
                self._requested = False
                self._status = {**self._new_status(), "scanning": True}
            try:
                self._scan(folder)
            except Exception as exc:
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
        return self._stop or self._folder is not folder

    def _scan(self, folder: Folder) -> None:
        if not os.path.isdir(folder.path):  # e.g. an unplugged drive: keep its samples
            raise FileNotFoundError("folder not found")
        known = {path_key(s.path): s for s in self._index.filter(area=("linked", "detached"))}
        returning: list[str] = []  # detached songs whose file is in this folder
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
                                if path_key(os.path.join(directory, d)) != path_key(self._uploads))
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
                    if old.area == "detached":
                        returning.append(old.id)
                else:
                    todo.append((path, st))

        gone = [s for key, s in known.items() if s.folder_id == folder.id and key not in seen
                and not any(is_inside(s.path, d) for d in unreadable)]
        with self._lock:
            if self._cancelled(folder):
                return
            self._count(removed=self.drop(gone, folder))
            self._index.attach(returning, folder.id)
        if todo:
            self._analyse(folder, todo, known)

    def _analyse(self, folder: Folder, todo, known: dict[str, Sample]) -> None:
        stats = dict(todo)
        ready: list[tuple[Sample, object]] = []
        published = saved = time.monotonic()

        def publish() -> None:
            with self._lock:  # so a folder unlinked meanwhile does not get its samples back
                if self._folder is not folder:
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
                    remembered = self.tag_memory.get(path)
                    tags = (old.tags if old else remembered if remembered is not None
                            else auto_tags(subfolder(folder.path, path)))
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
