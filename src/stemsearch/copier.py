"""Copy songs from the Linked Folder into My Uploads. The originals are only ever read."""

from __future__ import annotations

import os
import shutil
import threading
import time
from pathlib import Path

from .analysis import Analysis
from .index import MemoryIndex, Sample, new_id
from .linked import MAX_ERRORS, LinkedFolder, path_key, subfolder
from .uploads import Uploads, name_key

SAVE_SECONDS = 5.0


class CopyError(ValueError):
    """The copy cannot be made."""


class Copier:
    def __init__(self, index: MemoryIndex, uploads: Uploads, linked: LinkedFolder, tmp_dir: Path):
        self._index = index
        self._uploads = uploads
        self._linked = linked
        self._tmp = tmp_dir
        self._lock = threading.Lock()  # guards the status
        self._thread: threading.Thread | None = None
        self._stop = False
        self._status = self._new_status()

    def copy(self, s: Sample, filename: str, replace: Sample | None = None, save: bool = True) -> Sample:
        """Copy one linked song. Its analysis and tags are reused."""
        folder, vector = self._linked.folder, self._index.vector(s.id)
        if folder is None or s.folder_id != folder.id or vector is None:
            raise CopyError("this song is no longer in the linked folder")
        try:
            st = os.stat(s.path)
        except OSError as exc:
            raise CopyError("the file was not found; rescan the linked folder") from exc
        if (st.st_size, st.st_mtime_ns) != (s.size, s.mtime_ns):
            raise CopyError("the file has changed; rescan the linked folder first")
        tmp = self._tmp / f"{new_id()}.copy"
        try:
            shutil.copyfile(s.path, tmp)
            analysis = Analysis(s.duration, s.bpm, s.key, vector)
            origin = {"source": subfolder(folder.path, s.path), "source_path": s.path}
            if replace:
                return self._uploads.replace(replace, tmp, filename, analysis, s.tags, **origin)
            return self._uploads.add(tmp, filename, analysis, s.tags, save=save, **origin)
        finally:
            tmp.unlink(missing_ok=True)

    # ---------- many at once, in the background ----------

    @staticmethod
    def _new_status() -> dict:
        return {"copying": False, "current_file": None, "total": 0, "done": 0, "failed": 0,
                "duplicate_ids": [], "errors": []}

    def status(self) -> dict:
        with self._lock:
            return {**self._status, "errors": list(self._status["errors"]),
                    "duplicate_ids": list(self._status["duplicate_ids"])}

    def start(self, ids: list[str] | None, allow_duplicates: bool) -> None:
        """Copy these linked songs, or all of them. Duplicate names are set aside unless allowed."""
        samples = self._index.filter(area="linked", ids=None if ids is None else set(ids))
        samples.sort(key=lambda s: path_key(s.path))  # so it is predictable which of two same names comes first
        needed = sum(s.size or 0 for s in samples)
        if needed > shutil.disk_usage(self._uploads.directory).free:
            raise CopyError(f"not enough free disk space: {needed / 1e9:.1f} GB needed")
        with self._lock:
            if self._thread is not None:
                raise CopyError("songs are being copied already; wait until that is done")
            self._status = {**self._new_status(), "copying": True, "total": len(samples)}
            self._thread = threading.Thread(
                target=self._run, args=(samples, allow_duplicates), name="stemsearch-copy", daemon=True)
            self._thread.start()

    def close(self) -> None:
        self._stop = True
        if thread := self._thread:
            thread.join(timeout=30)

    def _run(self, samples: list[Sample], allow_duplicates: bool) -> None:
        taken = self._uploads.taken_names()
        saved = time.monotonic()
        try:
            for s in samples:
                if self._stop:
                    break
                with self._lock:
                    self._status["current_file"] = s.path
                    if name_key(s.filename) in taken and not allow_duplicates:
                        self._status["duplicate_ids"].append(s.id)
                        continue
                try:
                    current = self._index.get(s.id)  # tags may have been edited meanwhile
                    self.copy(current or s, s.filename, save=False)
                except Exception as exc:  # one bad file must not stop the rest
                    with self._lock:
                        self._status["failed"] += 1
                        if len(self._status["errors"]) < MAX_ERRORS:
                            self._status["errors"].append({"path": s.path, "error": str(exc) or type(exc).__name__})
                else:
                    taken.add(name_key(s.filename))
                    with self._lock:
                        self._status["done"] += 1
                if time.monotonic() - saved > SAVE_SECONDS:
                    self._index.save()
                    saved = time.monotonic()
        finally:
            try:
                self._index.save()
            finally:
                with self._lock:
                    self._status.update(copying=False, current_file=None)
                    self._thread = None
