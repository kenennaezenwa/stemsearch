"""My Uploads: files copied into StemSearch's own folder, one subfolder per sample.

uploads/<sample id>/<original name>: files with the same name never overwrite each other,
and "Show in folder" still shows the real name.
"""

from __future__ import annotations

import os
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from .index import MemoryIndex, Sample, new_id, normalize_tags

_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}


class FileInUse(OSError):
    """Another program (or a playing browser tab) has the file open."""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_name(name: str) -> str:
    """A file name that works on Windows, macOS and Linux, as close to the original as possible."""
    name = re.split(r"[/\\]", name)[-1]
    name = re.sub(r'[<>:"|?*\x00-\x1f]', "_", name).strip()
    stem, ext = os.path.splitext(name)
    stem = stem[:150].rstrip(". ") or "untitled"
    if stem.split(".")[0].lower() in _RESERVED:
        stem = f"_{stem}"
    return stem + ext


def _patiently(action) -> None:
    """Windows refuses to change a file that is open, for example one that was just playing."""
    for attempt in range(10):
        try:
            return action()
        except PermissionError as exc:
            if attempt == 9:
                raise FileInUse("the file is in use; stop playing it and try again") from exc
            time.sleep(0.1)


class Uploads:
    def __init__(self, directory: Path, index: MemoryIndex):
        self.directory = directory.absolute()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._index = index

    def path(self, s: Sample) -> Path:
        return self.directory / s.id / s.filename

    def add(self, file: Path, filename: str, analysis, tags) -> Sample:
        """Take over an analysed file as a new upload. `file` is moved, not copied."""
        s = Sample(new_id(), safe_name(filename), analysis.duration, analysis.bpm, analysis.key,
                   normalize_tags(tags), added=now())
        self.path(s).parent.mkdir()
        shutil.move(file, self.path(s))
        self._index.put_many([(s, analysis.vector)])
        return s

    def delete(self, s: Sample) -> None:
        """Delete an upload and its file."""
        path = self.path(s)
        _patiently(lambda: path.unlink(missing_ok=True))
        self._index.remove(s.id)
        try:
            path.parent.rmdir()
        except OSError:
            pass  # already gone, or the user put something else in there
