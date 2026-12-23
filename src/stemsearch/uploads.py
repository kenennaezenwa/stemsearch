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


def name_key(filename: str) -> str:
    """Names count as the same when they only differ in extension or upper/lower case."""
    return os.path.splitext(filename)[0].strip().casefold()


def suggest_name(filename: str, taken: set[str]) -> str:
    """A free name without extension: "lagos 1.mp3" gives "lagos 1 (2)"."""
    stem = re.sub(r" \(\d+\)$", "", os.path.splitext(filename)[0].strip())
    n = 2
    while f"{stem} ({n})".casefold() in taken:
        n += 1
    return f"{stem} ({n})"


def renamed(filename: str, new_name: str | None) -> str:
    """Give a file a new name but keep its extension."""
    ext = os.path.splitext(filename)[1]
    new_name = (new_name or "").strip()
    if new_name.lower().endswith(ext.lower()):
        new_name = new_name[: len(new_name) - len(ext)].strip()
    return safe_name(new_name + ext) if new_name else safe_name(filename)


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

    def duplicates(self, filename: str) -> list[Sample]:
        """Uploads with the same name, newest first."""
        key = name_key(filename)
        return [s for s in reversed(self._index.filter(area="uploads")) if name_key(s.filename) == key]

    def taken_names(self) -> set[str]:
        return {name_key(s.filename) for s in self._index.filter(area="uploads")}

    def add(self, file: Path, filename: str, analysis, tags, save: bool = True, **origin) -> Sample:
        """Take over an analysed file as a new upload. `file` is moved, not copied."""
        s = Sample(new_id(), safe_name(filename), analysis.duration, analysis.bpm, analysis.key,
                   normalize_tags(tags), added=now(), **origin)
        self.path(s).parent.mkdir()
        shutil.move(file, self.path(s))
        self._index.put_many([(s, analysis.vector)], save=save)
        return s

    def replace(self, old: Sample, file: Path, filename: str, analysis, tags, **origin) -> Sample:
        """Swap an upload's file for another. It keeps its id, and its tags unless new ones are given."""
        s = Sample(old.id, safe_name(filename), analysis.duration, analysis.bpm, analysis.key,
                   normalize_tags(tags) or old.tags, added=now(), **origin)
        new, previous = self.path(s), self.path(old)
        new.parent.mkdir(exist_ok=True)
        # Set the old file aside first: if it is in use this fails before anything has changed.
        aside = previous.with_name(f"{new_id()}.replaced")
        if previous.exists():
            _patiently(lambda: previous.rename(aside))
        try:
            shutil.move(file, new)
        except OSError:
            if aside.exists():
                aside.rename(previous)
            raise
        self._index.put_many([(s, analysis.vector)])
        aside.unlink(missing_ok=True)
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
