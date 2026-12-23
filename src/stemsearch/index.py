"""Stores sample metadata and fingerprints, and answers nearest-neighbour queries.

MemoryIndex keeps everything in NumPy arrays and saves to disk as .npz + JSON.
It is fine up to tens of thousands of samples; a PostgreSQL + pgvector backend
with the same interface is on the roadmap.
"""

from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


def normalize_tags(tags) -> list[str]:
    """Lowercase and trim each tag, drop empty ones and duplicates, keep first-seen order."""
    seen: dict[str, None] = {}
    for t in tags or []:
        t = t.strip().lower()
        if t:
            seen.setdefault(t, None)
    return list(seen)


@dataclass
class Sample:
    id: str
    filename: str
    duration: float
    bpm: float | None
    key: str | None
    tags: list[str]
    # Set only for files indexed in place from the linked folder (uploads leave them empty).
    # A song that left the linked folder but is still in a collection keeps its path and
    # analysis, without a folder_id: it is "detached" until its folder is linked again.
    path: str | None = None
    folder_id: str | None = None
    size: int | None = None
    mtime_ns: int | None = None
    # Set only for uploads: when the file was added (ISO 8601, UTC).
    added: str | None = None
    # The subfolder a song came from: for uploads copied from the linked folder, and detached songs.
    # source_path is the file an upload was copied from.
    source: str | None = None
    source_path: str | None = None

    @property
    def area(self) -> str:
        if self.folder_id:
            return "linked"
        return "detached" if self.path else "uploads"


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def write_atomic(path: Path, data: bytes) -> None:
    """Write to a temporary file and swap it in, so a crash never leaves half a file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(data)
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:  # Windows: a virus scanner may briefly hold the file open
            if attempt == 9:
                raise
            time.sleep(0.05)


class MemoryIndex:
    def __init__(self, dim: int, path: Path | None = None):
        self.dim = dim
        self.path = path
        self._lock = threading.Lock()
        self.on_removed = None  # called with the ids of samples that were removed, for any reason
        # Samples and their fingerprints, row for row. Writers build a new pair and swap it in,
        # so readers always see a matching pair without locking, even while a scan is running.
        self._data: tuple[list[Sample], np.ndarray] = ([], np.empty((0, dim), dtype=np.float32))
        if path and (path / "index.npz").exists():
            self._load()

    @property
    def _samples(self) -> list[Sample]:
        return self._data[0]

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, filename: str, duration: float, bpm, key, vector: np.ndarray, tags=None) -> Sample:
        sample = Sample(new_id(), filename, duration, bpm, key, normalize_tags(tags))
        self.put_many([(sample, vector)])
        return sample

    def put_many(self, items: list[tuple[Sample, np.ndarray]], save: bool = True) -> None:
        """Insert samples, replacing any that have the same id. save=False defers writing to disk."""
        for _, vector in items:
            if vector.shape != (self.dim,):
                raise ValueError(f"expected vector of shape ({self.dim},), got {vector.shape}")
        if not items:
            return
        with self._lock:
            samples, vectors = list(self._data[0]), self._data[1].copy()
            rows = {s.id: i for i, s in enumerate(samples)}
            new_vectors = []
            for sample, vector in items:
                i = rows.get(sample.id)
                if i is None:
                    samples.append(sample)
                    new_vectors.append(vector.astype(np.float32))
                else:
                    samples[i], vectors[i] = sample, vector
            if new_vectors:
                vectors = np.vstack([vectors, *new_vectors])
            self._data = (samples, vectors)
            if save:
                self._save()

    def remove(self, sample_id: str) -> bool:
        """Delete a sample and its fingerprint. Returns False if the id is unknown."""
        return self.remove_many([sample_id]) == 1

    def remove_many(self, sample_ids) -> int:
        """Delete samples and their fingerprints. Returns how many were removed."""
        ids = set(sample_ids)
        with self._lock:
            samples, vectors = self._data
            keep = [i for i, s in enumerate(samples) if s.id not in ids]
            removed = len(samples) - len(keep)
            if removed:
                self._data = ([samples[i] for i in keep], vectors[keep])
                self._save()
        if removed and self.on_removed:
            self.on_removed(ids)
        return removed

    def save(self) -> None:
        with self._lock:
            self._save()

    def area_counts(self) -> Counter:
        """How many samples are in each area: "uploads", "linked" and "detached"."""
        return Counter(s.area for s in self._samples)

    def detach(self, locations: dict[str, str]) -> None:
        """Keep these linked samples (id -> subfolder) without their folder."""
        self._update({i: {"folder_id": None, "source": where} for i, where in locations.items()})

    def attach(self, sample_ids, folder_id: str) -> None:
        """Make detached samples part of the linked folder again."""
        self._update({i: {"folder_id": folder_id, "source": None} for i in sample_ids})

    def _update(self, changes: dict[str, dict]) -> None:
        if not changes:
            return
        with self._lock:
            for s in self._samples:
                for name, value in changes.get(s.id, {}).items():
                    setattr(s, name, value)
            self._save()

    def set_tags(self, sample_id: str, tags) -> Sample | None:
        """Replace a sample's tags (normalised). Returns None if the id is unknown."""
        with self._lock:
            s = self.get(sample_id)
            if s is not None:
                s.tags = normalize_tags(tags)
                self._save()
        return s

    def tag_counts(self) -> list[tuple[str, int]]:
        """Every tag in the library with how many samples carry it, sorted alphabetically."""
        counts = Counter(t for s in self._samples for t in s.tags)
        return sorted(counts.items())

    def get(self, sample_id: str) -> Sample | None:
        return next((s for s in self._samples if s.id == sample_id), None)

    def vector(self, sample_id: str) -> np.ndarray | None:
        samples, vectors = self._data
        for i, s in enumerate(samples):
            if s.id == sample_id:
                return vectors[i]
        return None

    def filter(self, bpm_min=None, bpm_max=None, key=None, tag=None, area=None, ids=None) -> list[Sample]:
        return [s for s in self._samples if self._matches(s, bpm_min, bpm_max, key, tag, area, ids)]

    def nearest(self, query: np.ndarray, k: int = 10, exclude: str | None = None, **filters):
        samples, vectors = self._data
        if not samples:
            return []
        sims = vectors @ query.astype(np.float32)  # vectors are unit length: dot = cosine
        order = np.argsort(-sims)
        results = []
        for i in order:
            s = samples[i]
            if s.id == exclude or not self._matches(s, **filters):
                continue
            results.append((s, float(sims[i])))
            if len(results) == k:
                break
        return results

    @staticmethod
    def _matches(s: Sample, bpm_min=None, bpm_max=None, key=None, tag=None, area=None, ids=None) -> bool:
        if ids is not None and s.id not in ids:
            return False
        if area is not None and s.area not in ((area,) if isinstance(area, str) else area):
            return False
        if bpm_min is not None and (s.bpm is None or s.bpm < bpm_min):
            return False
        if bpm_max is not None and (s.bpm is None or s.bpm > bpm_max):
            return False
        if key is not None and s.key != key:
            return False
        if tag is not None and tag not in s.tags:
            return False
        return True

    def _save(self) -> None:
        if not self.path:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        samples, vectors = self._data
        buf = io.BytesIO()
        np.savez(buf, vectors=vectors, ids=np.array([s.id for s in samples], dtype="U32"))
        write_atomic(self.path / "index.npz", buf.getvalue())
        write_atomic(self.path / "samples.json", json.dumps([asdict(s) for s in samples]).encode())

    def _load(self) -> None:
        with np.load(self.path / "index.npz") as f:
            vectors = f["vectors"]
            ids = f["ids"].tolist() if "ids" in f else None
        samples = [Sample(**d) for d in json.loads((self.path / "samples.json").read_text())]
        if ids is not None and ids != [s.id for s in samples]:
            # Stopped between writing the two files: keep the samples that are in both.
            rows = {id_: i for i, id_ in enumerate(ids)}
            samples = [s for s in samples if s.id in rows]
            vectors = vectors[[rows[s.id] for s in samples]]
        self._data = (samples, vectors)
