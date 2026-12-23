"""Stores sample metadata and fingerprints, and answers nearest-neighbour queries.

MemoryIndex keeps everything in NumPy arrays and saves to disk as .npz + JSON.
It is fine up to tens of thousands of samples; a PostgreSQL + pgvector backend
with the same interface is on the roadmap.
"""

from __future__ import annotations

import json
import threading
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


class MemoryIndex:
    def __init__(self, dim: int, path: Path | None = None):
        self.dim = dim
        self.path = path
        self._lock = threading.Lock()
        self._samples: list[Sample] = []
        self._vectors = np.empty((0, dim), dtype=np.float32)
        if path and (path / "index.npz").exists():
            self._load()

    def __len__(self) -> int:
        return len(self._samples)

    def add(self, filename: str, duration: float, bpm, key, vector: np.ndarray, tags=None) -> Sample:
        if vector.shape != (self.dim,):
            raise ValueError(f"expected vector of shape ({self.dim},), got {vector.shape}")
        sample = Sample(uuid.uuid4().hex[:12], filename, duration, bpm, key, normalize_tags(tags))
        with self._lock:
            self._samples.append(sample)
            self._vectors = np.vstack([self._vectors, vector.astype(np.float32)])
            self._save()
        return sample

    def remove(self, sample_id: str) -> bool:
        """Delete a sample and its fingerprint. Returns False if the id is unknown."""
        with self._lock:
            for i, s in enumerate(self._samples):
                if s.id == sample_id:
                    del self._samples[i]
                    self._vectors = np.delete(self._vectors, i, axis=0)
                    self._save()
                    return True
        return False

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
        for i, s in enumerate(self._samples):
            if s.id == sample_id:
                return self._vectors[i]
        return None

    def filter(self, bpm_min=None, bpm_max=None, key=None, tag=None) -> list[Sample]:
        return [s for s in self._samples if self._matches(s, bpm_min, bpm_max, key, tag)]

    def nearest(self, query: np.ndarray, k: int = 10, exclude: str | None = None, **filters):
        if not self._samples:
            return []
        sims = self._vectors @ query.astype(np.float32)  # vectors are unit length: dot = cosine
        order = np.argsort(-sims)
        results = []
        for i in order:
            s = self._samples[i]
            if s.id == exclude or not self._matches(s, **filters):
                continue
            results.append((s, float(sims[i])))
            if len(results) == k:
                break
        return results

    @staticmethod
    def _matches(s: Sample, bpm_min=None, bpm_max=None, key=None, tag=None) -> bool:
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
        np.savez(self.path / "index.npz", vectors=self._vectors)
        (self.path / "samples.json").write_text(json.dumps([asdict(s) for s in self._samples]))

    def _load(self) -> None:
        self._vectors = np.load(self.path / "index.npz")["vectors"]
        self._samples = [Sample(**d) for d in json.loads((self.path / "samples.json").read_text())]
