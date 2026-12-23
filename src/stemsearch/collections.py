"""Named collections of samples from both areas. No file is ever touched.

A collection lists sample ids. The records behind them (path, analysis, tags) live in the index, which
keeps a linked song's record for as long as a collection uses it, even when its folder is not linked.
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .index import new_id, write_atomic


class NameTaken(ValueError):
    """Another collection has this name."""


@dataclass
class Collection:
    id: str
    name: str
    sample_ids: list[str] = field(default_factory=list)  # in the order they were added


class Collections:
    def __init__(self, file: Path, known_ids: set[str]):
        self._file = file
        self._lock = threading.Lock()
        self._items: dict[str, Collection] = {}
        self._by_sample: dict[str, list[Collection]] = {}  # kept up to date by _reindex
        if file.exists():
            for d in json.loads(file.read_text(encoding="utf-8")):
                self._items[d["id"]] = Collection(**d)
        self._reindex()
        # Left over if the app stopped between removing a sample and updating the collections.
        self.discard({i for c in self._items.values() for i in c.sample_ids} - known_ids)

    def all(self) -> list[Collection]:
        return sorted(self._items.values(), key=lambda c: c.name.casefold())

    def get(self, collection_id: str) -> Collection | None:
        return self._items.get(collection_id)

    def containing(self, sample_ids) -> list[Collection]:
        ids = set(sample_ids)
        return [c for c in self.all() if not ids.isdisjoint(c.sample_ids)]

    def of(self, sample_id: str) -> list[Collection]:
        return self._by_sample.get(sample_id, [])

    def create(self, name: str) -> Collection:
        with self._lock:
            c = Collection(new_id(), self._free_name(name))
            self._items[c.id] = c
            self._save()
        return c

    def rename(self, c: Collection, name: str) -> None:
        with self._lock:
            c.name = self._free_name(name, besides=c)
            self._save()

    def delete(self, collection_id: str) -> bool:
        with self._lock:
            if self._items.pop(collection_id, None) is None:
                return False
            self._save()
        return True

    def add(self, c: Collection, sample_ids: list[str]) -> None:
        with self._lock:
            c.sample_ids = list(dict.fromkeys([*c.sample_ids, *sample_ids]))
            self._save()

    def remove(self, c: Collection, sample_id: str) -> bool:
        with self._lock:
            if sample_id not in c.sample_ids:
                return False
            c.sample_ids = [i for i in c.sample_ids if i != sample_id]
            self._save()
        return True

    def swap(self, c: Collection, old_id: str, new_id_: str) -> bool:
        """Put another sample in the place of one, for example an upload for its linked original."""
        with self._lock:
            if old_id not in c.sample_ids:
                return False
            c.sample_ids = list(dict.fromkeys(new_id_ if i == old_id else i for i in c.sample_ids))
            self._save()
        return True

    def discard(self, sample_ids) -> None:
        """Drop samples that no longer exist, such as deleted uploads, from every collection."""
        gone = set(sample_ids)
        with self._lock:
            affected = [c for c in self._items.values() if not gone.isdisjoint(c.sample_ids)]
            for c in affected:
                c.sample_ids = [i for i in c.sample_ids if i not in gone]
            if affected:
                self._save()

    def _free_name(self, name: str, besides: Collection | None = None) -> str:
        name = " ".join(name.split())
        if not name:
            raise ValueError("enter a name for the collection")
        if any(c is not besides and c.name.casefold() == name.casefold() for c in self._items.values()):
            raise NameTaken(f"a collection called {name} already exists")
        return name

    def _reindex(self) -> None:
        by_sample: dict[str, list[Collection]] = {}
        for c in self.all():
            for i in c.sample_ids:
                by_sample.setdefault(i, []).append(c)
        self._by_sample = by_sample

    def _save(self) -> None:
        self._reindex()
        write_atomic(self._file, json.dumps([asdict(c) for c in self._items.values()]).encode())
