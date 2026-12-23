import numpy as np
import pytest

from stemsearch.index import MemoryIndex


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def test_nearest_orders_by_cosine_and_respects_filters(tmp_path):
    idx = MemoryIndex(3)
    a = idx.add("a.wav", 1.0, 120, "C major", unit([1, 0, 0]), tags=["drums"])
    b = idx.add("b.wav", 1.0, 90, "C major", unit([0.9, 0.1, 0]))
    c = idx.add("c.wav", 1.0, 120, "A minor", unit([0, 1, 0]))
    assert [s.id for s, _ in idx.nearest(unit([1, 0, 0]), k=3)] == [a.id, b.id, c.id]
    assert [s.id for s, _ in idx.nearest(unit([1, 0, 0]), k=3, bpm_min=100)] == [a.id, c.id]
    assert [s.id for s, _ in idx.nearest(unit([1, 0, 0]), k=3, key="A minor")] == [c.id]
    assert [s.id for s, _ in idx.nearest(unit([1, 0, 0]), k=3, tag="drums")] == [a.id]


def test_index_persists_to_disk(tmp_path):
    idx = MemoryIndex(3, path=tmp_path)
    s = idx.add("a.wav", 1.0, 120, "C major", unit([1, 0, 0]))
    reloaded = MemoryIndex(3, path=tmp_path)
    assert len(reloaded) == 1 and reloaded.get(s.id).filename == "a.wav"


def test_rejects_wrong_dimension():
    with pytest.raises(ValueError):
        MemoryIndex(3).add("a.wav", 1.0, None, None, np.ones(4))


def test_remove_drops_sample_and_vector(tmp_path):
    idx = MemoryIndex(3, path=tmp_path)
    a = idx.add("a.wav", 1.0, 120, "C major", unit([1, 0, 0]))
    b = idx.add("b.wav", 1.0, 120, "C major", unit([0, 1, 0]))
    assert idx.remove(a.id) is True
    assert idx.get(a.id) is None and idx.vector(a.id) is None
    assert [s.id for s, _ in idx.nearest(unit([1, 0, 0]), k=5)] == [b.id]
    assert np.allclose(idx.vector(b.id), unit([0, 1, 0]))
    reloaded = MemoryIndex(3, path=tmp_path)
    assert len(reloaded) == 1 and reloaded.get(b.id) is not None


def test_remove_unknown_id_returns_false():
    idx = MemoryIndex(3)
    idx.add("a.wav", 1.0, None, None, unit([1, 0, 0]))
    assert idx.remove("nope") is False and len(idx) == 1
