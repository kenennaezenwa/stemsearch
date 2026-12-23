import json

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from conftest import SR, drum_loop
from stemsearch.api import create_app


def test_data_from_before_the_two_areas_is_converted(tmp_path):
    data, first, second = tmp_path / "data", tmp_path / "Packs", tmp_path / "More"
    (data / "audio").mkdir(parents=True)
    for d in (first / "Kicks", second):
        d.mkdir(parents=True)
    audio = drum_loop(120, seconds=1)
    for f in (data / "audio" / "u1.wav", data / "audio" / "u2.wav", first / "Kicks" / "a.wav", first / "b.wav",
              second / "c.wav"):
        sf.write(f, audio, SR)
    (data / "audio" / "stray.wav").write_bytes(b"not in the index")

    def sample(id, filename, tags, folder=None, path=None):
        return {"id": id, "filename": filename, "duration": 1.0, "bpm": 120.0, "key": None, "tags": tags,
                "path": path and str(path), "folder_id": folder, "size": None, "mtime_ns": None}

    samples = [
        sample("u1", "Same.WAV", ["mine"]), sample("u2", "Same.WAV", []),
        sample("l1", "a.wav", ["edited"], "f1", first / "Kicks" / "a.wav"),
        sample("l2", "b.wav", [], "f1", first / "b.wav"),
        sample("l3", "c.wav", ["gem"], "f2", second / "c.wav"),
    ]
    ids = [s["id"] for s in samples]
    np.savez(data / "index.npz", vectors=np.eye(5, 64, dtype=np.float32), ids=np.array(ids))
    old_json = json.dumps(samples)
    (data / "samples.json").write_text(old_json)
    (data / "folders.json").write_text(json.dumps([{"id": "f1", "path": str(first)}, {"id": "f2", "path": str(second)}]))

    for _ in range(2):  # the second start finds nothing left to convert
        client = TestClient(create_app(str(data)))
        got = {s["id"]: s for s in client.get("/samples").json()}
        assert set(got) == {"u1", "u2", "l1", "l2"}  # only the first folder stays linked
        assert client.get("/linked-folder").json()["path"] == str(first)
        for id in ("u1", "u2"):
            assert got[id]["path"] == str(data / "uploads" / id / "Same.WAV") and got[id]["added"]
            assert client.get(f"/samples/{id}/audio").status_code == 200
        assert (data / "backup-before-two-areas" / "samples.json").read_text() == old_json
        assert (data / "audio-not-in-library" / "stray.wav").exists()
        assert not (data / "folders.json").exists() and not (data / "audio").exists()
    memory = json.loads((data / "linked_tags.json").read_text())
    assert sorted(memory.values()) == [["edited"], ["gem"]]  # also for the folder that is no longer linked
