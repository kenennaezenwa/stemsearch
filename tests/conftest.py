import io
import os
import tempfile
import time

import numpy as np
import pytest
import soundfile as sf

# Importing stemsearch.api opens the default library, so point that away from the user's real one.
os.environ["STEMSEARCH_DATA"] = tempfile.mkdtemp(prefix="stemsearch-tests-")

SR = 22050


def drum_loop(bpm: float, seconds: float = 6.0, seed: int = 0) -> np.ndarray:
    """Kick on every beat, noisy hi-hat on off-beats."""
    rng = np.random.default_rng(seed)
    y = np.zeros(int(seconds * SR))
    beat = 60.0 / bpm
    t = np.arange(int(0.12 * SR)) / SR
    kick = np.sin(2 * np.pi * 60 * t) * np.exp(-t * 30)
    hat = rng.standard_normal(int(0.04 * SR)) * np.exp(-np.arange(int(0.04 * SR)) / SR * 80) * 0.3
    for start in np.arange(0, seconds, beat):
        i = int(start * SR)
        y[i : i + len(kick)] += kick[: len(y) - i]
        j = int((start + beat / 2) * SR)
        if j < len(y):
            y[j : j + len(hat)] += hat[: len(y) - j]
    return y / np.abs(y).max()


def pad_chords(key_tonic: int, minor: bool = False, seconds: float = 6.0) -> np.ndarray:
    """Sustained I-IV-V-I triads, a soft synth-pad sound."""
    third = 3 if minor else 4
    out = []
    for degree in (0, 5, 7, 0):
        root = 60 + key_tonic + degree
        notes = [root, root + (4 if (degree == 7 and not minor) else third), root + 7]
        t = np.arange(int(seconds / 4 * SR)) / SR
        chord = sum(np.sin(2 * np.pi * 440 * 2 ** ((n - 69) / 12) * t) for n in notes)
        out.append(chord)
    y = np.concatenate(out)
    return y / np.abs(y).max()


def wav_bytes(y: np.ndarray) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, y, SR, format="WAV")
    return buf.getvalue()


def write(path, y=None):
    """Write a short audio file, creating its folders."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "AIFF" if path.suffix == ".aif" else None  # soundfile only guesses the format from ".aiff"
    sf.write(path, drum_loop(120, seconds=1) if y is None else y, SR, format=fmt)
    return path


def finish(client):
    """Wait for the running scan and return its result."""
    for _ in range(600):
        status = client.get("/linked-folder/scan-status").json()
        if not status["scanning"]:
            return status
        time.sleep(0.05)
    raise AssertionError(f"scan did not finish: {status}")


def link(client, path, replace=False):
    r = client.put("/linked-folder", json={"path": str(path), "replace": replace})
    assert r.status_code == 200, r.text
    return finish(client)


def by_name(client, **params):
    return {s["filename"]: s for s in client.get("/samples", params=params).json()}


@pytest.fixture
def threads(monkeypatch):
    """Analyse in threads: starting real worker processes in every test would be slow."""
    from concurrent.futures import ThreadPoolExecutor

    from stemsearch import linked

    monkeypatch.setattr(linked, "make_pool", ThreadPoolExecutor)


@pytest.fixture
def client(tmp_path):
    from fastapi.testclient import TestClient

    from stemsearch.api import create_app

    return TestClient(create_app(str(tmp_path)))
