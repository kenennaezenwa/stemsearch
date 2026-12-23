"""Turn an audio file into searchable data: BPM, key and a fixed-length fingerprint.

The fingerprint is a hand-built feature vector (timbre, harmony, brightness, rhythm).
It is deliberately simple so the whole pipeline is easy to test; swapping it for a
learned embedding such as CLAP is on the roadmap.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

SR = 22050
ANALYSIS_SECONDS = 30.0  # only the start of each file is analysed, to keep uploads fast
PITCH_CLASSES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


@dataclass
class Analysis:
    duration: float
    bpm: float | None
    key: str | None
    vector: np.ndarray  # L2-normalised, length EMBEDDING_DIM


def load(path: str, duration: float | None = ANALYSIS_SECONDS) -> np.ndarray:
    """Load mono audio at SR, reading at most `duration` seconds (None reads it all)."""
    y, _ = librosa.load(path, sr=SR, mono=True, duration=duration)
    return y


def estimate_bpm(y: np.ndarray) -> float | None:
    onset_env = librosa.onset.onset_strength(y=y, sr=SR)
    if onset_env.max() < 1e-6:
        return None
    tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=SR, aggregate=np.median)
    return round(float(np.atleast_1d(tempo)[0]), 1)


def estimate_key(chroma_mean: np.ndarray) -> str | None:
    if chroma_mean.std() < 1e-6:
        return None
    best, best_r = None, -np.inf
    for i, tonic in enumerate(PITCH_CLASSES):
        for mode, profile in (("major", _MAJOR), ("minor", _MINOR)):
            r = np.corrcoef(chroma_mean, np.roll(profile, i))[0, 1]
            if r > best_r:
                best, best_r = f"{tonic} {mode}", r
    return best


def fingerprint(y: np.ndarray) -> np.ndarray:
    mfcc = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(y=y, sr=SR)
    contrast = librosa.feature.spectral_contrast(y=y, sr=SR)
    centroid = librosa.feature.spectral_centroid(y=y, sr=SR) / (SR / 2)
    zcr = librosa.feature.zero_crossing_rate(y)
    onset = librosa.onset.onset_strength(y=y, sr=SR)
    parts = [
        mfcc.mean(axis=1), mfcc.std(axis=1),          # timbre (40)
        chroma.mean(axis=1),                          # harmony (12)
        contrast.mean(axis=1),                        # spectral peaks vs valleys (7)
        [centroid.mean(), centroid.std()],            # brightness (2)
        [zcr.mean(), onset.mean(), onset.std()],      # noisiness and rhythm (3)
    ]
    v = np.concatenate([np.ravel(p) for p in parts]).astype(np.float32)
    # Standardise each block so no single feature family dominates the distance.
    v = (v - v.mean()) / (v.std() + 1e-8)
    return v / (np.linalg.norm(v) + 1e-8)


EMBEDDING_DIM = 64


def analyse(y: np.ndarray) -> Analysis:
    y = librosa.util.normalize(y) if np.abs(y).max() > 0 else y
    chroma_mean = librosa.feature.chroma_cqt(y=y, sr=SR).mean(axis=1)
    return Analysis(
        duration=round(len(y) / SR, 2),
        bpm=estimate_bpm(y),
        key=estimate_key(chroma_mean),
        vector=fingerprint(y),
    )
