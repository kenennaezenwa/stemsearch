import numpy as np
import pytest

from conftest import drum_loop, pad_chords
from stemsearch.analysis import EMBEDDING_DIM, analyse


@pytest.mark.parametrize("bpm", [90, 120, 140])
def test_bpm_of_drum_loop(bpm):
    assert abs(analyse(drum_loop(bpm)).bpm - bpm) / bpm < 0.04


@pytest.mark.parametrize("tonic,minor,expected", [(0, False, "C major"), (9, True, "A minor"), (7, False, "G major")])
def test_key_of_chords(tonic, minor, expected):
    assert analyse(pad_chords(tonic, minor)).key == expected


def test_fingerprint_is_unit_length_and_fixed_size():
    v = analyse(drum_loop(120)).vector
    assert v.shape == (EMBEDDING_DIM,)
    assert np.isclose(np.linalg.norm(v), 1.0, atol=1e-4)


def test_drums_are_closer_to_drums_than_to_pads():
    a = analyse(drum_loop(120, seed=1)).vector
    b = analyse(drum_loop(124, seed=2)).vector
    pad = analyse(pad_chords(0)).vector
    assert a @ b > a @ pad


def test_silence_has_no_bpm_or_key():
    a = analyse(np.zeros(22050 * 2))
    assert a.bpm is None and a.key is None
