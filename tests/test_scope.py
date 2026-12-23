import pytest
from fastapi.testclient import TestClient

from conftest import by_name, drum_loop, link, pad_chords, wav_bytes, write
from stemsearch.api import create_app


@pytest.fixture
def setup(tmp_path, threads):
    """Drums and a pad in each area."""
    write(tmp_path / "Packs" / "linked drums.wav", drum_loop(120, seconds=2, seed=1))
    write(tmp_path / "Packs" / "linked pad.wav", pad_chords(0, seconds=2))
    client = TestClient(create_app(str(tmp_path / "data")))
    for name, y in (("my drums.wav", drum_loop(120, seconds=2, seed=2)), ("my drums B.wav", drum_loop(120, seconds=2, seed=3)),
                    ("my pad.wav", pad_chords(0, seconds=2.5))):
        r = client.post("/samples", files={"file": (name, wav_bytes(y), "audio/wav")})
        assert r.status_code == 201
    link(client, tmp_path / "Packs")
    return client, {n: s["id"] for n, s in by_name(client).items()}


def similar(client, sample_id, **params):
    r = client.get(f"/samples/{sample_id}/similar", params=params)
    assert r.status_code == 200, r.text
    return [h["filename"] for h in r.json()]


def test_scope_is_one_area_or_both(setup):
    client, ids = setup
    source = ids["my drums.wav"]
    assert similar(client, source, area="uploads") == ["my drums B.wav", "my pad.wav"]
    assert similar(client, source, area="linked") == ["linked drums.wav", "linked pad.wav"]
    both = similar(client, source)
    assert set(both[:2]) == {"my drums B.wav", "linked drums.wav"} and len(both) == 4
    assert client.get(f"/samples/{source}/similar", params={"area": "nope"}).status_code == 422


def test_limit_counts_only_samples_in_scope(setup):
    client, ids = setup
    assert similar(client, ids["my drums.wav"], area="linked", k=1) == ["linked drums.wav"]


def test_scope_can_be_narrowed_to_a_collection(setup):
    client, ids = setup
    c = client.post("/collections", json={"name": "Ideas"}).json()["id"]
    client.post(f"/collections/{c}/samples", json={"ids": [ids["my drums.wav"], ids["my pad.wav"], ids["linked pad.wav"]]})
    source = ids["my drums.wav"]
    assert set(similar(client, source, collection=c)) == {"my pad.wav", "linked pad.wav"}
    assert similar(client, source, collection=c, area="linked") == ["linked pad.wav"]
    assert client.get(f"/samples/{source}/similar", params={"collection": "nope"}).status_code == 404


def test_filters_still_apply_within_the_scope(setup):
    client, ids = setup
    for name in ("my pad.wav", "linked pad.wav"):
        client.patch(f"/samples/{ids[name]}", json={"tags": ["soft"]})
    source = ids["my drums.wav"]
    assert similar(client, source, area="uploads", tag="soft") == ["my pad.wav"]
    assert similar(client, source, area="linked", tag="nope") == []
    key = by_name(client)["linked pad.wav"]["key"]
    assert "linked pad.wav" in similar(client, source, area="linked", key=key)
    assert similar(client, source, area="linked", bpm_min=1000) == []
