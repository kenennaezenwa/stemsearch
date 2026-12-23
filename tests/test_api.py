from conftest import drum_loop, pad_chords, wav_bytes


def upload(client, name, y, tags=""):
    r = client.post("/samples", params={"tags": tags}, files={"file": (name, wav_bytes(y), "audio/wav")})
    assert r.status_code == 201, r.text
    return r.json()


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_upload_returns_bpm_and_key(client):
    s = upload(client, "kick_120.wav", drum_loop(120), tags="Drums, Loop")
    assert abs(s["bpm"] - 120) < 5
    assert s["tags"] == ["drums", "loop"]
    assert client.get(f"/samples/{s['id']}").json()["filename"] == "kick_120.wav"


def test_similar_finds_the_other_drum_loop_first(client):
    d1 = upload(client, "drums1.wav", drum_loop(120, seed=1))
    d2 = upload(client, "drums2.wav", drum_loop(126, seed=2))
    upload(client, "pad_c.wav", pad_chords(0))
    upload(client, "pad_a.wav", pad_chords(9, minor=True))
    hits = client.get(f"/samples/{d1['id']}/similar", params={"k": 3}).json()
    assert hits[0]["id"] == d2["id"]
    assert all(h["id"] != d1["id"] for h in hits)


def test_search_by_uploaded_audio(client):
    pad = upload(client, "pad_c.wav", pad_chords(0))
    upload(client, "drums.wav", drum_loop(120))
    r = client.post("/search", params={"k": 1}, files={"file": ("q.wav", wav_bytes(pad_chords(0, seconds=4)), "audio/wav")})
    assert r.json()["results"][0]["id"] == pad["id"]


def test_filter_by_key(client):
    upload(client, "pad_c.wav", pad_chords(0))
    upload(client, "pad_a.wav", pad_chords(9, minor=True))
    names = [s["filename"] for s in client.get("/samples", params={"key": "A minor"}).json()]
    assert names == ["pad_a.wav"]


def test_rejects_non_audio(client):
    r = client.post("/samples", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_unknown_sample_is_404(client):
    assert client.get("/samples/nope").status_code == 404
    assert client.get("/samples/nope/similar").status_code == 404
