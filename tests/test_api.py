import pytest
from fastapi.testclient import TestClient

from conftest import SR, drum_loop, pad_chords, wav_bytes
from stemsearch.api import create_app


def upload(client, name, y, tags=""):
    r = client.post("/samples", params={"tags": tags}, files={"file": (name, wav_bytes(y), "audio/wav")})
    assert r.status_code == 201, r.text
    return r.json()


def test_root_serves_the_web_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    html = r.text
    assert "<title>StemSearch</title>" in html
    for element_id in ('id="drop"', 'id="library"', 'id="similar"', 'id="bpm-min"', 'id="key"', 'id="tag"',
                       'id="apply-all"', 'id="pending"', 'id="upload"', 'id="link-folder"', 'id="folder-path"',
                       'id="linked"', 'id="scan-progress"', 'data-view="uploads"', 'data-view="linked"'):
        assert element_id in html
    assert '"/tags"' in html and '"PATCH"' in html
    for text in ("My Uploads", "Linked Folder", "Rescan", "Unlink", "Are you sure",
                 "Show in folder", "Copy path", "/linked-folder/scan-status", "/reveal",
                 "Collections", "Add to collection", "contain", "File missing", "Not linked", "Those songs stay in", "Copy to My Uploads",
                 "Copy all to My Uploads", "Use my copy", 'data-scope="uploads"', 'data-scope="linked"', 'data-scope=""',
                 'id="scope-collection"', 'tagsBox(s, "library")', 'tagsBox(h, "hits")'):
        assert text in html


def test_api_docs_still_available_and_page_not_in_schema(client):
    assert client.get("/docs").status_code == 200
    paths = client.get("/openapi.json").json()["paths"]
    assert "/" not in paths and "/samples/{sample_id}/audio" in paths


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


# --- GET /samples/{id}/audio -------------------------------------------------

def test_audio_streams_the_stored_file(client):
    data = wav_bytes(drum_loop(120))
    s = client.post("/samples", files={"file": ("kick.wav", data, "audio/wav")}).json()
    r = client.get(f"/samples/{s['id']}/audio")
    assert r.status_code == 200
    assert r.headers["content-type"] == "audio/wav"
    assert r.headers["content-disposition"].startswith("inline")
    assert r.content == data


def test_audio_supports_range_requests_for_seeking(client):
    s = upload(client, "kick.wav", drum_loop(120))
    r = client.get(f"/samples/{s['id']}/audio", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.content) == 100


def test_audio_of_unknown_sample_is_404(client):
    assert client.get("/samples/nope/audio").status_code == 404


# --- 30-second analysis window ------------------------------------------------

def test_long_upload_reports_full_duration(client):
    s = upload(client, "long_loop.wav", drum_loop(120, seconds=40))
    assert abs(s["duration"] - 40) < 0.1
    assert abs(s["bpm"] - 120) < 5


def test_only_first_30_seconds_are_analysed(client, monkeypatch):
    import stemsearch.api as api

    seen = []
    real_analyse = api.analyse
    monkeypatch.setattr(api, "analyse", lambda y: seen.append(len(y)) or real_analyse(y))
    upload(client, "long_loop.wav", drum_loop(120, seconds=40))
    assert seen == [30 * SR]


# --- STEMSEARCH_MAX_MB --------------------------------------------------------

def test_upload_limit_defaults_to_50_mb(client):
    assert client.app.state.max_bytes == 50 * 1024 * 1024


def test_upload_limit_is_configurable(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMSEARCH_MAX_MB", "0.5")
    c = TestClient(create_app(str(tmp_path)))
    big = wav_bytes(drum_loop(120, seconds=15))  # about 660 KB
    assert len(big) > 0.5 * 1024 * 1024
    r = c.post("/samples", files={"file": ("big.wav", big, "audio/wav")})
    assert r.status_code == 413 and "0.5 MB" in r.json()["detail"]
    small = c.post("/samples", files={"file": ("small.wav", wav_bytes(drum_loop(120, seconds=4)), "audio/wav")})
    assert small.status_code == 201


@pytest.mark.parametrize("bad", ["lots", "0", "-5"])
def test_invalid_upload_limit_fails_at_startup(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("STEMSEARCH_MAX_MB", bad)
    with pytest.raises(ValueError, match="STEMSEARCH_MAX_MB"):
        create_app(str(tmp_path))


# --- DELETE /samples/{id} -----------------------------------------------------

def test_delete_removes_sample_and_audio(client, tmp_path):
    keep = upload(client, "pad.wav", pad_chords(0))
    gone = upload(client, "drums.wav", drum_loop(120))
    assert client.delete(f"/samples/{gone['id']}").status_code == 204
    assert client.get(f"/samples/{gone['id']}").status_code == 404
    assert client.get(f"/samples/{gone['id']}/audio").status_code == 404
    assert not (tmp_path / "uploads" / gone["id"]).exists()
    assert [s["id"] for s in client.get("/samples").json()] == [keep["id"]]
    assert client.get("/health").json()["samples"] == 1
    # the remaining sample still searches correctly after the row is removed
    hits = client.post("/search", files={"file": ("q.wav", wav_bytes(pad_chords(0, seconds=4)), "audio/wav")}).json()
    assert [h["id"] for h in hits["results"]] == [keep["id"]]


def test_delete_persists_across_restart(tmp_path):
    c = TestClient(create_app(str(tmp_path)))
    s = upload(c, "drums.wav", drum_loop(120))
    c.delete(f"/samples/{s['id']}")
    assert TestClient(create_app(str(tmp_path))).get("/health").json()["samples"] == 0


def test_delete_unknown_sample_is_404(client):
    assert client.delete("/samples/nope").status_code == 404



# --- PATCH /samples/{id} ------------------------------------------------------

def test_patch_replaces_tags_normalised(client):
    s = upload(client, "drums.wav", drum_loop(120), tags="old")
    r = client.patch(f"/samples/{s['id']}", json={"tags": [" Beat", "DARK", "beat", "", "dark "]})
    assert r.status_code == 200
    assert r.json()["tags"] == ["beat", "dark"]
    assert client.get(f"/samples/{s['id']}").json()["tags"] == ["beat", "dark"]
    assert [x["id"] for x in client.get("/samples", params={"tag": "beat"}).json()] == [s["id"]]
    assert client.get("/samples", params={"tag": "old"}).json() == []


def test_patch_with_empty_list_clears_tags(client):
    s = upload(client, "drums.wav", drum_loop(120), tags="drums")
    assert client.patch(f"/samples/{s['id']}", json={"tags": []}).json()["tags"] == []


def test_patch_persists_across_restart(tmp_path):
    c = TestClient(create_app(str(tmp_path)))
    s = upload(c, "drums.wav", drum_loop(120))
    c.patch(f"/samples/{s['id']}", json={"tags": ["Beat"]})
    assert TestClient(create_app(str(tmp_path))).get(f"/samples/{s['id']}").json()["tags"] == ["beat"]


def test_patch_unknown_sample_is_404(client):
    assert client.patch("/samples/nope", json={"tags": ["x"]}).status_code == 404


@pytest.mark.parametrize("body", [{}, {"tags": "beat"}, {"tags": [1, 2]}, {"tags": ["x" * 51]}, {"tags": ["t"] * 51}])
def test_patch_rejects_bad_bodies(client, body):
    s = upload(client, "drums.wav", drum_loop(120), tags="keep")
    assert client.patch(f"/samples/{s['id']}", json=body).status_code == 422
    assert client.get(f"/samples/{s['id']}").json()["tags"] == ["keep"]


def test_upload_tags_are_deduplicated(client):
    assert upload(client, "d.wav", drum_loop(120), tags="Loop, loop ,drums,,")["tags"] == ["loop", "drums"]


# --- GET /tags ----------------------------------------------------------------

def test_tags_empty_library(client):
    assert client.get("/tags").json() == []


def test_tags_counts_sorted_alphabetically(client):
    a = upload(client, "a.wav", drum_loop(120), tags="drums,loop")
    upload(client, "b.wav", drum_loop(126, seed=2), tags="drums")
    upload(client, "c.wav", pad_chords(0), tags="Pad, beat")
    assert client.get("/tags").json() == [
        {"tag": "beat", "count": 1}, {"tag": "drums", "count": 2},
        {"tag": "loop", "count": 1}, {"tag": "pad", "count": 1},
    ]
    client.patch(f"/samples/{a['id']}", json={"tags": ["pad"]})
    assert client.get("/tags").json() == [
        {"tag": "beat", "count": 1}, {"tag": "drums", "count": 1}, {"tag": "pad", "count": 2},
    ]
    client.delete(f"/samples/{a['id']}")
    assert {"tag": "pad", "count": 1} in client.get("/tags").json()
