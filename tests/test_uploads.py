from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import drum_loop, pad_chords, wav_bytes
from stemsearch import uploads as uploads_module
from stemsearch.api import create_app
from stemsearch.uploads import renamed, safe_name, suggest_name

DRUMS, PAD = wav_bytes(drum_loop(120, seconds=1)), wav_bytes(pad_chords(0, seconds=1))


def post(client, filename, data=DRUMS, **params):
    return client.post("/samples", params=params, files={"file": (filename, data, "audio/wav")})


def upload(client, filename, data=DRUMS, **params):
    r = post(client, filename, data, **params)
    assert r.status_code == 201, r.text
    return r.json()


def names(client):
    return [s["filename"] for s in client.get("/samples").json()]


def stored(tmp_path):
    return sorted(p.name for p in (tmp_path / "uploads").rglob("*") if p.is_file())


def test_upload_is_stored_under_its_real_name(client, tmp_path):
    s = upload(client, "lagos 1.wav")
    assert Path(s["path"]) == tmp_path / "uploads" / s["id"] / "lagos 1.wav"
    assert Path(s["path"]).read_bytes() == DRUMS
    assert s["added"].endswith("+00:00")
    assert list((tmp_path / "tmp").iterdir()) == []


@pytest.mark.parametrize("name", ["lagos 1.mp3", "LAGOS 1.wav", "lagos 1.flac"])
def test_same_name_is_reported_ignoring_extension_and_case(client, tmp_path, name):
    first = upload(client, "lagos 1.wav")
    r = post(client, name)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert detail["existing"] == [first]
    assert detail["suggested_name"].lower() == "lagos 1 (2)"
    assert "already exists" in detail["message"]
    assert stored(tmp_path) == ["lagos 1.wav"] and list((tmp_path / "tmp").iterdir()) == []


def test_upload_anyway_keeps_both_files(client, tmp_path):
    a = upload(client, "kick.wav")
    b = upload(client, "kick.wav", PAD, on_duplicate="allow")
    assert a["path"] != b["path"]
    assert Path(a["path"]).read_bytes() == DRUMS and Path(b["path"]).read_bytes() == PAD
    assert names(client) == ["kick.wav", "kick.wav"]


def test_replace_swaps_the_file_but_keeps_id_and_tags(client, tmp_path):
    old = upload(client, "kick.wav", tags="mine")
    new = upload(client, "KICK.mp3", PAD, on_duplicate="replace")
    assert (new["id"], new["filename"], new["tags"]) == (old["id"], "KICK.mp3", ["mine"])
    assert stored(tmp_path) == ["KICK.mp3"]
    assert client.get(f"/samples/{new['id']}/audio").content == PAD
    again = upload(client, "KICK.mp3", DRUMS, on_duplicate="replace", tags="new")
    assert again["tags"] == ["new"] and stored(tmp_path) == ["KICK.mp3"]
    assert len(names(client)) == 1


def test_replace_with_several_candidates_needs_to_know_which(client):
    a, b = upload(client, "kick.wav"), upload(client, "kick.wav", on_duplicate="allow")
    assert post(client, "kick.wav", on_duplicate="replace").status_code == 400
    assert upload(client, "kick.wav", PAD, on_duplicate="replace", replace_id=a["id"])["id"] == a["id"]
    assert Path(b["path"]).read_bytes() == DRUMS
    assert post(client, "kick.wav", on_duplicate="replace", replace_id="nope").status_code == 404


def test_rename_keeps_the_extension_and_is_checked_too(client):
    upload(client, "lagos 1.wav")
    assert upload(client, "lagos 1.wav", name="lagos 1 (2)")["filename"] == "lagos 1 (2).wav"
    r = post(client, "lagos 1.wav", name="Lagos 1 (2).wav")
    assert r.status_code == 409 and r.json()["detail"]["suggested_name"] == "Lagos 1 (3)"


def test_failed_replacement_leaves_the_old_file(client, tmp_path):
    old = upload(client, "kick.wav")
    assert post(client, "kick.wav", b"not audio", on_duplicate="replace").status_code == 422
    assert client.get("/samples").json() == [old] and Path(old["path"]).read_bytes() == DRUMS


def test_file_in_use_is_reported_and_nothing_is_lost(client, monkeypatch):
    old = upload(client, "kick.wav")

    def busy(*args, **kwargs):
        raise PermissionError("in use")

    monkeypatch.setattr(uploads_module.time, "sleep", lambda s: None)
    with monkeypatch.context() as m:
        m.setattr(Path, "unlink", busy)
        assert client.delete(f"/samples/{old['id']}").status_code == 423
    with monkeypatch.context() as m:
        m.setattr(Path, "rename", busy)
        assert post(client, "kick.wav", PAD, on_duplicate="replace").status_code == 423
    assert client.get("/samples").json() == [old] and Path(old["path"]).read_bytes() == DRUMS


def test_check_lists_duplicates_of_uploads_and_within_the_batch(client):
    first = upload(client, "kick.wav")
    batch = ["new.wav", "Kick.mp3", "snare.wav", "SNARE.mp3", "kick.flac"]
    found = client.post("/uploads/check", json={"names": batch}).json()
    assert [(d["index"], d["suggested_name"], [s["id"] for s in d["existing"]]) for d in found] == [
        (1, "Kick (2)", [first["id"]]), (3, "SNARE (2)", []), (4, "kick (3)", [first["id"]])]
    assert client.post("/uploads/check", json={"names": []}).json() == []


def test_linked_files_do_not_count_as_duplicates(client, tmp_path):
    (tmp_path / "Packs").mkdir()
    (tmp_path / "Packs" / "kick.wav").write_bytes(DRUMS)
    with TestClient(create_app(str(tmp_path / "data"))) as c:
        c.put("/linked-folder", json={"path": str(tmp_path / "Packs")})
        upload(c, "kick.wav")


@pytest.mark.parametrize("name, safe", [
    ("C:\\music\\kick.wav", "kick.wav"), ("../../kick.wav", "kick.wav"), ('a<b>:"c?.wav', "a_b___c_.wav"),
    ("con.wav", "_con.wav"), ("kick .wav", "kick.wav"), ("x" * 300 + ".wav", "x" * 150 + ".wav"),
])
def test_safe_names(name, safe):
    assert safe_name(name) == safe


def test_name_helpers():
    assert suggest_name("kick.wav", {"kick", "kick (2)"}) == "kick (3)"
    assert suggest_name("kick (2).wav", {"kick (2)"}) == "kick (3)"
    assert renamed("a.wav", " b.WAV ") == "b.wav" and renamed("a.wav", "v1.5") == "v1.5.wav"
    assert renamed("a.wav", "  ") == "a.wav"
