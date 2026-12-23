import os
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import by_name, drum_loop, finish, link, pad_chords, wav_bytes, write
from stemsearch import copier
from stemsearch.api import create_app


@pytest.fixture
def client(tmp_path, threads):
    """Linked folder with two songs called "kick" in different subfolders, plus a pad."""
    write(tmp_path / "Packs" / "A" / "kick.wav")
    write(tmp_path / "Packs" / "B" / "Kick.flac", pad_chords(0, seconds=1))
    write(tmp_path / "Packs" / "C" / "pad.ogg", pad_chords(0, seconds=1))
    c = TestClient(create_app(str(tmp_path / "data")))
    link(c, tmp_path / "Packs")
    return c


def linked(client):
    return by_name(client, area="linked")


def uploads(client):
    return client.get("/samples", params={"area": "uploads"}).json()


def copy(client, sample, **params):
    return client.post(f"/samples/{sample['id']}/copy", params=params)


def copy_all(client, **body):
    r = client.post("/linked-folder/copy-all", json=body)
    assert r.status_code == 202, r.text
    for _ in range(400):
        status = client.get("/linked-folder/copy-status").json()
        if not status["copying"]:
            return status
        time.sleep(0.02)
    raise AssertionError("copy did not finish")


def test_copy_one_song(client, tmp_path):
    song = linked(client)["kick.wav"]
    client.patch(f"/samples/{song['id']}", json={"tags": ["mine"]})
    r = copy(client, song)
    assert r.status_code == 201
    new = r.json()
    assert (new["area"], new["filename"], new["tags"], new["bpm"], new["source"]) == (
        "uploads", "kick.wav", ["mine"], song["bpm"], "Packs/A")
    assert Path(new["path"]).read_bytes() == Path(song["path"]).read_bytes()
    assert linked(client)["kick.wav"]["copy_id"] == new["id"]
    hits = client.get(f"/samples/{new['id']}/similar").json()
    assert hits[0]["id"] == song["id"] and hits[0]["similarity"] > 0.999


def test_copy_follows_the_duplicate_rules(client):
    songs = linked(client)
    first = copy(client, songs["kick.wav"]).json()
    r = copy(client, songs["Kick.flac"])
    assert r.status_code == 409
    assert r.json()["detail"]["existing"][0]["id"] == first["id"] and r.json()["detail"]["suggested_name"] == "Kick (2)"
    assert copy(client, songs["Kick.flac"], name="Kick (2)").json()["filename"] == "Kick (2).flac"
    assert copy(client, songs["Kick.flac"], on_duplicate="allow").json()["filename"] == "Kick.flac"
    replaced = copy(client, songs["Kick.flac"], on_duplicate="replace", replace_id=first["id"]).json()
    assert (replaced["id"], replaced["filename"], replaced["source"]) == (first["id"], "Kick.flac", "Packs/B")
    assert len(uploads(client)) == 3


def test_copy_all_sets_duplicates_aside(client):
    status = copy_all(client)
    assert (status["total"], status["done"], status["failed"], status["set_aside"]) == (3, 2, 0, 1)
    dup = status["duplicates"][0]
    assert dup["sample"]["filename"] == "Kick.flac" and dup["suggested_name"] == "Kick (2)"
    assert [s["filename"] for s in dup["existing"]] == ["kick.wav"]
    assert {s["filename"] for s in uploads(client)} == {"kick.wav", "pad.ogg"}
    # "Copy all anyway"
    status = copy_all(client, ids=[dup["sample"]["id"]], on_duplicate="allow")
    assert (status["total"], status["done"], status["duplicates"]) == (1, 1, [])
    assert sorted(s["source"] for s in uploads(client)) == ["Packs/A", "Packs/B", "Packs/C"]
    # and a second "Copy all" finds only duplicates
    assert (copy_all(client)["done"], len(uploads(client))) == (0, 3)


def test_copies_stay_when_the_linked_folder_changes(client, tmp_path):
    copy_all(client)
    before = uploads(client)
    write(tmp_path / "Other" / "x.wav")
    link(client, tmp_path / "Other", replace=True)
    assert uploads(client) == before
    client.delete("/linked-folder")
    restarted = TestClient(create_app(str(tmp_path / "data")))
    assert uploads(restarted) == before
    assert all(restarted.get(f"/samples/{s['id']}/audio").status_code == 200 for s in before)


def test_copying_never_changes_the_linked_folder(client, tmp_path):
    files = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp_path / "Packs").rglob("*.*")}
    copy_all(client)
    for s in uploads(client):
        client.delete(f"/samples/{s['id']}")
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in (tmp_path / "Packs").rglob("*.*")} == files
    assert len(linked(client)) == 3


def test_copying_needs_a_linked_folder(client):
    song = linked(client)["pad.ogg"]
    new = copy(client, song).json()
    r = copy(client, new)
    assert r.status_code == 400 and "only linked songs" in r.json()["detail"]
    client.delete("/linked-folder")
    for r in (copy(client, song), copy(client, new), client.post("/linked-folder/copy-all")):
        assert r.status_code == 400 and "no folder is linked" in r.json()["detail"]


def test_changed_and_missing_files_are_not_copied(client):
    songs = linked(client)
    write(Path(songs["kick.wav"]["path"]), drum_loop(120, seconds=2))
    os.remove(songs["pad.ogg"]["path"])
    assert copy(client, songs["kick.wav"]).status_code == 409
    assert copy(client, songs["pad.ogg"]).status_code == 404
    status = copy_all(client)
    assert (status["done"], status["failed"], len(status["errors"])) == (1, 2, 2)
    assert [s["filename"] for s in uploads(client)] == ["Kick.flac"]


def test_not_enough_disk_space(client, monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(copier.shutil, "disk_usage", lambda p: SimpleNamespace(free=10))
    r = client.post("/linked-folder/copy-all")
    assert r.status_code == 409 and "disk space" in r.json()["detail"]


def test_progress_and_only_one_copy_at_a_time(client, monkeypatch):
    release, real = threading.Event(), copier.shutil.copyfile
    monkeypatch.setattr(copier.shutil, "copyfile", lambda a, b: release.wait(20) and real(a, b))
    try:
        assert client.post("/linked-folder/copy-all").json()["copying"] is True
        assert client.post("/linked-folder/copy-all").status_code == 409
        status = client.get("/linked-folder/copy-status").json()
        assert status["copying"] and status["total"] == 3 and status["done"] == 0
        client.delete("/linked-folder")  # changing the folder stops the rest
    finally:
        release.set()
    for _ in range(400):
        status = client.get("/linked-folder/copy-status").json()
        if not status["copying"]:
            break
        time.sleep(0.02)
    assert status["done"] <= 1 and len(uploads(client)) == status["done"]


def test_collections_keep_the_linked_song_until_swapped(client):
    song = linked(client)["pad.ogg"]
    c = client.post("/collections", json={"name": "Ideas"}).json()["id"]
    client.post(f"/collections/{c}/samples", json={"ids": [song["id"]]})
    new = copy(client, song).json()

    def entries():
        return [(s["id"], s["area"]) for s in client.get("/samples", params={"collection": c}).json()]

    assert entries() == [(song["id"], "linked")]
    assert client.post(f"/collections/{c}/swap", json={"sample_id": song["id"], "with_id": "nope"}).status_code == 404
    assert client.post(f"/collections/{c}/swap", json={"sample_id": song["id"], "with_id": new["id"]}).status_code == 200
    assert entries() == [(new["id"], "uploads")]
    client.delete("/linked-folder")
    assert entries() == [(new["id"], "uploads")]


def test_replacing_a_plain_upload_forgets_where_an_old_copy_came_from(client):
    song = linked(client)["pad.ogg"]
    copy(client, song)
    client.post("/samples", params={"on_duplicate": "replace"},
                files={"file": ("pad.wav", wav_bytes(drum_loop(120, seconds=1)), "audio/wav")})
    assert uploads(client)[0]["source"] is None and linked(client)["pad.ogg"]["copy_id"] is None
