import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from conftest import SR, drum_loop, pad_chords, wav_bytes
from stemsearch import linked, worker
from stemsearch.api import create_app
from stemsearch.linked import auto_tags, subfolder
from stemsearch.reveal import reveal_command


@pytest.fixture
def threads(monkeypatch):
    """Analyse in threads: starting real worker processes in every test would be slow."""
    monkeypatch.setattr(linked, "make_pool", ThreadPoolExecutor)


@pytest.fixture
def client(tmp_path, threads):
    return TestClient(create_app(str(tmp_path / "data")))


def write(path, y=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fmt = "AIFF" if path.suffix == ".aif" else None  # soundfile only guesses the format from ".aiff"
    sf.write(path, drum_loop(120, seconds=1) if y is None else y, SR, format=fmt)
    return path


@pytest.fixture
def packs(tmp_path):
    root = tmp_path / "Packs"
    write(root / "top.wav")
    write(root / "Drums" / "Kicks" / "kick.wav")
    write(root / "Drums" / "Kicks" / "Deep" / "Samples" / "sub.FLAC")
    write(root / "Drums" / "loop.aif")
    write(root / "Pads" / "pad.ogg", pad_chords(0, seconds=1))
    (root / "Drums" / "readme.txt").write_text("not audio")
    (root / "Drums" / "._kick.wav").write_bytes(b"macOS metadata")
    return root


def finish(client):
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


def rescan(client):
    assert client.post("/linked-folder/rescan").status_code == 202
    return finish(client)


def by_name(client):
    return {s["filename"]: s for s in client.get("/samples").json()}


def progress(status):
    return {k: status[k] for k in ("found", "done", "skipped", "failed", "removed")}


# --- scanning -----------------------------------------------------------------

def test_scan_is_recursive_and_indexes_in_place(client, packs, tmp_path):
    status = link(client, packs)
    assert progress(status) == {"found": 5, "done": 5, "skipped": 0, "failed": 0, "removed": 0}
    assert status["current_file"] is None and status["errors"] == []
    samples = by_name(client)
    assert set(samples) == {"top.wav", "kick.wav", "sub.FLAC", "loop.aif", "pad.ogg"}
    assert samples["kick.wav"]["path"] == str(packs / "Drums" / "Kicks" / "kick.wav")
    assert samples["kick.wav"]["subfolder"] == "Packs/Drums/Kicks"
    assert samples["top.wav"]["subfolder"] == "Packs"
    assert list((tmp_path / "data" / "uploads").iterdir()) == []  # nothing was copied
    folder = client.get("/linked-folder").json()
    assert folder["path"] == str(packs) and folder["samples"] == 5 and folder["available"]
    assert {s["area"] for s in samples.values()} == {"linked"}


def test_folder_names_become_tags(client, packs):
    link(client, packs)
    samples = by_name(client)
    assert samples["kick.wav"]["tags"] == ["drums", "kicks"]
    assert samples["sub.FLAC"]["tags"] == ["drums", "kicks", "deep"]  # "Samples" is ignored
    assert samples["top.wav"]["tags"] == []  # so is "Packs"
    assert {s["filename"] for s in client.get("/samples", params={"tag": "kicks"}).json()} == {"kick.wav", "sub.FLAC"}


@pytest.mark.parametrize("location, tags", [
    ("Drums/Kicks", ["drums", "kicks"]),
    ("Sample_Packs/AUDIO/Lo-Fi", ["lo-fi"]),
    ("Kicks, Snares/kicks", ["kicks", "snares"]),
    ("D:/Bass", ["bass"]),
    ("x" * 80, ["x" * 50]),
])
def test_auto_tags(location, tags):
    assert auto_tags(location) == tags


def test_subfolder_of_a_drive_root():
    root = os.path.abspath(os.sep)
    assert subfolder(root, os.path.join(root, "Drums", "a.wav")).endswith("Drums")


def test_real_process_pool(tmp_path, packs, monkeypatch):
    monkeypatch.setenv("STEMSEARCH_WORKERS", "2")
    client = TestClient(create_app(str(tmp_path / "data")))
    status = link(client, packs)
    assert progress(status) == {"found": 5, "done": 5, "skipped": 0, "failed": 0, "removed": 0}
    assert client.get(f"/samples/{by_name(client)['kick.wav']['id']}/similar").status_code == 200


def crash_on_bad_files(path):
    """Runs in a worker process. Stands in for a native crash in an audio decoder."""
    if "bad" in path:
        os._exit(1)
    from stemsearch.analysis import Analysis

    import numpy as np
    return Analysis(1.0, None, None, np.ones(64, dtype=np.float32) / 8)


def test_file_that_crashes_a_worker_only_fails_itself(tmp_path, monkeypatch):
    monkeypatch.setenv("STEMSEARCH_WORKERS", "2")
    monkeypatch.setattr(linked, "analyse_file", crash_on_bad_files)
    client = TestClient(create_app(str(tmp_path / "data")))
    for name in ("a", "bad", "c", "d", "e", "f"):
        write(tmp_path / "Packs" / f"{name}.wav")
    status = link(client, tmp_path / "Packs")
    assert (status["done"], status["failed"]) == (5, 1)
    assert status["errors"][0]["path"].endswith("bad.wav")


def test_unreadable_audio_is_reported_and_the_rest_is_indexed(client, packs):
    (packs / "broken.wav").write_bytes(b"this is not audio")
    status = link(client, packs)
    assert (status["found"], status["done"], status["failed"]) == (6, 5, 1)
    assert status["errors"][0]["path"] == str(packs / "broken.wav")


def test_api_responds_and_reports_progress_during_a_scan(client, packs, monkeypatch):
    import threading

    release = threading.Event()
    monkeypatch.setattr(linked, "analyse_file", lambda p: release.wait(20) and worker.analyse_file(p))
    r = client.put("/linked-folder", json={"path": str(packs)})
    try:
        assert r.status_code == 200 and r.json()["scanning"] is True
        for _ in range(100):
            status = client.get("/linked-folder/scan-status").json()
            if status["current_file"]:
                break
            time.sleep(0.05)
        assert status["scanning"] and status["found"] == 5 and status["done"] == 0
        assert status["current_file"].startswith(str(packs))
        assert client.get("/health").status_code == 200
    finally:
        release.set()
    assert finish(client)["done"] == 5


def test_folder_removed_during_a_scan_leaves_nothing_behind(client, packs, monkeypatch):
    import threading

    release = threading.Event()
    monkeypatch.setattr(linked, "analyse_file", lambda p: release.wait(20) and worker.analyse_file(p))
    client.put("/linked-folder", json={"path": str(packs)})
    try:
        assert client.delete("/linked-folder").status_code == 204
    finally:
        release.set()
    finish(client)
    assert client.get("/samples").json() == [] and client.get("/linked-folder").json() is None


# --- rescan -------------------------------------------------------------------

def test_rescan_skips_unchanged_files(client, packs, monkeypatch):
    link(client, packs)
    before = by_name(client)
    monkeypatch.setattr(linked, "analyse_file", lambda p: pytest.fail("analysed again"))
    assert progress(rescan(client)) == {"found": 5, "done": 5, "skipped": 5, "failed": 0, "removed": 0}
    assert by_name(client) == before


def test_unchanged_files_are_skipped_after_a_restart(client, packs, tmp_path):
    link(client, packs)
    before = by_name(client)
    restarted = TestClient(create_app(str(tmp_path / "data")))
    assert restarted.get("/linked-folder").json() == client.get("/linked-folder").json()
    assert rescan(restarted)["skipped"] == 5
    assert by_name(restarted) == before


def test_rescan_picks_up_new_and_deleted_files(client, packs):
    link(client, packs)
    write(packs / "Drums" / "Snares" / "snare.wav")
    (packs / "Pads" / "pad.ogg").unlink()
    shutil.rmtree(packs / "Drums" / "Kicks" / "Deep")
    assert progress(rescan(client)) == {"found": 4, "done": 4, "skipped": 3, "failed": 0, "removed": 2}
    samples = by_name(client)
    assert set(samples) == {"top.wav", "kick.wav", "loop.aif", "snare.wav"}
    assert samples["snare.wav"]["tags"] == ["drums", "snares"]


def test_rescan_updates_changed_files_but_keeps_id_and_edited_tags(client, packs):
    link(client, packs)
    old = by_name(client)["kick.wav"]
    client.patch(f"/samples/{old['id']}", json={"tags": ["mine"]})
    write(packs / "Drums" / "Kicks" / "kick.wav", drum_loop(120, seconds=2))
    status = rescan(client)
    assert (status["done"], status["skipped"]) == (5, 4)
    new = by_name(client)["kick.wav"]
    assert (new["id"], new["tags"]) == (old["id"], ["mine"])
    assert old["duration"] == 1 and new["duration"] == 2


def test_missing_folder_keeps_its_samples(client, packs, tmp_path):
    """For example, an external drive that is not plugged in."""
    link(client, packs)
    packs.rename(tmp_path / "unplugged")
    status = rescan(client)
    assert status["errors"][0]["path"] == str(packs)
    assert len(by_name(client)) == 5
    assert client.get("/linked-folder").json()["available"] is False


# --- one linked folder, separate from the uploads ----------------------------------

def upload(client, name="upload.wav", tags=""):
    r = client.post("/samples", params={"tags": tags}, files={"file": (name, wav_bytes(drum_loop(120)), "audio/wav")})
    assert r.status_code == 201, r.text
    return r.json()


def files_under(root):
    return {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_only_one_folder_is_linked_and_replacing_needs_confirmation(client, packs, tmp_path):
    write(tmp_path / "Other" / "other.wav")
    link(client, packs)
    r = client.put("/linked-folder", json={"path": str(tmp_path / "Other")})
    assert r.status_code == 409 and r.json()["detail"]["current"]["path"] == str(packs)
    assert len(by_name(client)) == 5  # nothing changed yet
    link(client, tmp_path / "Other", replace=True)
    assert set(by_name(client)) == {"other.wav"}
    assert client.get("/linked-folder").json()["path"] == str(tmp_path / "Other")


def test_uploads_survive_rescan_replace_and_unlink(client, packs, tmp_path):
    write(tmp_path / "Other" / "other.wav")
    up = upload(client, "kick.wav", tags="mine")
    uploaded, disk = files_under(tmp_path / "data" / "uploads"), files_under(packs)

    def intact():
        assert client.get(f"/samples/{up['id']}").json() == up
        assert client.get(f"/samples/{up['id']}/audio").status_code == 200
        assert files_under(tmp_path / "data" / "uploads") == uploaded
        assert files_under(packs) == disk  # and linked files are never touched

    link(client, packs)
    intact()
    rescan(client)
    intact()
    link(client, tmp_path / "Other", replace=True)
    intact()
    assert client.delete("/linked-folder").status_code == 204
    intact()
    assert client.get("/linked-folder").json() is None
    assert [s["id"] for s in client.get("/samples").json()] == [up["id"]]
    restarted = TestClient(create_app(str(tmp_path / "data")))
    assert [s["id"] for s in restarted.get("/samples").json()] == [up["id"]]


def test_samples_can_be_listed_by_area(client, packs):
    link(client, packs)
    upload(client)
    assert [s["filename"] for s in client.get("/samples", params={"area": "uploads"}).json()] == ["upload.wav"]
    assert len(client.get("/samples", params={"area": "linked"}).json()) == 5
    assert client.get("/samples", params={"area": "nope"}).status_code == 422
    assert client.get("/health").json()["areas"] == {"uploads": 1, "linked": 5}


def test_edited_tags_come_back_when_the_folder_is_linked_again(client, packs, tmp_path):
    write(tmp_path / "Other" / "other.wav")
    link(client, packs)
    samples = by_name(client)
    client.patch(f"/samples/{samples['kick.wav']['id']}", json={"tags": ["mine", "best"]})
    client.patch(f"/samples/{samples['loop.aif']['id']}", json={"tags": []})  # clearing counts as an edit
    link(client, tmp_path / "Other", replace=True)
    restarted = TestClient(create_app(str(tmp_path / "data")))
    link(restarted, packs, replace=True)
    samples = by_name(restarted)
    assert samples["kick.wav"]["tags"] == ["mine", "best"]
    assert samples["loop.aif"]["tags"] == []
    assert samples["sub.FLAC"]["tags"] == ["drums", "kicks", "deep"]


def test_deleting_a_linked_sample_never_deletes_the_file(client, packs):
    link(client, packs)
    s = by_name(client)["kick.wav"]
    assert client.delete(f"/samples/{s['id']}").status_code == 204
    assert os.path.isfile(s["path"]) and "kick.wav" not in by_name(client)


def test_bad_folder_paths_are_rejected(client, packs, tmp_path):
    uploads = tmp_path / "data" / "uploads"
    for path in ("Packs", packs / "nope", packs / "top.wav", "  ", uploads, uploads.parent):
        assert client.put("/linked-folder", json={"path": str(path)}).status_code == 400, path
    assert client.put("/linked-folder", json={}).status_code == 422
    assert client.get("/linked-folder").json() is None


def test_quoted_path_works_and_linking_the_same_folder_twice_is_rejected(client, packs):
    link(client, f'"{packs}"')  # Windows "Copy as path" adds quotes
    assert client.put("/linked-folder", json={"path": str(packs), "replace": True}).status_code == 400
    assert len(by_name(client)) == 5


def test_errors_when_no_folder_is_linked(client):
    assert client.post("/linked-folder/rescan").status_code == 404
    assert client.delete("/linked-folder").status_code == 404


# --- audio and reveal -----------------------------------------------------------

def test_audio_streams_from_the_original_path(client, packs):
    link(client, packs)
    s = by_name(client)["kick.wav"]
    r = client.get(f"/samples/{s['id']}/audio")
    assert r.content == (packs / "Drums" / "Kicks" / "kick.wav").read_bytes()
    (packs / "Drums" / "Kicks" / "kick.wav").unlink()
    assert client.get(f"/samples/{s['id']}/audio").status_code == 404
    assert client.post(f"/samples/{s['id']}/reveal").status_code == 404


def test_reveal_opens_the_file_manager(client, packs, monkeypatch):
    from stemsearch import reveal

    calls = []
    monkeypatch.setattr(reveal.subprocess, "Popen", calls.append)
    link(client, packs)
    s = by_name(client)["kick.wav"]
    upload = client.post("/samples", files={"file": ("u.wav", wav_bytes(drum_loop(120)), "audio/wav")}).json()
    assert client.post(f"/samples/{s['id']}/reveal").status_code == 204
    assert client.post(f"/samples/{upload['id']}/reveal").status_code == 204
    assert calls == [reveal_command(s["path"]), reveal_command(upload["path"])]
    assert client.post("/samples/nope/reveal").status_code == 404


def test_reveal_commands():
    assert reveal_command(r"C:\My Packs\a, b.wav", "win32") == r'explorer /select,"C:\My Packs\a, b.wav"'
    assert reveal_command("/Packs/a.wav", "darwin") == ["open", "-R", "/Packs/a.wav"]


# --- server -----------------------------------------------------------------------

def test_server_only_listens_on_localhost(monkeypatch):
    from stemsearch import __main__

    calls = []
    monkeypatch.setattr(__main__.uvicorn, "run", lambda app, **kw: calls.append(kw))
    __main__.main([])
    assert calls[0]["host"] == "127.0.0.1"
    with pytest.raises(SystemExit):
        __main__.main(["--host", "0.0.0.0"])


@pytest.mark.parametrize("bad", ["0", "-1", "many", "62"])
def test_invalid_worker_count_fails_at_startup(tmp_path, monkeypatch, bad):
    monkeypatch.setenv("STEMSEARCH_WORKERS", bad)
    with pytest.raises(ValueError, match="STEMSEARCH_WORKERS"):
        create_app(str(tmp_path))
