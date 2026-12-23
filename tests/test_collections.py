import pytest
from fastapi.testclient import TestClient

from conftest import by_name, drum_loop, finish, link, wav_bytes, write
from stemsearch.api import create_app


@pytest.fixture
def setup(tmp_path, threads):
    """A client with one upload ("up.wav") and a linked folder with a.wav and b.wav."""
    write(tmp_path / "Packs" / "a.wav")
    write(tmp_path / "Packs" / "b.wav")
    write(tmp_path / "Other" / "c.wav")
    client = TestClient(create_app(str(tmp_path / "data")))
    r = client.post("/samples", files={"file": ("up.wav", wav_bytes(drum_loop(120, seconds=1)), "audio/wav")})
    assert r.status_code == 201
    link(client, tmp_path / "Packs")
    return client, {name: s["id"] for name, s in by_name(client).items()}


def create(client, name, *ids):
    r = client.post("/collections", json={"name": name})
    assert r.status_code == 201, r.text
    c = r.json()
    if ids:
        assert client.post(f"/collections/{c['id']}/samples", json={"ids": list(ids)}).status_code == 200
    return c["id"]


def contents(client, collection):
    return [s["filename"] for s in client.get("/samples", params={"collection": collection}).json()]


def test_collection_holds_songs_from_both_areas(setup, tmp_path):
    client, ids = setup
    c = create(client, "Ideas", ids["b.wav"], ids["up.wav"])
    songs = client.get("/samples", params={"collection": c}).json()
    assert [(s["filename"], s["area"]) for s in songs] == [("b.wav", "linked"), ("up.wav", "uploads")]
    assert songs[0]["collections"] == [{"id": c, "name": "Ideas"}]
    assert client.get("/collections").json() == [{"id": c, "name": "Ideas", "samples": 2, "uploads": 1, "linked": 1}]
    assert contents(TestClient(create_app(str(tmp_path / "data"))), c) == ["b.wav", "up.wav"]


def test_song_can_be_in_several_collections_but_once_in_each(setup):
    client, ids = setup
    a, b = create(client, "A", ids["a.wav"], ids["a.wav"]), create(client, "B", ids["a.wav"])
    client.post(f"/collections/{a}/samples", json={"ids": [ids["a.wav"]]})
    assert contents(client, a) == contents(client, b) == ["a.wav"]
    assert client.delete(f"/collections/{a}/samples/{ids['a.wav']}").status_code == 204
    assert contents(client, a) == [] and contents(client, b) == ["a.wav"]
    assert client.delete(f"/collections/{a}/samples/{ids['a.wav']}").status_code == 404
    assert client.get(f"/samples/{ids['a.wav']}").status_code == 200


def test_filters_apply_inside_a_collection(setup):
    client, ids = setup
    c = create(client, "Ideas", ids["a.wav"], ids["up.wav"])
    client.patch(f"/samples/{ids['a.wav']}", json={"tags": ["best"]})
    client.patch(f"/samples/{ids['b.wav']}", json={"tags": ["best"]})
    assert set(by_name(client, collection=c, tag="best")) == {"a.wav"}
    assert set(by_name(client, collection=c, area="uploads")) == {"up.wav"}


def test_tags_are_shared_by_every_view(setup):
    """Lists, collections, similar results and the tag picker all show a song's current tags."""
    client, ids = setup
    c = create(client, "Ideas", *ids.values())
    client.patch(f"/samples/{ids['a.wav']}", json={"tags": ["zebra", "Afro"]})
    client.patch(f"/samples/{ids['up.wav']}", json={"tags": ["mid"]})
    hits = {h["filename"]: h["tags"] for h in client.get(f"/samples/{ids['b.wav']}/similar").json()}
    assert hits == {"a.wav": ["zebra", "afro"], "up.wav": ["mid"]}
    assert by_name(client, collection=c)["a.wav"]["tags"] == by_name(client, area="linked")["a.wav"]["tags"] == ["zebra", "afro"]
    assert [t["tag"] for t in client.get("/tags").json()] == ["afro", "mid", "zebra"]


def test_rename_and_name_rules(setup):
    client, _ = setup
    a, _ = create(client, "  My   ideas "), create(client, "Other")
    assert client.get("/collections").json()[0]["name"] == "My ideas"
    assert client.post("/collections", json={"name": "MY IDEAS"}).status_code == 409
    assert client.post("/collections", json={"name": "  "}).status_code == 400
    assert client.patch(f"/collections/{a}", json={"name": "other"}).status_code == 409
    assert client.patch(f"/collections/{a}", json={"name": "MY IDEAS"}).json()["name"] == "MY IDEAS"


def test_deleting_a_collection_never_deletes_songs(setup, tmp_path):
    client, ids = setup
    c = create(client, "Ideas", *ids.values())
    before = {n: {**s, "collections": []} for n, s in by_name(client).items()}
    assert client.delete(f"/collections/{c}").status_code == 204
    assert client.get("/collections").json() == [] and by_name(client) == before
    assert (tmp_path / "Packs" / "a.wav").exists()
    assert client.get(f"/samples/{ids['up.wav']}/audio").status_code == 200


def test_replacing_the_linked_folder_warns_and_cleans_up_collections(setup, tmp_path):
    client, ids = setup
    mixed = create(client, "Mixed", ids["a.wav"], ids["up.wav"])
    only_linked = create(client, "Only linked", ids["b.wav"])
    create(client, "Only uploads", ids["up.wav"])
    assert client.get("/linked-folder").json()["collections"] == ["Mixed", "Only linked"]
    r = client.put("/linked-folder", json={"path": str(tmp_path / "Other")})
    assert r.status_code == 409 and r.json()["detail"]["current"]["collections"] == ["Mixed", "Only linked"]
    assert contents(client, mixed) == ["a.wav", "up.wav"]
    link(client, tmp_path / "Other", replace=True)
    assert contents(client, mixed) == ["up.wav"] and contents(client, only_linked) == []
    assert len(client.get("/collections").json()) == 3  # emptied, not deleted


def test_unlinking_cleans_up_collections(setup):
    client, ids = setup
    c = create(client, "Mixed", *ids.values())
    client.delete("/linked-folder")
    assert contents(client, c) == ["up.wav"]


def test_file_gone_at_rescan_leaves_its_collections(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"], ids["b.wav"])
    (tmp_path / "Packs" / "a.wav").unlink()
    write(tmp_path / "Packs" / "b.wav", drum_loop(120, seconds=2))  # changed files stay in
    client.post("/linked-folder/rescan")
    finish(client)
    assert contents(client, c) == ["b.wav"]


def test_unplugged_drive_keeps_collections(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"])
    (tmp_path / "Packs").rename(tmp_path / "unplugged")
    client.post("/linked-folder/rescan")
    finish(client)
    assert contents(client, c) == ["a.wav"]


def test_deleting_an_upload_leaves_its_collections(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["up.wav"], ids["a.wav"])
    assert client.delete(f"/samples/{ids['up.wav']}").status_code == 204
    assert contents(client, c) == ["a.wav"]
    assert contents(TestClient(create_app(str(tmp_path / "data"))), c) == ["a.wav"]


def test_unknown_ids_are_404(setup):
    client, ids = setup
    c = create(client, "Ideas")
    assert client.get("/samples", params={"collection": "nope"}).status_code == 404
    assert client.patch("/collections/nope", json={"name": "x"}).status_code == 404
    assert client.delete("/collections/nope").status_code == 404
    assert client.post("/collections/nope/samples", json={"ids": [ids["a.wav"]]}).status_code == 404
    assert client.post(f"/collections/{c}/samples", json={"ids": [ids["a.wav"], "nope"]}).status_code == 404
    assert contents(client, c) == []
