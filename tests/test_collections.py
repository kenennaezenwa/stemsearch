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
    assert client.get("/collections").json() == [{"id": c, "name": "Ideas", "samples": 2, "uploads": 1, "linked": 1, "detached": 0}]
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


def unlink(client):
    assert client.delete("/linked-folder").status_code == 204


def rescan(client):
    assert client.post("/linked-folder/rescan").status_code == 202
    return finish(client)


def entry(client, collection, filename):
    return by_name(client, collection=collection)[filename]


def similar(client, sample_id, **params):
    r = client.get(f"/samples/{sample_id}/similar", params=params)
    assert r.status_code == 200, r.text
    return {h["filename"] for h in r.json()}


def test_linked_songs_stay_in_collections_after_unlinking(setup, tmp_path):
    client, ids = setup
    client.patch(f"/samples/{ids['a.wav']}", json={"tags": ["mine"]})
    before = client.get(f"/samples/{ids['a.wav']}").json()
    c = create(client, "Mixed", ids["a.wav"], ids["up.wav"])
    unlink(client)
    for cl in (client, TestClient(create_app(str(tmp_path / "data")))):  # also after a restart
        assert contents(cl, c) == ["a.wav", "up.wav"]
        a = entry(cl, c, "a.wav")
        assert (a["id"], a["area"], a["missing"]) == (ids["a.wav"], "detached", False)
        for field in ("path", "tags", "bpm", "key", "duration", "subfolder"):
            assert a[field] == before[field], field
        assert cl.get(f"/samples/{a['id']}/audio").content == (tmp_path / "Packs" / "a.wav").read_bytes()
        assert cl.get("/collections").json()[0]["detached"] == 1


def test_songs_in_no_collection_leave_with_the_folder(setup):
    client, ids = setup
    create(client, "Mixed", ids["a.wav"])
    unlink(client)
    assert client.get(f"/samples/{ids['b.wav']}").status_code == 404
    assert set(by_name(client)) == {"up.wav"}  # a.wav is only listed in its collection
    assert client.get("/health").json()["samples"] == 1


def test_replacing_the_folder_keeps_collection_entries(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"], ids["up.wav"])
    assert client.get("/linked-folder").json()["collections"] == ["Mixed"]
    r = client.put("/linked-folder", json={"path": str(tmp_path / "Other")})
    assert r.status_code == 409 and r.json()["detail"]["current"]["collections"] == ["Mixed"]
    link(client, tmp_path / "Other", replace=True)
    rescan(client)  # scanning another folder does not touch the entry either
    assert contents(client, c) == ["a.wav", "up.wav"]
    assert set(by_name(client, area="linked")) == {"c.wav"}
    assert client.get("/linked-folder").json()["collections"] == []


def test_detached_songs_are_searchable_from_their_collection(setup):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"], ids["b.wav"], ids["up.wav"])
    unlink(client)
    assert similar(client, ids["a.wav"], collection=c) == {"b.wav", "up.wav"}
    assert similar(client, ids["up.wav"], collection=c) == {"a.wav", "b.wav"}
    assert similar(client, ids["a.wav"]) == {"up.wav"}  # without the collection: only the library
    client.patch(f"/samples/{ids['b.wav']}", json={"tags": ["best"]})
    assert similar(client, ids["a.wav"], collection=c, tag="best") == {"b.wav"}
    assert set(by_name(client, collection=c, tag="best")) == {"b.wav"}


def test_linking_the_folder_again_reattaches_entries(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"], ids["b.wav"], ids["up.wav"])
    unlink(client)
    client.patch(f"/samples/{ids['a.wav']}", json={"tags": ["edited while unlinked"]})
    write(tmp_path / "Packs" / "b.wav", drum_loop(120, seconds=2))  # changed meanwhile
    status = link(client, tmp_path / "Packs")
    assert (status["found"], status["skipped"]) == (2, 1)
    assert contents(client, c) == ["a.wav", "b.wav", "up.wav"]
    linked = by_name(client, area="linked")
    assert {n: s["id"] for n, s in linked.items()} == {"a.wav": ids["a.wav"], "b.wav": ids["b.wav"]}  # no doubles
    assert linked["a.wav"]["tags"] == ["edited while unlinked"] and linked["b.wav"]["duration"] == 2
    assert entry(client, c, "a.wav")["area"] == "linked" and entry(client, c, "a.wav")["subfolder"] == "Packs"


def test_linking_a_parent_folder_reattaches_too(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"])
    (tmp_path / "All").mkdir()
    write(tmp_path / "All" / "Sub" / "x.wav")
    link(client, tmp_path / "All" / "Sub", replace=True)
    x = by_name(client)["x.wav"]["id"]
    client.post(f"/collections/{c}/samples", json={"ids": [x]})
    link(client, tmp_path / "All", replace=True)
    assert entry(client, c, "x.wav")["area"] == "linked" and entry(client, c, "x.wav")["id"] == x
    assert entry(client, c, "x.wav")["subfolder"] == "All/Sub" and entry(client, c, "a.wav")["area"] == "detached"


def test_file_gone_from_disk_is_marked_missing(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"], ids["b.wav"], ids["up.wav"])
    (tmp_path / "Packs" / "a.wav").unlink()
    assert rescan(client)["removed"] == 1
    assert contents(client, c) == ["a.wav", "b.wav", "up.wav"]
    assert [s["missing"] for s in client.get("/samples", params={"collection": c}).json()] == [True, False, False]
    assert set(by_name(client, area="linked")) == {"b.wav"}
    assert client.get(f"/samples/{ids['a.wav']}/audio").status_code == 404
    assert client.post(f"/samples/{ids['a.wav']}/reveal").status_code == 404
    assert similar(client, ids["b.wav"], collection=c) == {"up.wav"}  # missing files are not suggested
    # the file comes back: so does the entry
    write(tmp_path / "Packs" / "a.wav")
    rescan(client)
    assert entry(client, c, "a.wav")["missing"] is False and entry(client, c, "a.wav")["area"] == "linked"


def test_removing_a_detached_entry_forgets_it(setup, tmp_path):
    client, ids = setup
    a, b = create(client, "A", ids["a.wav"]), create(client, "B", ids["a.wav"])
    unlink(client)
    client.delete(f"/collections/{a}/samples/{ids['a.wav']}")
    assert contents(client, b) == ["a.wav"]  # still needed there
    client.delete(f"/collections/{b}")
    assert client.get(f"/samples/{ids['a.wav']}").status_code == 404
    assert client.get("/tags").json() == [] and (tmp_path / "Packs" / "a.wav").exists()


def test_removing_a_linked_song_from_the_library_keeps_its_collection_entry(setup):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"])
    assert client.delete(f"/samples/{ids['a.wav']}").status_code == 204
    assert set(by_name(client, area="linked")) == {"b.wav"} and contents(client, c) == ["a.wav"]
    rescan(client)
    assert by_name(client, area="linked")["a.wav"]["id"] == ids["a.wav"]


def test_detached_song_can_be_swapped_but_not_copied(setup, tmp_path):
    client, ids = setup
    c = create(client, "Mixed", ids["a.wav"])
    copy = client.post(f"/samples/{ids['a.wav']}/copy").json()
    link(client, tmp_path / "Other", replace=True)
    assert client.post(f"/samples/{ids['a.wav']}/copy").status_code == 400
    assert entry(client, c, "a.wav")["copy_id"] == copy["id"]
    client.post(f"/collections/{c}/swap", json={"sample_id": ids["a.wav"], "with_id": copy["id"]})
    assert entry(client, c, "a.wav")["area"] == "uploads"
    assert client.get(f"/samples/{ids['a.wav']}").status_code == 404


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
