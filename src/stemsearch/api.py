"""REST API. Run with: python -m stemsearch"""

from __future__ import annotations

import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import librosa
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .analysis import EMBEDDING_DIM, analyse, load
from .collections import Collection, Collections, NameTaken
from .copier import Copier, CopyError
from .index import MemoryIndex, Sample
from .linked import MEDIA_TYPES, AlreadyLinked, FolderError, LinkedFolder, path_key, subfolder
from .migrate import migrate
from .reveal import reveal
from .uploads import FileInUse, Uploads, name_key, renamed, safe_name, suggest_name

ALLOWED = set(MEDIA_TYPES)
STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MAX_MB = 50.0
Area = Literal["uploads", "linked"]
LIBRARY = ("uploads", "linked")  # detached songs only show up in their collections
OnDuplicate = Literal["ask", "allow", "replace"]


def _max_mb() -> float:
    raw = os.environ.get("STEMSEARCH_MAX_MB", str(DEFAULT_MAX_MB))
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"STEMSEARCH_MAX_MB must be a number, got {raw!r}") from None
    if value <= 0:
        raise ValueError(f"STEMSEARCH_MAX_MB must be positive, got {raw!r}")
    return value


class TagsUpdate(BaseModel):
    tags: list[str] = Field(max_length=50, description="replaces the sample's tags; lowercased, trimmed, de-duplicated")


class FileNames(BaseModel):
    names: list[str] = Field(max_length=100_000)


class CollectionName(BaseModel):
    name: str = Field(max_length=100)


class SampleIds(BaseModel):
    ids: list[str] = Field(min_length=1, max_length=100_000)


class CopyAll(BaseModel):
    ids: list[str] | None = Field(None, max_length=100_000, description="only these linked songs; default all")
    on_duplicate: Literal["ask", "allow"] = Field(
        "ask", description='"ask" sets songs whose name exists already aside; "allow" copies them too')


class Swap(BaseModel):
    sample_id: str = Field(description="the linked song in the collection")
    with_id: str = Field(description="the sample to use instead")


class LinkFolder(BaseModel):
    path: str = Field(min_length=1, description="full path of a folder on this computer")
    replace: bool = Field(False, description="confirm replacing the folder that is linked now")


def create_app(data_dir: str | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("STEMSEARCH_DATA", "data"))
    data.mkdir(parents=True, exist_ok=True)
    migrate(data)
    index = MemoryIndex(EMBEDDING_DIM, path=data)
    collections = Collections(data / "collections.json", {s.id for s in index.filter()})
    index.on_removed = collections.discard
    uploads = Uploads(data / "uploads", index)
    linked = LinkedFolder(data, index, uploads.directory, in_collection=lambda i: bool(collections.of(i)))

    def forget_unused() -> None:
        """Detached songs only exist for their collections: drop those that are in none any more."""
        index.remove_many([s.id for s in index.filter(area="detached") if not collections.of(s.id)])

    forget_unused()  # left over if the app stopped halfway
    tmp_dir = data / "tmp"  # on the same drive as the uploads, so finished files can simply be moved
    tmp_dir.mkdir(exist_ok=True)
    copier = Copier(index, uploads, linked, tmp_dir)
    max_mb = _max_mb()
    max_bytes = int(max_mb * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        copier.close()
        linked.close()

    app = FastAPI(title="StemSearch", version=__version__, lifespan=lifespan)
    app.state.max_bytes = max_bytes

    def _analyse_upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"unsupported file type {suffix!r}; use one of {sorted(ALLOWED)}")
        with tempfile.NamedTemporaryFile(suffix=suffix, dir=tmp_dir, delete=False) as tmp:
            size = 0
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    break
                tmp.write(chunk)
        if size > max_bytes:
            Path(tmp.name).unlink(missing_ok=True)
            raise HTTPException(413, f"file larger than {max_mb:g} MB")
        try:
            a = analyse(load(tmp.name))  # analyses the first ANALYSIS_SECONDS only
            a.duration = round(librosa.get_duration(path=tmp.name), 2)  # but report the real length
            return Path(tmp.name), a
        except Exception as exc:  # librosa raises many error types for bad audio
            Path(tmp.name).unlink(missing_ok=True)
            raise HTTPException(422, f"could not read audio: {exc}") from exc

    def _audio_path(s: Sample) -> Path:
        return Path(s.path) if s.path else uploads.path(s)

    def _missing(s: Sample) -> bool:
        return not _audio_path(s).is_file()

    def _public_all(samples: list[Sample], check_files: bool = False) -> list[dict]:
        """check_files looks for every file on disk; otherwise only detached songs are checked."""
        folder = linked.folder
        # The newest copy in My Uploads of each linked file, by the path it was copied from
        copies = {path_key(s.source_path): s.id for s in index.filter(area="uploads") if s.source_path}
        return [{
            "id": s.id, "filename": s.filename, "duration": s.duration, "bpm": s.bpm, "key": s.key,
            "tags": s.tags, "area": s.area, "path": str(_audio_path(s)), "added": s.added, "source": s.source if s.area == "uploads" else None,
            "subfolder": s.source if s.area == "detached" else subfolder(folder.path, s.path)
            if folder and s.area == "linked" else None,
            "missing": (check_files or s.area == "detached") and _missing(s),
            "copy_id": copies.get(path_key(s.path)) if s.path else None,
            "collections": [{"id": c.id, "name": c.name} for c in collections.of(s.id)],
        } for s in samples]

    def _public(s: Sample) -> dict:
        return _public_all([s], check_files=True)[0]

    def _existing_audio(sample_id: str) -> tuple[Sample, Path]:
        s = index.get(sample_id)
        if s is None:
            raise HTTPException(404, "sample not found")
        path = _audio_path(s)
        if not path.is_file():
            raise HTTPException(404, "audio file not found; it may have been moved or deleted")
        return s, path

    def _check_duplicate(filename: str, on_duplicate: OnDuplicate, replace_id: str | None) -> Sample | None:
        """Decide what to do about uploads with the same name. Returns the upload to replace, if any."""
        existing = uploads.duplicates(filename)
        if on_duplicate == "replace":
            if replace_id is None:
                if len(existing) > 1:
                    raise HTTPException(400, "several uploads have this name; say which one with replace_id")
                return existing[0] if existing else None
            target = index.get(replace_id)
            if target is None or target.area != "uploads":
                raise HTTPException(404, "the upload to replace was not found")
            return target
        if existing and on_duplicate == "ask":
            raise HTTPException(409, {
                "message": f"A file called {Path(filename).stem} already exists in My Uploads.",
                "filename": filename,
                "existing": _public_all(existing),
                "suggested_name": suggest_name(filename, uploads.taken_names()),
            })
        return None

    def _hits(results):
        return [{**p, "similarity": round(score, 4)}
                for p, (_, score) in zip(_public_all([s for s, _ in results]), results)]

    @app.get("/", include_in_schema=False)
    def web_page():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health():
        counts = index.area_counts()
        areas = {area: counts[area] for area in LIBRARY}
        return {"status": "ok", "samples": sum(areas.values()), "areas": areas, "version": __version__}

    @app.post("/samples", status_code=201)
    def add_sample(file: UploadFile = File(...), tags: str = Query("", description="comma-separated"),
                   on_duplicate: OnDuplicate = Query("ask", description="what to do if the name exists already"),
                   replace_id: str | None = Query(None, description="which upload to replace"),
                   name: str | None = Query(None, max_length=200, description="save under this name instead")):
        """Copy a file into My Uploads.

        If an upload with the same name exists (ignoring extension and upper/lower case), nothing is saved
        and the answer is 409 with its details. Then send the file again with `on_duplicate=allow` to keep
        both, `on_duplicate=replace` to replace the existing one, or another `name`.
        """
        filename = renamed(file.filename or "", name)
        target = _check_duplicate(filename, on_duplicate, replace_id)
        tmp, a = _analyse_upload(file)
        try:
            if target:
                return _public(uploads.replace(target, tmp, filename, a, tags.split(",")))
            return _public(uploads.add(tmp, filename, a, tags.split(",")))
        except FileInUse as exc:
            raise HTTPException(423, str(exc)) from exc
        finally:
            tmp.unlink(missing_ok=True)

    @app.post("/uploads/check")
    def check_names(body: FileNames):
        """Which of these file names exist already, in My Uploads or earlier in the same list."""
        return _find_duplicates(body.names)

    def _find_duplicates(filenames: list[str]) -> list[dict]:
        by_key: dict[str, list[Sample]] = {}
        for s in reversed(index.filter(area="uploads")):
            by_key.setdefault(name_key(s.filename), []).append(s)
        names = [safe_name(n) for n in filenames]
        taken = set(by_key) | {name_key(n) for n in names}
        seen: set[str] = set()
        found = []
        for i, name in enumerate(names):
            key = name_key(name)
            if key in by_key or key in seen:
                suggested = suggest_name(name, taken)
                taken.add(suggested.casefold())
                found.append({"index": i, "filename": name, "suggested_name": suggested,
                              "existing": _public_all(by_key.get(key, []))})
            seen.add(key)
        return found

    @app.get("/samples")
    def list_samples(bpm_min: float | None = None, bpm_max: float | None = None,
                     key: str | None = None, tag: str | None = None, area: Area | None = None,
                     collection: str | None = Query(None, description="collection id")):
        """List samples. Songs whose folder is no longer linked are only listed with their `collection`."""
        c = _collection(collection) if collection else None
        found = index.filter(bpm_min, bpm_max, key, tag, area or (None if c else LIBRARY),
                             ids=set(c.sample_ids) if c else None)
        if c:
            order = {id_: i for i, id_ in enumerate(c.sample_ids)}
            found.sort(key=lambda s: order.get(s.id, len(order)))
        return _public_all(found, check_files=c is not None)

    @app.get("/samples/{sample_id}")
    def get_sample(sample_id: str):
        s = index.get(sample_id)
        if s is None:
            raise HTTPException(404, "sample not found")
        return _public(s)

    @app.patch("/samples/{sample_id}")
    def update_tags(sample_id: str, update: TagsUpdate):
        if any(len(t) > 50 for t in update.tags):
            raise HTTPException(422, "tags must be at most 50 characters")
        s = index.set_tags(sample_id, update.tags)
        if s is None:
            raise HTTPException(404, "sample not found")
        if s.path:
            linked.tag_memory.remember({s.path: s.tags})
        return _public(s)

    @app.get("/tags")
    def list_tags():
        return [{"tag": t, "count": n} for t, n in index.tag_counts()]

    @app.get("/samples/{sample_id}/audio")
    def get_audio(sample_id: str):
        s, path = _existing_audio(sample_id)
        return FileResponse(path, media_type=MEDIA_TYPES[path.suffix.lower()], filename=s.filename,
                            content_disposition_type="inline")

    @app.post("/samples/{sample_id}/reveal", status_code=204)
    def reveal_sample(sample_id: str):
        """Open the sample's folder in the file manager, with the file selected."""
        _, path = _existing_audio(sample_id)
        try:
            reveal(str(path))
        except OSError as exc:
            raise HTTPException(501, f"could not open a file manager: {exc}") from exc
        return Response(status_code=204)

    @app.delete("/samples/{sample_id}", status_code=204)
    def delete_sample(sample_id: str):
        """Delete an upload and its file, or drop a linked sample from the index (its file is never touched).

        A linked sample that is in a collection stays there.
        """
        s = index.get(sample_id)
        if s is None:
            raise HTTPException(404, "sample not found")
        if s.area == "linked":
            linked.drop([s])
        elif s.area == "detached":
            index.remove(sample_id)
        else:
            try:
                uploads.delete(s)
            except FileInUse as exc:
                raise HTTPException(423, str(exc)) from exc
        return Response(status_code=204)

    @app.get("/samples/{sample_id}/similar")
    def similar_to_sample(sample_id: str, k: int = Query(10, ge=1, le=100),
                          bpm_min: float | None = None, bpm_max: float | None = None,
                          key: str | None = None, tag: str | None = None, area: Area | None = None,
                          collection: str | None = Query(None, description="collection id")):
        """The samples that sound most like this one: from one area or both, and optionally one collection."""
        v = index.vector(sample_id)
        if v is None:
            raise HTTPException(404, "sample not found")
        ids = None
        if collection:  # includes songs that are not linked any more, as long as their file exists
            members = index.filter(ids=set(_collection(collection).sample_ids))
            ids = {s.id for s in members if s.area != "detached" or not _missing(s)}
        elif area is None:
            area = LIBRARY
        return _hits(index.nearest(v, k, exclude=sample_id, bpm_min=bpm_min, bpm_max=bpm_max,
                                   key=key, tag=tag, area=area, ids=ids))

    @app.post("/search")
    def search_by_audio(file: UploadFile = File(...), k: int = Query(10, ge=1, le=100)):
        tmp, a = _analyse_upload(file)
        tmp.unlink(missing_ok=True)
        return {"query": {"bpm": a.bpm, "key": a.key, "duration": a.duration},
                "results": _hits(index.nearest(a.vector, k, area=LIBRARY))}

    # ---------- collections ----------

    def _collection(collection_id: str) -> Collection:
        c = collections.get(collection_id)
        if c is None:
            raise HTTPException(404, "collection not found")
        return c

    def _summary(c: Collection) -> dict:
        areas = [s.area for s in index.filter(ids=set(c.sample_ids))]
        return {"id": c.id, "name": c.name, "samples": len(areas),
                "uploads": areas.count("uploads"), "linked": areas.count("linked"),
                "detached": areas.count("detached")}

    @app.get("/collections")
    def list_collections():
        """Every collection, alphabetically, with how many samples it has from each area.

        `detached` counts songs from a folder that is not linked any more.
        """
        return [_summary(c) for c in collections.all()]

    @app.post("/collections", status_code=201)
    def create_collection(body: CollectionName):
        try:
            return _summary(collections.create(body.name))
        except NameTaken as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.patch("/collections/{collection_id}")
    def rename_collection(collection_id: str, body: CollectionName):
        c = _collection(collection_id)
        try:
            collections.rename(c, body.name)
        except NameTaken as exc:
            raise HTTPException(409, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _summary(c)

    @app.delete("/collections/{collection_id}", status_code=204)
    def delete_collection(collection_id: str):
        """Delete a collection. Its samples stay in the library."""
        if not collections.delete(collection_id):
            raise HTTPException(404, "collection not found")
        forget_unused()
        return Response(status_code=204)

    @app.post("/collections/{collection_id}/samples")
    def add_to_collection(collection_id: str, body: SampleIds):
        c = _collection(collection_id)
        if any(index.get(i) is None for i in body.ids):
            raise HTTPException(404, "sample not found")
        collections.add(c, body.ids)
        if gone := [i for i in body.ids if index.get(i) is None]:  # its folder was unlinked at this very moment
            collections.discard(gone)
            raise HTTPException(404, "sample not found")
        return _summary(c)

    @app.delete("/collections/{collection_id}/samples/{sample_id}", status_code=204)
    def remove_from_collection(collection_id: str, sample_id: str):
        """Take a sample out of a collection. It stays in the library."""
        if not collections.remove(_collection(collection_id), sample_id):
            raise HTTPException(404, "this sample is not in the collection")
        forget_unused()
        return Response(status_code=204)

    @app.post("/collections/{collection_id}/swap")
    def swap_in_collection(collection_id: str, body: Swap):
        """Use another sample in place of one, such as your own copy of a linked song."""
        c = _collection(collection_id)
        if index.get(body.with_id) is None:
            raise HTTPException(404, "sample not found")
        if not collections.swap(c, body.sample_id, body.with_id):
            raise HTTPException(404, "this sample is not in the collection")
        forget_unused()
        return _summary(c)

    # ---------- copying from the linked folder ----------

    def _require_linked() -> None:
        if linked.folder is None:
            raise HTTPException(400, "no folder is linked, so there is nothing to copy from")

    @app.post("/samples/{sample_id}/copy", status_code=201)
    def copy_sample(sample_id: str, on_duplicate: OnDuplicate = "ask", replace_id: str | None = None,
                    name: str | None = Query(None, max_length=200)):
        """Copy a linked song into My Uploads. Duplicate names work the same as for POST /samples."""
        _require_linked()
        s, _ = _existing_audio(sample_id)
        if s.area == "uploads":
            raise HTTPException(400, "this song is in My Uploads already; only linked songs can be copied")
        if s.area == "detached":
            raise HTTPException(400, "this song's folder is not linked; link it again to copy from it")
        filename = renamed(s.filename, name)
        target = _check_duplicate(filename, on_duplicate, replace_id)
        try:
            return _public(copier.copy(s, filename, replace=target))
        except FileInUse as exc:
            raise HTTPException(423, str(exc)) from exc
        except CopyError as exc:
            raise HTTPException(409, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(500, f"could not copy the file: {exc}") from exc

    @app.post("/linked-folder/copy-all", status_code=202)
    def copy_all(body: CopyAll | None = None):
        """Copy all linked songs into My Uploads, in the background."""
        _require_linked()
        body = body or CopyAll()
        try:
            copier.start(body.ids, allow_duplicates=body.on_duplicate == "allow")
        except CopyError as exc:
            raise HTTPException(409, str(exc)) from exc
        return copy_status()

    @app.get("/linked-folder/copy-status")
    def copy_status():
        """Progress of copying. When it is done, `duplicates` lists the songs that were set aside."""
        status = copier.status()
        ids = status.pop("duplicate_ids")
        status["set_aside"] = len(ids)
        status["duplicates"] = []
        if ids and not status["copying"]:
            songs = _public_all(index.filter(ids=set(ids)))
            for d in _find_duplicates([s["filename"] for s in songs]):
                status["duplicates"].append({**d, "sample": songs[d["index"]]})
        return status

    # ---------- linked folder ----------

    def _linked() -> dict | None:
        """The linked folder, with the names of the collections that have songs from it."""
        described = linked.describe()
        if described:
            ids = [s.id for s in index.filter(area="linked")]
            described["collections"] = [c.name for c in collections.containing(ids)]
        return described

    @app.get("/linked-folder")
    def get_linked_folder():
        """The linked folder, or null."""
        return _linked()

    @app.put("/linked-folder")
    def link_folder(body: LinkFolder):
        """Link a folder and scan it, with all its subfolders, in the background.

        One folder is linked at a time. If there is one already this answers 409, unless `replace` is true.
        Replacing drops the old folder's samples from the index, except those in collections. No file is touched.
        """
        try:
            linked.link(body.path, replace_current=body.replace)
        except AlreadyLinked as exc:
            raise HTTPException(409, {"message": str(exc), "current": _linked()}) from exc
        except FolderError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _linked()

    @app.delete("/linked-folder", status_code=204)
    def unlink_folder():
        """Drop the linked folder and its samples from the index, except those in collections. The files stay on disk."""
        if not linked.unlink():
            raise HTTPException(404, "no folder is linked")
        return Response(status_code=204)

    @app.post("/linked-folder/rescan", status_code=202)
    def rescan_folder():
        """Pick up new, changed and deleted files."""
        if not linked.rescan():
            raise HTTPException(404, "no folder is linked")
        return _linked()

    @app.get("/linked-folder/scan-status")
    def scan_status():
        """Progress of the running scan, or the result of the last one. A scan is complete at done + failed = found."""
        return linked.status()

    return app


app = create_app()
