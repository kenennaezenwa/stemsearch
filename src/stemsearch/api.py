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
from .index import MemoryIndex, Sample
from .linked import MEDIA_TYPES, AlreadyLinked, FolderError, LinkedFolder, subfolder
from .migrate import migrate
from .reveal import reveal
from .uploads import FileInUse, Uploads, name_key, renamed, safe_name, suggest_name

ALLOWED = set(MEDIA_TYPES)
STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MAX_MB = 50.0
Area = Literal["uploads", "linked"]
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


class LinkFolder(BaseModel):
    path: str = Field(min_length=1, description="full path of a folder on this computer")
    replace: bool = Field(False, description="confirm replacing the folder that is linked now")


def create_app(data_dir: str | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("STEMSEARCH_DATA", "data"))
    data.mkdir(parents=True, exist_ok=True)
    migrate(data)
    index = MemoryIndex(EMBEDDING_DIM, path=data)
    uploads = Uploads(data / "uploads", index)
    linked = LinkedFolder(data, index, uploads.directory)
    tmp_dir = data / "tmp"  # on the same drive as the uploads, so finished files can simply be moved
    tmp_dir.mkdir(exist_ok=True)
    max_mb = _max_mb()
    max_bytes = int(max_mb * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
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
        return Path(s.path) if s.area == "linked" else uploads.path(s)

    def _public(s: Sample) -> dict:
        folder = linked.folder if s.area == "linked" else None
        return {
            "id": s.id, "filename": s.filename, "duration": s.duration, "bpm": s.bpm, "key": s.key,
            "tags": s.tags, "area": s.area, "path": str(_audio_path(s)), "added": s.added,
            "subfolder": subfolder(folder.path, s.path) if folder else None,
        }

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
                "existing": [_public(s) for s in existing],
                "suggested_name": suggest_name(filename, uploads.taken_names()),
            })
        return None

    def _hits(results):
        return [{**_public(s), "similarity": round(score, 4)} for s, score in results]

    @app.get("/", include_in_schema=False)
    def web_page():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health():
        return {"status": "ok", "samples": len(index), "areas": {
            "uploads": 0, "linked": 0, **index.area_counts()}, "version": __version__}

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
        by_key: dict[str, list[Sample]] = {}
        for s in reversed(index.filter(area="uploads")):
            by_key.setdefault(name_key(s.filename), []).append(s)
        names = [safe_name(n) for n in body.names]
        taken = set(by_key) | {name_key(n) for n in names}
        seen: set[str] = set()
        found = []
        for i, name in enumerate(names):
            key = name_key(name)
            if key in by_key or key in seen:
                suggested = suggest_name(name, taken)
                taken.add(suggested.casefold())
                found.append({"index": i, "filename": name, "suggested_name": suggested,
                              "existing": [_public(s) for s in by_key.get(key, [])]})
            seen.add(key)
        return found

    @app.get("/samples")
    def list_samples(bpm_min: float | None = None, bpm_max: float | None = None,
                     key: str | None = None, tag: str | None = None, area: Area | None = None):
        return [_public(s) for s in index.filter(bpm_min, bpm_max, key, tag, area)]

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
        if s.area == "linked":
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
        """Delete an upload and its file, or drop a linked sample from the index (its file is never touched)."""
        s = index.get(sample_id)
        if s is None:
            raise HTTPException(404, "sample not found")
        if s.area == "linked":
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
                          key: str | None = None, tag: str | None = None):
        v = index.vector(sample_id)
        if v is None:
            raise HTTPException(404, "sample not found")
        return _hits(index.nearest(v, k, exclude=sample_id, bpm_min=bpm_min,
                                   bpm_max=bpm_max, key=key, tag=tag))

    @app.post("/search")
    def search_by_audio(file: UploadFile = File(...), k: int = Query(10, ge=1, le=100)):
        tmp, a = _analyse_upload(file)
        tmp.unlink(missing_ok=True)
        return {"query": {"bpm": a.bpm, "key": a.key, "duration": a.duration},
                "results": _hits(index.nearest(a.vector, k))}

    # ---------- linked folder ----------

    @app.get("/linked-folder")
    def get_linked_folder():
        """The linked folder, or null."""
        return linked.describe()

    @app.put("/linked-folder")
    def link_folder(body: LinkFolder):
        """Link a folder and scan it, with all its subfolders, in the background.

        One folder is linked at a time. If there is one already this answers 409, unless `replace` is true.
        Replacing drops the old folder's samples from the index; its files are not touched.
        """
        try:
            linked.link(body.path, replace_current=body.replace)
        except AlreadyLinked as exc:
            raise HTTPException(409, {"message": str(exc), "current": linked.describe()}) from exc
        except FolderError as exc:
            raise HTTPException(400, str(exc)) from exc
        return linked.describe()

    @app.delete("/linked-folder", status_code=204)
    def unlink_folder():
        """Drop the linked folder and its samples from the index. The files stay on disk."""
        if not linked.unlink():
            raise HTTPException(404, "no folder is linked")
        return Response(status_code=204)

    @app.post("/linked-folder/rescan", status_code=202)
    def rescan_folder():
        """Pick up new, changed and deleted files."""
        if not linked.rescan():
            raise HTTPException(404, "no folder is linked")
        return linked.describe()

    @app.get("/linked-folder/scan-status")
    def scan_status():
        """Progress of the running scan, or the result of the last one. A scan is complete at done + failed = found."""
        return linked.status()

    return app


app = create_app()
