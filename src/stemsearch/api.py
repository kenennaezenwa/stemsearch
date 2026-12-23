"""REST API. Run with: python -m stemsearch"""

from __future__ import annotations

import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path

import librosa
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .analysis import EMBEDDING_DIM, analyse, load
from .index import MemoryIndex, Sample
from .library import MEDIA_TYPES, FolderConflict, FolderError, Library, subfolder
from .reveal import reveal

ALLOWED = set(MEDIA_TYPES)
STATIC_DIR = Path(__file__).parent / "static"
DEFAULT_MAX_MB = 50.0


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


class FolderAdd(BaseModel):
    path: str = Field(min_length=1, description="full path of a folder on this computer")


def create_app(data_dir: str | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("STEMSEARCH_DATA", "data"))
    audio_dir = data / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    index = MemoryIndex(EMBEDDING_DIM, path=data)
    library = Library(data, index, exclude=audio_dir)
    max_mb = _max_mb()
    max_bytes = int(max_mb * 1024 * 1024)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        library.close()

    app = FastAPI(title="StemSearch", version=__version__, lifespan=lifespan)
    app.state.max_bytes = max_bytes

    def _analyse_upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"unsupported file type {suffix!r}; use one of {sorted(ALLOWED)}")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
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
        """The original file for folder samples, the stored copy for uploads."""
        return Path(s.path) if s.path else (audio_dir / f"{s.id}{Path(s.filename).suffix.lower()}").absolute()

    def _public(s: Sample) -> dict:
        folder = library.get(s.folder_id) if s.folder_id else None
        return {
            "id": s.id, "filename": s.filename, "duration": s.duration, "bpm": s.bpm, "key": s.key,
            "tags": s.tags, "path": str(_audio_path(s)), "folder_id": s.folder_id,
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

    def _hits(results):
        return [{**_public(s), "similarity": round(score, 4)} for s, score in results]

    @app.get("/", include_in_schema=False)
    def web_page():
        return FileResponse(STATIC_DIR / "index.html", media_type="text/html")

    @app.get("/health")
    def health():
        return {"status": "ok", "samples": len(index), "version": __version__}

    @app.post("/samples", status_code=201)
    def add_sample(file: UploadFile = File(...), tags: str = Query("", description="comma-separated")):
        tmp, a = _analyse_upload(file)
        sample = index.add(file.filename, a.duration, a.bpm, a.key, a.vector,
                           tags=tags.split(","))
        shutil.move(tmp, audio_dir / f"{sample.id}{tmp.suffix}")
        return _public(sample)

    @app.get("/samples")
    def list_samples(bpm_min: float | None = None, bpm_max: float | None = None,
                     key: str | None = None, tag: str | None = None):
        return [_public(s) for s in index.filter(bpm_min, bpm_max, key, tag)]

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
        """Remove a sample. Only uploaded copies are deleted from disk, never files in library folders."""
        s = index.get(sample_id)
        if s is None or not index.remove(sample_id):
            raise HTTPException(404, "sample not found")
        if s.path is None:
            _audio_path(s).unlink(missing_ok=True)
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

    # ---------- library folders ----------

    def _folder(folder_id: str) -> dict | None:
        return next((f for f in library.describe() if f["id"] == folder_id), None)

    @app.post("/folders", status_code=201)
    def add_folder(body: FolderAdd):
        """Add a folder and start scanning it, with all its subfolders, in the background."""
        try:
            folder = library.add(body.path)
        except FolderConflict as exc:
            raise HTTPException(409, str(exc)) from exc
        except FolderError as exc:
            raise HTTPException(400, str(exc)) from exc
        return _folder(folder.id)

    @app.get("/folders")
    def list_folders():
        return library.describe()

    @app.get("/folders/scan-status")
    def scan_status():
        """Progress of the running scan, or the result of the last one. A scan is complete at done + failed = found."""
        return library.status()

    @app.post("/folders/{folder_id}/rescan", status_code=202)
    def rescan_folder(folder_id: str):
        """Pick up new, changed and deleted files."""
        if library.rescan(folder_id) is None:
            raise HTTPException(404, "folder not found")
        return _folder(folder_id)

    @app.delete("/folders/{folder_id}", status_code=204)
    def remove_folder(folder_id: str):
        """Remove a folder and its samples from the index. The files stay on disk."""
        if not library.remove(folder_id):
            raise HTTPException(404, "folder not found")
        return Response(status_code=204)

    return app


app = create_app()
