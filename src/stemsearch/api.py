"""REST API. Run with: uvicorn stemsearch.api:app --reload"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

import librosa
from fastapi import FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import __version__
from .analysis import EMBEDDING_DIM, analyse, load
from .index import MemoryIndex

MEDIA_TYPES = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".aiff": "audio/aiff",
    ".aif": "audio/aiff",
}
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


def create_app(data_dir: str | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("STEMSEARCH_DATA", "data"))
    audio_dir = data / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    index = MemoryIndex(EMBEDDING_DIM, path=data)
    max_mb = _max_mb()
    max_bytes = int(max_mb * 1024 * 1024)

    app = FastAPI(title="StemSearch", version=__version__)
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

    def _hits(results):
        return [{**asdict(s), "similarity": round(score, 4)} for s, score in results]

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
        return asdict(sample)

    @app.get("/samples")
    def list_samples(bpm_min: float | None = None, bpm_max: float | None = None,
                     key: str | None = None, tag: str | None = None):
        return [asdict(s) for s in index.filter(bpm_min, bpm_max, key, tag)]

    @app.get("/samples/{sample_id}")
    def get_sample(sample_id: str):
        s = index.get(sample_id)
        if s is None:
            raise HTTPException(404, "sample not found")
        return asdict(s)

    def _audio_path(sample_id: str) -> Path | None:
        return next((p for p in audio_dir.glob(f"{sample_id}.*") if p.suffix.lower() in ALLOWED), None)

    @app.patch("/samples/{sample_id}")
    def update_tags(sample_id: str, update: TagsUpdate):
        if any(len(t) > 50 for t in update.tags):
            raise HTTPException(422, "tags must be at most 50 characters")
        s = index.set_tags(sample_id, update.tags)
        if s is None:
            raise HTTPException(404, "sample not found")
        return asdict(s)

    @app.get("/tags")
    def list_tags():
        return [{"tag": t, "count": n} for t, n in index.tag_counts()]

    @app.get("/samples/{sample_id}/audio")
    def get_audio(sample_id: str):
        s = index.get(sample_id)
        path = _audio_path(sample_id) if s else None
        if path is None:
            raise HTTPException(404, "audio not found")
        return FileResponse(path, media_type=MEDIA_TYPES[path.suffix.lower()], filename=s.filename,
                            content_disposition_type="inline")

    @app.delete("/samples/{sample_id}", status_code=204)
    def delete_sample(sample_id: str):
        if not index.remove(sample_id):
            raise HTTPException(404, "sample not found")
        if (path := _audio_path(sample_id)) is not None:
            path.unlink(missing_ok=True)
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

    return app


app = create_app()
