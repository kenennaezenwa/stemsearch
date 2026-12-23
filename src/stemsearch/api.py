"""REST API. Run with: uvicorn stemsearch.api:app --reload"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Query, UploadFile

from . import __version__
from .analysis import EMBEDDING_DIM, analyse, load
from .index import MemoryIndex

ALLOWED = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}
MAX_BYTES = 20 * 1024 * 1024


def create_app(data_dir: str | None = None) -> FastAPI:
    data = Path(data_dir or os.environ.get("STEMSEARCH_DATA", "data"))
    audio_dir = data / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    index = MemoryIndex(EMBEDDING_DIM, path=data)

    app = FastAPI(title="StemSearch", version=__version__)

    def _analyse_upload(file: UploadFile):
        suffix = Path(file.filename or "").suffix.lower()
        if suffix not in ALLOWED:
            raise HTTPException(415, f"unsupported file type {suffix!r}; use one of {sorted(ALLOWED)}")
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            size = 0
            while chunk := file.file.read(1 << 20):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "file larger than 20 MB")
                tmp.write(chunk)
        try:
            return Path(tmp.name), analyse(load(tmp.name))
        except Exception as exc:  # librosa raises many error types for bad audio
            Path(tmp.name).unlink(missing_ok=True)
            raise HTTPException(422, f"could not read audio: {exc}") from exc

    def _hits(results):
        return [{**asdict(s), "similarity": round(score, 4)} for s, score in results]

    @app.get("/health")
    def health():
        return {"status": "ok", "samples": len(index), "version": __version__}

    @app.post("/samples", status_code=201)
    def add_sample(file: UploadFile = File(...), tags: str = Query("", description="comma-separated")):
        tmp, a = _analyse_upload(file)
        sample = index.add(file.filename, a.duration, a.bpm, a.key, a.vector,
                           tags=[t.strip().lower() for t in tags.split(",") if t.strip()])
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
