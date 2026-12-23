"""Convert data saved before My Uploads and the Linked Folder were separate areas."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .index import write_atomic
from .linked import TagMemory, auto_tags, subfolder
from .uploads import safe_name


def migrate(data: Path) -> None:
    old_folders, old_audio = data / "folders.json", data / "audio"
    if not old_folders.exists() and not (old_audio.is_dir() and any(old_audio.iterdir())):
        return

    backup = data / "backup-before-two-areas"
    if not backup.exists():
        backup.mkdir()
        for name in ("samples.json", "index.npz", "folders.json"):
            if (data / name).exists():
                shutil.copy2(data / name, backup / name)

    samples_file = data / "samples.json"
    samples = json.loads(samples_file.read_text(encoding="utf-8")) if samples_file.exists() else []
    folders = json.loads(old_folders.read_text(encoding="utf-8")) if old_folders.exists() else []

    # Uploads: audio/<id>.wav becomes uploads/<id>/<original name>.wav
    for s in samples:
        if s.get("folder_id"):
            continue
        old = old_audio / f"{s['id']}{Path(s['filename']).suffix.lower()}"
        s["filename"] = safe_name(s["filename"])
        new = data / "uploads" / s["id"] / s["filename"]
        if old.exists():
            new.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(old, new)
        if new.exists() and not s.get("added"):
            added = datetime.fromtimestamp(new.stat().st_mtime, timezone.utc)
            s["added"] = added.isoformat(timespec="seconds")
    if samples:
        write_atomic(samples_file, json.dumps(samples).encode())
    if old_audio.is_dir():
        if any(old_audio.iterdir()):  # files the index did not know about: keep them, out of the way
            old_audio.rename(data / "audio-not-in-library")
        else:
            old_audio.rmdir()

    # Folders: only one can be linked now, so keep the first. Edited tags are remembered for all of them.
    roots = {f["id"]: f["path"] for f in folders}
    edited = {s["path"]: s["tags"] for s in samples if s.get("folder_id") in roots
              and s["tags"] != auto_tags(subfolder(roots[s["folder_id"]], s["path"]))}
    if edited:
        TagMemory(data / "linked_tags.json").remember(edited)
    if folders:
        write_atomic(data / "linked_folder.json", json.dumps(folders[0]).encode())
    old_folders.unlink(missing_ok=True)
