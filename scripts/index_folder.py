"""Index every audio file in a folder (for example, your sample packs).

Usage: python scripts/index_folder.py ~/Music/Samples --tags drums,loop --url http://localhost:8000
"""

import argparse
from pathlib import Path

import httpx

EXTS = {".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"}

parser = argparse.ArgumentParser()
parser.add_argument("folder")
parser.add_argument("--tags", default="")
parser.add_argument("--url", default="http://localhost:8000")
args = parser.parse_args()

files = [p for p in Path(args.folder).expanduser().rglob("*") if p.suffix.lower() in EXTS]
print(f"Indexing {len(files)} files...")
with httpx.Client(base_url=args.url, timeout=60) as client:
    for i, path in enumerate(files, 1):
        with path.open("rb") as f:
            r = client.post("/samples", params={"tags": args.tags}, files={"file": (path.name, f)})
        status = r.json() if r.is_success else r.text
        print(f"[{i}/{len(files)}] {path.name}: {status}")
