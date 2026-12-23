"""Upload every audio file in a folder (for example, a sample pack) to My Uploads.

Files whose name exists already are skipped, unless you pass --allow-duplicates.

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
parser.add_argument("--allow-duplicates", action="store_true")
args = parser.parse_args()

files = [p for p in Path(args.folder).expanduser().rglob("*") if p.suffix.lower() in EXTS]
print(f"Indexing {len(files)} files...")
params = {"tags": args.tags, "on_duplicate": "allow" if args.allow_duplicates else "ask"}
with httpx.Client(base_url=args.url, timeout=60) as client:
    for i, path in enumerate(files, 1):
        with path.open("rb") as f:
            r = client.post("/samples", params=params, files={"file": (path.name, f)})
        if r.status_code == 409:
            status = f"skipped: {r.json()['detail']['message']}"
        else:
            status = r.json() if r.is_success else r.text
        print(f"[{i}/{len(files)}] {path.name}: {status}")
