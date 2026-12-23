# StemSearch

**StemSearch: content-based search for your own sample library.**

StemSearch indexes the audio on your machine (your own uploads, plus any folder you link, such as an FL Studio projects directory) and lets you find sounds by how they *sound*, not just by file name. Each sample is analysed once for tempo, musical key and a 64-dimensional audio fingerprint (timbre, harmony and rhythm features), so you can pick any sample and instantly retrieve the most similar ones across your library, then narrow the results by BPM, key or your own tags. Everything runs locally: linked folders are indexed in place and never modified.

![tests](https://github.com/kenennaezenwa/stemsearch/actions/workflows/ci.yml/badge.svg)

I make music in FL Studio, and I built this because digging through thousands of one-shots and loops to find "something like this, but at 140 BPM in A minor" takes longer than making the track.

## The three areas

### My Uploads

![The My Uploads tab, with the Similar to panel open next to the song list](docs/screenshots/my-uploads.png)
*My Uploads: files you add, with "Find similar" ranking the closest matches from both areas.*

Files you upload are copied into StemSearch's own folder (`data/uploads/<id>/<original name>`). Only you can delete them, after an "Are you sure?". Nothing you do with the linked folder ever touches them.

If a name exists already (ignoring extension and upper/lower case), StemSearch asks whether to upload it anyway, replace the existing file, or rename the new one. For several files you get one list, with "Upload all anyway", "Skip duplicates" or "Choose one by one".

### Linked Folder

![The Linked Folder tab, showing the linked path, its songs, subfolders and tags](docs/screenshots/linked-folder.png)
*Linked Folder: a folder you already have, indexed in place with all its subfolders.*

Paste a folder path to link it. One folder is linked at a time, and its files are never copied, moved or changed.

- It is scanned in the background on several CPU cores. A rescan only analyses new and changed files, and drops deleted ones.
- Folder names become tags: a file in `Packs/Drums/Kicks` is tagged `drums` and `kicks`. Generic names such as "samples" and "packs" are ignored.
- Tags you edit are remembered by file path, so they come back if you link the same folder again later.
- **Copy to My Uploads**, for one song or for all of them, makes copies that stay whatever happens to the folder.

### Collections

![The Collections tab, showing one collection with songs from both areas](docs/screenshots/collections.png)
*Collections: named lists that mix songs from both areas.*

A song can be in several collections, and each entry shows where it comes from. Creating, renaming or deleting a collection changes nothing on disk.

- **Entries are permanent.** A linked song keeps its path, analysis and tags in the collection after you unlink or replace the folder. As long as the file is on your disk, you can still play it and search from it.
- If the file itself is gone, the entry is greyed out as "File missing" and you can remove it.
- Link the folder again and its songs are re-attached to their entries.
- If you copied a linked song to My Uploads, **Use my copy** switches the entry to your copy.

Deleting an upload does remove it from its collections, because its file is deleted too.

## Features

- **Find similar:** rank samples by how close they sound to any sample you pick. Search My Uploads, the Linked Folder or both, or only one collection.
- **Filter** by BPM range, key and tag, on their own or combined with similarity.
- **Tag anywhere:** the same tag picker while preparing uploads, in every list and in the similar results.
- **Get it into your DAW:** play samples in the page, then use **Show in folder** or **Copy path**.
- **Formats:** WAV, MP3, FLAC, OGG and AIFF (`.aiff`, `.aif`). Your browser may not be able to play AIFF, but it is indexed and searchable.
- **REST API** for everything the page does, with interactive docs at `/docs`.

## Install and run

You need Python 3.10 or newer.

```bash
git clone https://github.com/kenennaezenwa/stemsearch && cd stemsearch
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m stemsearch
```

Then open http://localhost:8000. Upload some files, or link a folder.

The server only listens on `127.0.0.1`, so nothing else on your network can reach it. Use `--port 9000` for another port, or `--reload` to restart on code changes during development.

| Env var | Default | What it does |
| --- | --- | --- |
| `STEMSEARCH_DATA` | `data` | Where the index, uploads and collections are stored |
| `STEMSEARCH_MAX_MB` | `50` | Largest upload accepted, in MB |
| `STEMSEARCH_WORKERS` | CPU cores − 1, at most 8 | Processes used to analyse files during a scan |

To upload a whole folder from the command line while the server runs: `python scripts/index_folder.py ~/Music/Samples/Drums --tags drums`.

Data from earlier versions is converted on the first start, with a backup in `data/backup-before-two-areas`.

## How it works

```
audio file ──► librosa ──► BPM, key, 64-d fingerprint ──► index (NumPy, saved to disk)
                                                            │
picked sample ──► its fingerprint ──► cosine similarity ◄───┘ ──► scope and filters ──► ranked results
```

Each file is analysed once, from its first 30 seconds at 22,050 Hz mono, so long files stay fast. The reported duration is the full length.

- **BPM:** the median tempo estimated from the onset-strength envelope.
- **Key:** the average chromagram, matched against the 24 Krumhansl–Schmuckler major and minor key profiles.
- **Fingerprint:** 64 numbers that describe the sound:

| Features | Numbers | What they capture |
| --- | --- | --- |
| MFCC, mean and spread | 40 | Timbre |
| Chroma, mean | 12 | Harmony |
| Spectral contrast, mean | 7 | Peaks against noise, across the spectrum |
| Spectral centroid, mean and spread | 2 | Brightness |
| Zero-crossing rate, and onset strength mean and spread | 3 | Noisiness and rhythm |

Each fingerprint is standardised (its 64 values are shifted to mean 0 and scaled to spread 1), then scaled to length 1. The similarity of two samples is the cosine of the angle between their fingerprints, which is then just a dot product. One matrix multiplication compares a sample with the whole library, and the scope and filters are applied to the ranking.

## API

Interactive docs are at http://localhost:8000/docs while the server runs.

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Status and number of samples in each area |
| POST | `/samples?tags=drums,loop` | Copy a sample into My Uploads and analyse it |
| POST | `/uploads/check` | Which of `{"names": [...]}` exist already in My Uploads |
| GET | `/samples?area=uploads&bpm_min=120&bpm_max=130&key=A minor&tag=drums` | List samples matching filters (`area`: `uploads` or `linked`; `collection`: a collection id, which also lists its songs that are no longer linked) |
| GET | `/samples/{id}` | One sample's details |
| GET | `/samples/{id}/audio` | Stream the audio from its original location (supports seeking) |
| POST | `/samples/{id}/reveal` | Open the file's folder in Explorer or Finder, with the file selected |
| DELETE | `/samples/{id}` | Delete an upload and its file, or drop a linked sample from the index (never its file; collections keep it) |
| PATCH | `/samples/{id}` | Replace a sample's tags: `{"tags": ["beat", "dark"]}` |
| GET | `/tags` | Every tag with its sample count, alphabetical |
| GET | `/samples/{id}/similar?k=10&area=uploads` | Most similar samples (same optional filters as `/samples`, including `area` and `collection`) |
| POST | `/search?k=10` | Upload a clip and find the closest samples |
| GET | `/collections` | Every collection with its number of samples: `uploads`, `linked` and `detached` (folder no longer linked) |
| POST | `/collections` | Create one: `{"name": "Ideas"}` |
| PATCH | `/collections/{id}` | Rename it: `{"name": "Best ideas"}` |
| DELETE | `/collections/{id}` | Delete it (its samples stay) |
| POST | `/collections/{id}/samples` | Add samples: `{"ids": ["..."]}` |
| DELETE | `/collections/{id}/samples/{sample_id}` | Take a sample out |
| POST | `/collections/{id}/swap` | Use another sample in place of one: `{"sample_id": "...", "with_id": "..."}` |
| POST | `/samples/{id}/copy` | Copy a linked song to My Uploads (same duplicate options as `POST /samples`) |
| POST | `/linked-folder/copy-all` | Copy all linked songs in the background. Optional: `{"ids": [...], "on_duplicate": "allow"}` |
| GET | `/linked-folder/copy-status` | Copy progress, then the songs set aside because their name exists |
| GET | `/linked-folder` | The linked folder with its sample count, or `null` |
| PUT | `/linked-folder` | Link a folder and scan it: `{"path": "/full/path"}`. 409 if one is linked already, unless `"replace": true` |
| DELETE | `/linked-folder` | Unlink it (files stay on disk, collections keep their songs) |
| POST | `/linked-folder/rescan` | Pick up new, changed and deleted files |
| GET | `/linked-folder/scan-status` | Scan progress: files found, done and failed, and the current file |

`POST /samples` and `POST /samples/{id}/copy` answer `409 Conflict` if the name exists in My Uploads, with the existing samples and a `suggested_name`. Send the request again with `on_duplicate=allow`, `on_duplicate=replace` (plus `replace_id` if several have that name) or `name=...`.

## Tests and CI

```bash
pytest --cov=stemsearch
```

The tests use synthetic audio with known answers, such as drum loops at a set BPM and chord progressions in a set key. They run against temporary folders, never your own library. They cover the analysis, similarity search and scope, folder scans with real worker processes, uploads and duplicate names, copying, collections, and converting old data.

[GitHub Actions](.github/workflows/ci.yml) runs the full suite with coverage on every push and pull request, on Ubuntu with Python 3.12.

## Docker

```bash
docker build -t stemsearch .
docker run -p 127.0.0.1:8000:8000 -v $(pwd)/data:/data stemsearch
```

Keep the `127.0.0.1:` part: it stops other computers on your network from reaching the server. To link a folder in Docker, mount it too (`-v ~/Music/Packs:/packs:ro`) and link `/packs`. "Show in folder" does not work from inside a container.

## Roadmap

- [ ] **Benchmark:** measure retrieval quality (precision@10) on a labelled, openly licensed dataset (for example FreeSound or the NSynth instrument families)
- [ ] **Learned embeddings:** swap the hand-built fingerprint for CLAP embeddings, and add **text search** ("dark atmospheric pad")
- [ ] **PostgreSQL + pgvector** backend for scale, with Docker Compose
- [x] Simple web front end
- [ ] **Deploy** to a public URL
- [ ] Load test with Locust and report p95 search latency

## License

MIT
