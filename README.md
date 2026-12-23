# StemSearch

![tests](https://github.com/kenennaezenwa/stemsearch/actions/workflows/ci.yml/badge.svg)

**A search engine for music samples and loops.** Link your sample folder, or upload files. Then find sounds that are *similar* to one you like, or filter by tempo and key, instead of scrolling through folders.

![StemSearch web page: a sample library with BPM, key and tags, and a "Similar to" panel ranking the closest matches](docs/screenshot.png)
*Find similar: pick a loop and get the closest matches from your library, ranked by sound, with BPM, key and tags.*

I make music in FL Studio, and I built this because digging through thousands of one-shots and loops to find "something like this, but at 140 BPM in A minor" takes longer than making the track.

## What it does

- **Two areas, kept apart:** *My Uploads* holds copies that belong to StemSearch; the *Linked Folder* indexes a folder you already have, in place, with all its subfolders.
- **Analyses every sample:** estimates BPM, musical key and a 64-number "sound fingerprint" (timbre, harmony, brightness, rhythm).
- **Find similar:** the samples whose fingerprints are closest (cosine similarity) to a sample you pick, or to a clip you upload. Search My Uploads, the Linked Folder or both, and optionally only one collection.
- **Collections:** named lists that mix songs from both areas.
- **Filter:** by BPM range, key and your own tags, on their own or combined with similarity.
- **REST API** with interactive docs at `/docs`.

## Quick start

```bash
git clone https://github.com/kenennaezenwa/stemsearch && cd stemsearch
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m stemsearch
```

The server only listens on `127.0.0.1`, so nothing else on your network can reach it. (For development, `python -m stemsearch --reload` restarts on code changes.)

Open http://localhost:8000 for the web page: drop files into **My Uploads**, or paste a folder path under **Linked Folder**. Then filter by BPM, key and tag, play samples, click **Find similar** on any of them, and use **Show in folder** or **Copy path** to get the file into your DAW. The interactive API docs are at http://localhost:8000/docs.

### My Uploads and the Linked Folder

| | My Uploads | Linked Folder |
| --- | --- | --- |
| Where the audio lives | Copied into `data/uploads/<id>/<original name>` | Stays in your own folder; nothing is copied, moved or changed |
| How many | As many files as you like | One folder at a time, including its subfolders |
| Who removes files | Only you, after "Are you sure?" | StemSearch never deletes them; it only drops them from the index |

Both accept `.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff` and `.aif`. Rescanning, replacing or unlinking the folder never touches My Uploads.

```bash
curl -X PUT http://localhost:8000/linked-folder -H "Content-Type: application/json" -d '{"path": "/Users/me/Music/Packs"}'
curl http://localhost:8000/linked-folder/scan-status
```

- The folder is scanned in the background, on several CPU cores.
- Folder names become tags: a file in `Packs/Drums/Kicks` is tagged `drums` and `kicks`. Generic names such as "samples", "packs" and "audio" are ignored.
- A rescan only analyses new and changed files (by size and modified time), and drops deleted ones.
- Linking another folder replaces the current one, after a confirmation. Tags you edited are remembered by file path, so they come back if you link the same folder again.

#### Files with the same name

Duplicate names are allowed in My Uploads, with a heads-up first. If you upload `kick 1.mp3` and `Kick 1.wav` exists (extension and upper/lower case are ignored), you can upload it anyway, replace the existing file, or rename the new one. For several files you get one list, with "Upload all anyway", "Skip duplicates" or "Choose one by one".

Each upload has its own subfolder, so files never overwrite each other. Lists show the subfolder or upload date under each name, so you can tell duplicates apart. Replacing a file keeps its tags unless you enter new ones.

In the API, `POST /samples` answers `409 Conflict` with the existing samples and a `suggested_name`. Send the file again with `on_duplicate=allow`, `on_duplicate=replace` (plus `replace_id` if several have that name) or `name=...`.

To upload a whole folder from the command line: `python scripts/index_folder.py ~/Music/Samples/Drums --tags drums`.

Data from earlier versions is converted on the first start, with a backup in `data/backup-before-two-areas`. If you had several folders, the first one stays linked.

### Tags

Edit tags wherever you see a song: while preparing an upload, in My Uploads, in the Linked Folder, in a collection, or in the similar results. Click the tags to open the picker, then type or click any tag you already use (sorted alphabetically). Linked songs start with tags from their folder names.

### Copy from the Linked Folder to My Uploads

Each linked song has a **Copy to My Uploads** button, and the Linked Folder tab has **Copy all to My Uploads**. Copies keep their tags and analysis, and stay in My Uploads whatever happens to the linked folder later. "Copy all" shows its progress, sets songs whose name exists already aside, and then asks about them once: copy all anyway, skip duplicates, or choose one by one. These options only appear while a folder is linked.

### Collections

A collection is a named list of songs, for example "Afrobeats ideas". It can mix songs from both areas, and a song can be in several collections. Each entry shows which area it comes from.

- Collections only exist in StemSearch. Creating, renaming or deleting one changes nothing on disk and never deletes a song.
- If you replace or unlink the linked folder, or a linked file is gone at the next rescan, those songs are removed from your collections. The confirmation tells you how many collections are affected.
- If you copy a linked song to My Uploads, collections keep the linked version. Click **Use my copy** next to a song in a collection to switch it.
- If the linked folder can't be found at all, for example because a drive is not plugged in, everything is kept.

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Status and number of indexed samples |
| POST | `/samples?tags=drums,loop` | Copy a sample into My Uploads and analyse it |
| POST | `/uploads/check` | Which of `{"names": [...]}` exist already in My Uploads |
| GET | `/samples?area=uploads&bpm_min=120&bpm_max=130&key=A minor&tag=drums` | List samples matching filters (`area`: `uploads` or `linked`; `collection`: a collection id) |
| GET | `/samples/{id}` | One sample's details |
| GET | `/samples/{id}/audio` | Stream the audio from its original location (supports seeking) |
| POST | `/samples/{id}/reveal` | Open the file's folder in Explorer or Finder, with the file selected |
| DELETE | `/samples/{id}` | Delete an upload and its file, or drop a linked sample from the index (never its file) |
| PATCH | `/samples/{id}` | Replace a sample's tags: `{"tags": ["beat", "dark"]}` |
| GET | `/tags` | Every tag with its sample count, alphabetical |
| GET | `/samples/{id}/similar?k=10&area=uploads` | Most similar samples (same optional filters as `/samples`, including `area` and `collection`) |
| POST | `/search?k=10` | Upload a clip and find the closest samples |
| GET | `/collections` | Every collection with its number of samples from each area |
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
| DELETE | `/linked-folder` | Unlink it (files stay on disk) |
| POST | `/linked-folder/rescan` | Pick up new, changed and deleted files |
| GET | `/linked-folder/scan-status` | Scan progress: files found, done and failed, and the current file |

### Configuration

| Env var | Default | What it does |
| --- | --- | --- |
| `STEMSEARCH_DATA` | `data` | Where the index and uploaded audio are stored |
| `STEMSEARCH_MAX_MB` | `50` | Largest upload accepted, in MB |
| `STEMSEARCH_WORKERS` | CPU cores − 1, at most 8 | Processes used to analyse files during a scan |

Only the first 30 seconds of each file are analysed, which keeps long files fast. The reported duration is still the file's full length.

## How it works

```
file ────► librosa analysis ──► BPM, key, 64-d fingerprint ──► index (NumPy, saved to disk)
                                                                   │
query sample or clip ──► fingerprint ──► cosine similarity + filters ┘──► ranked results
```

- **BPM:** onset-strength envelope and tempo estimation (librosa).
- **Key:** average chromagram correlated with Krumhansl–Schmuckler major and minor key profiles.
- **Fingerprint:** MFCC mean and spread (timbre), chroma (harmony), spectral contrast, centroid, zero-crossing rate and onset statistics. Standardised and L2-normalised so a dot product is cosine similarity.

## Testing

Tests use synthetic audio with known answers: drum loops at a set BPM and chord progressions in a set key.

```bash
pytest --cov=stemsearch
```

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
