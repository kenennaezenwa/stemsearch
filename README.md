# StemSearch

![tests](https://github.com/kenennaezenwa/stemsearch/actions/workflows/ci.yml/badge.svg)

**A search engine for music samples and loops.** Point it at your sample folders once. Then find sounds that are *similar* to one you like, or filter by tempo and key, instead of scrolling through folders.

![StemSearch web page: a sample library with BPM, key and tags, and a "Similar to" panel ranking the closest matches](docs/screenshot.png)
*Find similar: pick a loop and get the closest matches from your library, ranked by sound, with BPM, key and tags.*

I make music in FL Studio, and I built this because digging through thousands of one-shots and loops to find "something like this, but at 140 BPM in A minor" takes longer than making the track.

## What it does

- **Indexes the folders you already have:** scans them with all their subfolders, without copying or moving anything, and tags samples from folder names.
- **Analyses every sample:** estimates BPM, musical key and a 64-number "sound fingerprint" (timbre, harmony, brightness, rhythm).
- **Find similar:** the samples whose fingerprints are closest (cosine similarity) to a sample you pick, or to a clip you upload.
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

Open http://localhost:8000 for the web page: paste a folder path and click **Add folder**. Then filter by BPM, key and tag, play samples, click **Find similar** on any of them, and use **Show in folder** or **Copy path** to get the file into your DAW. You can also upload files instead. The interactive API docs are at http://localhost:8000/docs.

### Index your sample folders

Add folders on the web page or through the API. Files are indexed in place: nothing is copied, moved or changed.

```bash
curl -X POST http://localhost:8000/folders -H "Content-Type: application/json" -d '{"path": "/Users/me/Music/Packs"}'
curl http://localhost:8000/folders/scan-status
```

- Every subfolder is scanned for `.wav`, `.mp3`, `.flac`, `.ogg`, `.aiff` and `.aif` files, in the background and on several CPU cores.
- Folder names become tags: a file in `Packs/Drums/Kicks` is tagged `drums` and `kicks`. Generic names such as "samples", "packs" and "audio" are ignored.
- A rescan only analyses new and changed files (by size and modified time), and drops deleted ones. Tags you edited are kept.
- Adding a folder that contains one you already added merges the two.

To upload copies instead, for example to a server in Docker, use `python scripts/index_folder.py ~/Music/Samples/Drums --tags drums`.

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Status and number of indexed samples |
| POST | `/samples?tags=drums,loop` | Upload and analyse a sample |
| GET | `/samples?bpm_min=120&bpm_max=130&key=A minor&tag=drums` | List samples matching filters |
| GET | `/samples/{id}` | One sample's details |
| GET | `/samples/{id}/audio` | Stream the audio from its original location (supports seeking) |
| POST | `/samples/{id}/reveal` | Open the file's folder in Explorer or Finder, with the file selected |
| DELETE | `/samples/{id}` | Remove a sample. Deletes the stored copy of an upload, never a file in a library folder |
| PATCH | `/samples/{id}` | Replace a sample's tags: `{"tags": ["beat", "dark"]}` |
| GET | `/tags` | Every tag with its sample count, alphabetical |
| GET | `/samples/{id}/similar?k=10` | Most similar samples (filters optional) |
| POST | `/search?k=10` | Upload a clip and find the closest samples |
| POST | `/folders` | Add a library folder and start scanning it: `{"path": "/full/path"}` |
| GET | `/folders` | Library folders with their sample counts |
| DELETE | `/folders/{id}` | Remove a folder and its samples from the index (files stay on disk) |
| POST | `/folders/{id}/rescan` | Pick up new, changed and deleted files |
| GET | `/folders/scan-status` | Scan progress: files found, done and failed, and the current file |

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

Keep the `127.0.0.1:` part: it stops other computers on your network from reaching the server. To use library folders in Docker, mount them too (`-v ~/Music/Packs:/packs:ro`) and add `/packs`. "Show in folder" does not work from inside a container.

## Roadmap

- [ ] **Benchmark:** measure retrieval quality (precision@10) on a labelled, openly licensed dataset (for example FreeSound or the NSynth instrument families)
- [ ] **Learned embeddings:** swap the hand-built fingerprint for CLAP embeddings, and add **text search** ("dark atmospheric pad")
- [ ] **PostgreSQL + pgvector** backend for scale, with Docker Compose
- [x] Simple web front end
- [ ] **Deploy** to a public URL
- [ ] Load test with Locust and report p95 search latency

## License

MIT
