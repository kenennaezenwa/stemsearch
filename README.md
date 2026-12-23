# StemSearch

![tests](https://github.com/kenennaezenwa/stemsearch/actions/workflows/ci.yml/badge.svg)

**A search engine for music samples and loops.** Upload your sample packs once. Then find sounds that are *similar* to one you like, or filter by tempo and key, instead of scrolling through folders.

![StemSearch web page: a sample library with BPM, key and tags, and a "Similar to" panel ranking the closest matches](docs/screenshot.png)
*Find similar: pick a loop and get the closest matches from your library, ranked by sound, with BPM, key and tags.*

I make music in FL Studio, and I built this because digging through thousands of one-shots and loops to find "something like this, but at 140 BPM in A minor" takes longer than making the track.

## What it does

- **Analyses every upload:** estimates BPM, musical key and a 64-number "sound fingerprint" (timbre, harmony, brightness, rhythm).
- **Find similar:** the samples whose fingerprints are closest (cosine similarity) to a sample you pick, or to a clip you upload.
- **Filter:** by BPM range, key and your own tags, on their own or combined with similarity.
- **REST API** with interactive docs at `/docs`.

## Quick start

```bash
git clone https://github.com/kenennaezenwa/stemsearch && cd stemsearch
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
uvicorn stemsearch.api:app --reload
```

Open http://localhost:8000 for the web page: drag in samples, filter by BPM, key and tag, play them, and click **Find similar** on any sample. The interactive API docs are at http://localhost:8000/docs.

To index a whole folder of samples from the command line:

```bash
python scripts/index_folder.py ~/Music/Samples/Drums --tags drums
```

## API

| Method | Path | What it does |
| --- | --- | --- |
| GET | `/health` | Status and number of indexed samples |
| POST | `/samples?tags=drums,loop` | Upload and analyse a sample |
| GET | `/samples?bpm_min=120&bpm_max=130&key=A minor&tag=drums` | List samples matching filters |
| GET | `/samples/{id}` | One sample's details |
| GET | `/samples/{id}/audio` | Stream the stored audio file (supports seeking) |
| DELETE | `/samples/{id}` | Remove a sample and its audio file |
| PATCH | `/samples/{id}` | Replace a sample's tags: `{"tags": ["beat", "dark"]}` |
| GET | `/tags` | Every tag with its sample count, alphabetical |
| GET | `/samples/{id}/similar?k=10` | Most similar samples (filters optional) |
| POST | `/search?k=10` | Upload a clip and find the closest samples |

### Configuration

| Env var | Default | What it does |
| --- | --- | --- |
| `STEMSEARCH_DATA` | `data` | Where the index and uploaded audio are stored |
| `STEMSEARCH_MAX_MB` | `50` | Largest upload accepted, in MB |

Only the first 30 seconds of each upload are analysed, which keeps long files fast. The reported duration is still the file's full length.

## How it works

```
upload ──► librosa analysis ──► BPM, key, 64-d fingerprint ──► index (NumPy, saved to disk)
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
docker run -p 8000:8000 -v $(pwd)/data:/data stemsearch
```

## Roadmap

- [ ] **Benchmark:** measure retrieval quality (precision@10) on a labelled, openly licensed dataset (for example FreeSound or the NSynth instrument families)
- [ ] **Learned embeddings:** swap the hand-built fingerprint for CLAP embeddings, and add **text search** ("dark atmospheric pad")
- [ ] **PostgreSQL + pgvector** backend for scale, with Docker Compose
- [x] Simple web front end
- [ ] **Deploy** to a public URL
- [ ] Load test with Locust and report p95 search latency

## License

MIT
