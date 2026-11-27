# Real-Time Neural Search Engine

Semantic (meaning-based, not keyword) search over a live stream of
RSS articles. New articles get pulled, embedded, and indexed on a
schedule while the API keeps serving queries — no restart, no
rebuild-from-scratch needed.

## Architecture

```
 RSS feeds ──(poll every 60s)──▶ ingest.py ──▶ search_engine.py
                                                 │        │
                                    ┌────────────┘        └────────────┐
                             FAISS (neural)            BM25 (lexical)
                                    └────────────┬────────────┘
                                       Reciprocal Rank Fusion
                                                  │
                                     Cross-encoder re-ranking
                                                  │
                                          FastAPI (main.py)
                                                  ▲
                                          Streamlit UI (app.py)
```

- **ingest.py** — pulls entries from configurable RSS feeds (swap in
  any live source: an API poller, folder watcher, message queue —
  anything that can hand back `{title, text, url, source}` dicts).
- **search_engine.py** — a two-stage ML retrieval pipeline:
  1. **Retrieval (recall)**: two independent retrievers run in
     parallel — a *bi-encoder* (`all-MiniLM-L6-v2`) embeds text into
     384-dim vectors searched via FAISS cosine similarity (catches
     semantic matches with no shared words), and *BM25* does lexical
     token-overlap scoring (catches exact keyword/entity matches that
     embeddings can blur). Their two ranked lists are merged with
     **Reciprocal Rank Fusion** so no score-scale calibration is
     needed between them.
  2. **Re-ranking (precision)**: a *cross-encoder*
     (`ms-marco-MiniLM-L-6-v2`) jointly scores each `(query, document)`
     pair from the fused shortlist — much more accurate than comparing
     two independently-computed embeddings, but too slow to run over
     the whole corpus, so it only touches ~30 candidates per query.

  This retrieve-then-re-rank design is the standard architecture
  behind production search and RAG systems. Metadata is kept in
  memory and persisted to `data/`; everything is thread-safe so
  ingestion and search never race.
- **main.py** — FastAPI app. An APScheduler background job re-polls
  feeds and adds new documents every `POLL_INTERVAL_SECONDS` (default
  60s) while `/search` keeps answering queries against whatever the
  index currently contains.
- **app.py** — Streamlit front end that hits the FastAPI endpoints.

## What makes it "real-time"

The index is mutated **while the service is running and serving
queries** — not rebuilt offline. Incremental `add_with_ids` calls let
new documents become searchable within one polling interval, and a
search issued mid-ingestion just sees whatever's already been added
(the lock only blocks concurrent index mutation, not reads-during-add
for long).

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows (PowerShell: venv\Scripts\Activate.ps1)
pip install -r requirements.txt
```

## Run

Terminal 1 — backend (also runs the background ingestion scheduler):
```bash
uvicorn main:app --reload --port 8000
```

Terminal 2 — frontend:
```bash
streamlit run app.py
```

Open the Streamlit URL, hit "Refresh index now" once to seed it
immediately, then search.

## Extending

- **Swap the data source**: replace `ingest.py`'s `fetch_new_items()`
  with a poller for your API/queue/folder of choice — nothing else
  changes.
- **Scale the index**: swap `IndexFlatIP` for `IndexHNSWFlat` or
  `IndexIVFFlat` once you're past ~100k documents; flat is exact but
  O(n) per query.
- **Swap storage**: metadata currently lives in a JSONL file for
  simplicity — drop in MongoDB/Postgres if you want richer querying
  or multi-process deployment.
- **Add filters**: FAISS search returns nearest neighbors only; add
  post-filtering (by source, date) or a metadata pre-filter with
  `IDSelector` for larger corpora.
