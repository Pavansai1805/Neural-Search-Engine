"""
main.py
-------
FastAPI app exposing:
  GET  /search?q=...&k=5   -> semantic search over the live index
  GET  /stats               -> current index size / sources
  POST /ingest               -> manually trigger an ingestion cycle

A background scheduler (APScheduler) polls the RSS feeds every
POLL_INTERVAL_SECONDS and pushes new items into the FAISS index
while the API keeps serving queries — this is what makes the index
"live" rather than a one-time batch build.

Run with:
    uvicorn main:app --reload --port 8000
"""

from contextlib import asynccontextmanager

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import FastAPI, Query

from search_engine import NeuralSearchEngine
from ingest import fetch_new_items

POLL_INTERVAL_SECONDS = 60

engine = NeuralSearchEngine()
scheduler = BackgroundScheduler()


def ingestion_job():
    items = fetch_new_items()
    added = engine.add_documents(items)
    if added:
        print(f"[ingest] added {added} new documents (total={engine.stats()['total_documents']})")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ingestion_job()  # seed the index immediately on startup
    scheduler.add_job(ingestion_job, "interval", seconds=POLL_INTERVAL_SECONDS)
    scheduler.start()
    yield
    scheduler.shutdown()


app = FastAPI(title="Real-Time Neural Search Engine", lifespan=lifespan)


@app.get("/search")
def search(q: str = Query(..., min_length=1), k: int = 5):
    results = engine.search(q, k=k)
    return {"query": q, "results": results}


@app.get("/stats")
def stats():
    return engine.stats()


@app.post("/ingest")
def manual_ingest():
    items = fetch_new_items()
    added = engine.add_documents(items)
    return {"added": added, **engine.stats()}
