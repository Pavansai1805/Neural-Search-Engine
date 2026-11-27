"""
app.py
------
Streamlit UI for the real-time neural search engine.
Run alongside the FastAPI backend:

    uvicorn main:app --reload --port 8000
    streamlit run app.py

The UI queries the FastAPI /search and /stats endpoints, so the
index it searches is always whatever the background ingestion job
has most recently added — refresh the page and new (real) articles
that arrived in the last minute are searchable.
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000"

st.set_page_config(page_title="Real-Time Neural Search", layout="centered")
st.title("🔎 Real-Time Neural Search Engine")

try:
    stats = requests.get(f"{API_BASE}/stats", timeout=5).json()
    st.caption(
        f"Indexed documents: **{stats['total_documents']}** "
        f"· Sources: {', '.join(stats['sources']) or 'none yet'}"
    )
except Exception:
    st.warning("Backend not reachable — make sure `uvicorn main:app` is running on port 8000.")
    stats = None

col1, col2 = st.columns([4, 1])
with col1:
    query = st.text_input("Search", placeholder="e.g. latest developments in AI chips")
with col2:
    k = st.number_input("Top K", min_value=1, max_value=20, value=5)

if st.button("Refresh index now"):
    with st.spinner("Pulling fresh articles..."):
        r = requests.post(f"{API_BASE}/ingest", timeout=30).json()
        st.success(f"Added {r['added']} new documents (total: {r['total_documents']})")

if query:
    with st.spinner("Searching..."):
        resp = requests.get(f"{API_BASE}/search", params={"q": query, "k": k}, timeout=10)
        results = resp.json()["results"]

    if not results:
        st.info("No results yet — the index may still be empty. Try 'Refresh index now'.")
    for r in results:
        st.markdown(f"### [{r['title']}]({r['url']})")
        st.write(r["text"])
        st.caption(f"source: {r['source']} · similarity: {r['score']:.3f}")
        st.divider()
