"""
search_engine.py
-----------------
Hybrid ML/AI search pipeline:

  1. RETRIEVAL (recall stage, cheap, runs over the whole corpus)
     - Neural: sentence-transformer embeddings + FAISS cosine search
       (finds documents that are semantically similar even with no
       shared words - "AI chips" matches "neural processing units")
     - Lexical: BM25 (finds documents with strong exact keyword
       overlap - catches named entities, codes, model numbers that
       embeddings can blur together)
     Both candidate sets are merged with Reciprocal Rank Fusion (RRF),
     which combines two ranked lists without needing to calibrate two
     different score scales against each other.

  2. RE-RANKING (precision stage, expensive, runs only on the top
     candidates from stage 1)
     - A cross-encoder jointly encodes (query, document) pairs and
       outputs a relevance score directly - much more accurate than
       comparing two independently-computed embeddings, but too slow
       to run over an entire corpus, so it only touches the shortlist.

This two-stage retrieve-then-re-rank design is the standard
architecture behind production neural search / RAG systems.
"""

import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from typing import List, Dict, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi


EMBED_MODEL_NAME = "all-MiniLM-L6-v2"          # bi-encoder: fast, used for retrieval
RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # cross-encoder: accurate, used for re-ranking

RETRIEVAL_K = 30    # how many candidates each retriever contributes before fusion
RRF_K = 60           # standard RRF damping constant

INDEX_PATH = "data/index.faiss"
META_PATH = "data/meta.jsonl"


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


@dataclass
class Document:
    doc_id: int
    title: str
    text: str
    url: str
    source: str
    published: float = field(default_factory=time.time)
    ingested_at: float = field(default_factory=time.time)


class NeuralSearchEngine:
    """
    Three ML components working together:
      - self.embed_model  (bi-encoder)   -> FAISS index      -> neural candidates
      - self.bm25         (lexical)      -> token overlap     -> keyword candidates
      - self.reranker     (cross-encoder)-> re-scores the merged shortlist

    All mutating operations are guarded by a lock so the FastAPI
    background ingestion task and incoming search requests never
    corrupt the index.
    """

    def __init__(
        self,
        embed_model_name: str = EMBED_MODEL_NAME,
        rerank_model_name: str = RERANK_MODEL_NAME,
    ):
        self.embed_model = SentenceTransformer(embed_model_name)
        self.reranker = CrossEncoder(rerank_model_name)
        self.dim = self.embed_model.get_sentence_embedding_dimension()

        self._lock = threading.RLock()
        self._next_id = 0
        self.docs: Dict[int, Document] = {}
        self.bm25: Optional[BM25Okapi] = None
        self._bm25_ids: List[int] = []  # doc_id at each BM25 corpus position

        os.makedirs("data", exist_ok=True)
        if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
            self._load()
        else:
            self.index = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))

    # ---------- embedding ----------

    def _embed(self, texts: List[str]) -> np.ndarray:
        vecs = self.embed_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        faiss.normalize_L2(vecs)  # inner product == cosine similarity after normalization
        return vecs.astype("float32")

    def _rebuild_bm25(self):
        """BM25 needs the full tokenized corpus, so rebuild it after each batch add.
        Cheap relative to embedding/index ops for corpora up to ~100k docs."""
        ids = list(self.docs.keys())
        corpus = [_tokenize(f"{self.docs[i].title} {self.docs[i].text}") for i in ids]
        self.bm25 = BM25Okapi(corpus) if corpus else None
        self._bm25_ids = ids

    # ---------- ingestion ----------

    def add_documents(self, items: List[dict]) -> int:
        """items: list of dicts with keys title, text, url, source.
        Skips items whose url we've already ingested (simple de-dup)."""
        with self._lock:
            existing_urls = {d.url for d in self.docs.values()}
            new_items = [it for it in items if it.get("url") not in existing_urls]
            if not new_items:
                return 0

            texts = [f"{it['title']}. {it['text']}" for it in new_items]
            vecs = self._embed(texts)
            ids = np.array([self._next_id + i for i in range(len(new_items))], dtype="int64")
            self.index.add_with_ids(vecs, ids)

            for i, it in enumerate(new_items):
                doc_id = int(ids[i])
                self.docs[doc_id] = Document(
                    doc_id=doc_id,
                    title=it["title"],
                    text=it["text"],
                    url=it.get("url", ""),
                    source=it.get("source", "unknown"),
                )
            self._next_id += len(new_items)
            self._rebuild_bm25()
            self._persist()
            return len(new_items)

    # ---------- retrieval (stage 1) ----------

    def _neural_candidates(self, query: str, k: int) -> List[tuple]:
        """Returns [(doc_id, rank)] ordered by cosine similarity."""
        if self.index.ntotal == 0:
            return []
        qvec = self._embed([query])
        _, ids = self.index.search(qvec, min(k, self.index.ntotal))
        return [(int(doc_id), rank) for rank, doc_id in enumerate(ids[0]) if doc_id != -1]

    def _lexical_candidates(self, query: str, k: int) -> List[tuple]:
        """Returns [(doc_id, rank)] ordered by BM25 score."""
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(_tokenize(query))
        order = np.argsort(scores)[::-1][:k]
        return [(self._bm25_ids[i], rank) for rank, i in enumerate(order) if scores[i] > 0]

    @staticmethod
    def _reciprocal_rank_fusion(*ranked_lists: List[tuple], k: int = RRF_K) -> List[int]:
        """Merges N ranked candidate lists into one ranking without needing to
        calibrate score scales - each list only contributes 1/(k+rank)."""
        fused: Dict[int, float] = {}
        for ranked in ranked_lists:
            for doc_id, rank in ranked:
                fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank)
        return [doc_id for doc_id, _ in sorted(fused.items(), key=lambda x: -x[1])]

    # ---------- re-ranking (stage 2) ----------

    def _rerank(self, query: str, candidate_ids: List[int], k: int) -> List[dict]:
        if not candidate_ids:
            return []
        pairs = [(query, f"{self.docs[i].title}. {self.docs[i].text}") for i in candidate_ids]
        cross_scores = self.reranker.predict(pairs)  # one relevance score per (query, doc) pair
        ranked = sorted(zip(candidate_ids, cross_scores), key=lambda x: -x[1])[:k]

        results = []
        for doc_id, score in ranked:
            doc = self.docs[doc_id]
            results.append(
                {
                    "score": float(score),
                    "title": doc.title,
                    "text": doc.text,
                    "url": doc.url,
                    "source": doc.source,
                    "ingested_at": doc.ingested_at,
                }
            )
        return results

    # ---------- public search ----------

    def search(self, query: str, k: int = 5) -> List[dict]:
        with self._lock:
            neural = self._neural_candidates(query, RETRIEVAL_K)
            lexical = self._lexical_candidates(query, RETRIEVAL_K)
            if not neural and not lexical:
                return []
            fused_ids = self._reciprocal_rank_fusion(neural, lexical)[:RETRIEVAL_K]
            return self._rerank(query, fused_ids, k)

    # ---------- stats ----------

    def stats(self) -> dict:
        with self._lock:
            return {
                "total_documents": self.index.ntotal,
                "sources": sorted({d.source for d in self.docs.values()}),
            }

    # ---------- persistence ----------

    def _persist(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(META_PATH, "w", encoding="utf-8") as f:
            for doc in self.docs.values():
                f.write(json.dumps(doc.__dict__) + "\n")

    def _load(self):
        self.index = faiss.read_index(INDEX_PATH)
        self.docs = {}
        max_id = -1
        with open(META_PATH, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                self.docs[d["doc_id"]] = Document(**d)
                max_id = max(max_id, d["doc_id"])
        self._next_id = max_id + 1
        self._rebuild_bm25()
