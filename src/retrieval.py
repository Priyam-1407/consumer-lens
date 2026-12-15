"""BGE-M3 dense + BM25 + RRF (Day 3-4)"""
"""BGE-M3 dense + BM25 + RRF retrieval. Four ablation configs."""
import json, re, os
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"

CONFIGS = {
    "A0": dict(chunks="data/chunks_A0.json", header=False, hybrid=False),
    "A1": dict(chunks="data/chunks.json",    header=True,  hybrid=False),
    "A2": dict(chunks="data/chunks.json",    header=False, hybrid=False),
    "A3": dict(chunks="data/chunks.json",    header=True,  hybrid=True),
}

_model = None
def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME, device="cpu")
    return _model

def _tok(s):
    return re.findall(r"\w+", s.lower())


class Retriever:
    def __init__(self, config="A3"):
        cfg = CONFIGS[config]
        self.config, self.hybrid = config, cfg["hybrid"]
        with open(cfg["chunks"], encoding="utf-8") as f:
            self.chunks = json.load(f)
        if cfg["header"]:
            self.docs = [f"{c['header']}\n{c['text']}" for c in self.chunks]
        else:
            self.docs = [c["text"] for c in self.chunks]

        # embeddings depend only on (chunks file, header yes/no) -> share cache
        tag = os.path.basename(cfg["chunks"]).replace(".json", "")
        cache = f"data/emb_{tag}_{'h' if cfg['header'] else 'nh'}.npy"
        if os.path.exists(cache):
            self.emb = np.load(cache)
        else:
            self.emb = _get_model().encode(
                self.docs, normalize_embeddings=True,
                batch_size=8, show_progress_bar=True)
            np.save(cache, self.emb)

        self.bm25 = BM25Okapi([_tok(d) for d in self.docs])

    def search(self, query, k=5, pool=20):
        """Returns (list of (chunk, dense_score), top_dense_score)."""
        q = _get_model().encode([query], normalize_embeddings=True)[0]
        dense = self.emb @ q                      # cosine similarity (vectors are normalized)
        top_dense = float(dense.max())
        d_rank = np.argsort(-dense)[:pool]

        if not self.hybrid:
            idx = d_rank[:k]
        else:
            b_rank = np.argsort(-self.bm25.get_scores(_tok(query)))[:pool]
            rrf = {}
            for ranking in (d_rank, b_rank):
                for r, i in enumerate(ranking):
                    rrf[i] = rrf.get(i, 0) + 1 / (60 + r + 1)
            idx = sorted(rrf, key=rrf.get, reverse=True)[:k]

        return [(self.chunks[i], float(dense[i])) for i in idx], top_dense