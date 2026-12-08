"""embed_index.py - Qwen3-Embedding-4B embeddings (precomputed, then looked up during search).

Precompute (python -m egowatson.memory.embed_index):
  data/emb/versions.npy  + versions.json   text of every version of each 30-second node (document side, no instruction)
  data/emb/objects.npy   + objects.json    object entity names (unique)
During search: Embedder.query(text) encodes with the query-side instruction (prompt_name="query"). All vectors are normalized, so dot product = cosine similarity.
Visibility is applied at lookup: for each node, only the latest version with created_at <= q is a candidate.
"""
import json, os
import numpy as np
from egowatson.config import MERGED_DB, ROOT

MODEL = "Qwen/Qwen3-Embedding-4B"
EMB_DIR = f"{ROOT}/emb"


class Embedder:
    def __init__(self, device="cuda"):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(MODEL, device=device, model_kwargs={"attn_implementation": "sdpa", "dtype": "auto"},
                                     tokenizer_kwargs={"padding_side": "left"})

    def docs(self, texts, batch_size=64):
        return self.m.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True).astype(np.float16)

    def doc(self, text):
        return self.m.encode([text], normalize_embeddings=True)[0].astype(np.float32)

    def query(self, text):
        return self.m.encode([text], prompt_name="query", normalize_embeddings=True)[0].astype(np.float32)

    def queries(self, texts):                            # embed several query texts at once -> (k, d)
        return self.m.encode(list(texts), prompt_name="query", normalize_embeddings=True).astype(np.float32)


class EmbIndex:
    """Lookup of precomputed embeddings."""

    def __init__(self):
        self.V = np.load(f"{EMB_DIR}/versions.npy")
        meta = json.load(open(f"{EMB_DIR}/versions.json"))
        self.v_node = meta["node"]
        self.v_ca = np.array(meta["created_at"])
        self.v_view = np.array(meta["view"])
        self.v_t = np.array(meta["t_start"])
        self.O = np.load(f"{EMB_DIR}/objects.npy")
        self.o_name = json.load(open(f"{EMB_DIR}/objects.json"))
        self.o_index = {n: i for i, n in enumerate(self.o_name)}

    def exposed(self, q, views, t0=None, t1=None):
        """Row indices of visible versions: given views, created_at <= q, latest per node, node start time in [t0, t1) (if given)."""
        m = (self.v_ca <= q) & np.isin(self.v_view, views)
        if t0 is not None:
            m &= self.v_t >= t0
        if t1 is not None:
            m &= self.v_t < t1
        best = {}
        for i in np.nonzero(m)[0]:                       # rows are sorted by (node, created_at), so later rows are newer
            best[self.v_node[i]] = i
        return np.array(sorted(best.values()), dtype=int)

    def node_sims(self, qvec, rows):
        return self.V[rows].astype(np.float32) @ qvec

    def node_sims_multi(self, Q, rows):                  # k query texts x nodes in one matrix product -> (len(rows), k)
        return self.V[rows].astype(np.float32) @ Q.T

    def name_sims(self, qvec, names):
        idx = [self.o_index[n] for n in names]
        return self.O[idx].astype(np.float32) @ qvec


def build():
    import sqlite3
    os.makedirs(EMB_DIR, exist_ok=True)
    db = sqlite3.connect(f"file:{MERGED_DB}?mode=ro", uri=True)
    rows = db.execute("SELECT v.node, v.created_at, n.view, n.t_start, v.text FROM versions v JOIN nodes n ON n.id=v.node "
                      "WHERE n.level='30s' ORDER BY v.node, v.created_at").fetchall()
    names = sorted({r[0] for r in db.execute("SELECT name FROM entities WHERE type='object'")})
    print(f"versions {len(rows)}, object names {len(names)}", flush=True)
    em = Embedder()
    np.save(f"{EMB_DIR}/objects.npy", em.docs(names))
    json.dump(names, open(f"{EMB_DIR}/objects.json", "w"))
    np.save(f"{EMB_DIR}/versions.npy", em.docs([r[4] for r in rows]))
    json.dump({"node": [r[0] for r in rows], "created_at": [r[1] for r in rows], "view": [r[2] for r in rows],
               "t_start": [r[3] for r in rows]}, open(f"{EMB_DIR}/versions.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    build()
