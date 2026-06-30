import hashlib
import os
import pickle
import threading
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    import faiss
except Exception:
    faiss = None


CACHE_DIR = Path(os.getenv("VECTOR_CACHE_DIR", "vector_cache"))
CACHE_DIR.mkdir(exist_ok=True)
MODEL_PATH = os.getenv("EMBEDDING_MODEL_PATH", "/home/star/Downloads/ai_daily_report/bge-small-zh")


class QARAGEngine:
    """政策/案例问答 RAG 引擎。模型只加载一次，政策库和案例库向量可复用缓存。"""

    _model = None
    _model_lock = threading.Lock()

    def __init__(self, policy_path="knowledge/policy.xlsx", cases_path="knowledge/cases.xlsx"):
        self.model = self._get_model()
        self.policy = self.load_db(policy_path, has_dept=False)
        self.cases = self.load_db(cases_path, has_dept=True)

    @classmethod
    def _get_model(cls):
        if cls._model is None:
            with cls._model_lock:
                if cls._model is None:
                    cls._model = SentenceTransformer(MODEL_PATH)
        return cls._model

    @staticmethod
    def _cache_path(path, has_dept):
        p = Path(path).resolve()
        st = p.stat()
        raw = f"qa|{p}|{st.st_mtime_ns}|{st.st_size}|{MODEL_PATH}|{has_dept}"
        key = hashlib.md5(raw.encode("utf-8")).hexdigest()
        return CACHE_DIR / f"qa_{key}.pkl"

    def load_db(self, path, has_dept=False):
        if not os.path.exists(path):
            raise FileNotFoundError(f"知识库文件不存在: {path}")

        cache_path = self._cache_path(path, has_dept)
        if cache_path.exists():
            with cache_path.open("rb") as f:
                data = pickle.load(f)
        else:
            df = pd.read_excel(path, engine="openpyxl")
            texts = df.iloc[:, 0].fillna("").astype(str).tolist()
            depts = df.iloc[:, 1].fillna("").astype(str).tolist() if has_dept and df.shape[1] > 1 else [""] * len(texts)
            emb = self.model.encode(
                texts,
                batch_size=64,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype("float32", copy=False)
            data = {"texts": texts, "depts": depts, "emb": emb}
            with cache_path.open("wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)

        index = None
        if len(data["emb"]) > 0 and faiss is not None:
            index = faiss.IndexFlatIP(data["emb"].shape[1])
            index.add(np.ascontiguousarray(data["emb"], dtype="float32"))

        return {
            "texts": data["texts"],
            "depts": data["depts"],
            "emb": data["emb"],
            "index": index,
        }

    def search(self, query, top_k=3):
        return {
            "policy": self._search_db(self.policy, query, top_k),
            "cases": self._search_db(self.cases, query, top_k),
        }

    def _search_db(self, db, query, k):
        if not db["texts"]:
            return []
        k = max(1, min(k, len(db["texts"])))
        query_vec = self.model.encode(
            [str(query)],
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32", copy=False)

        if db["index"] is not None:
            scores, indices = db["index"].search(np.ascontiguousarray(query_vec), k)
            scores, indices = scores[0], indices[0]
        else:
            sim = (query_vec @ db["emb"].T)[0]
            indices = np.argpartition(-sim, kth=k - 1)[:k]
            indices = indices[np.argsort(-sim[indices])]
            scores = sim[indices]

        return [
            {
                "text": db["texts"][int(i)],
                "dept": db["depts"][int(i)],
                "score": float(score),
            }
            for i, score in zip(indices, scores)
            if int(i) >= 0
        ]
