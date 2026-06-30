import hashlib
import os
import pickle
import threading
from pathlib import Path

import jieba
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    import faiss
except Exception:  # faiss 未安装时自动退回 numpy 检索
    faiss = None


MODEL_PATH = os.getenv("EMBEDDING_MODEL_PATH", "/home/star/Downloads/ai_daily_report/bge-small-zh")
CACHE_DIR = Path(os.getenv("VECTOR_CACHE_DIR", "vector_cache"))
CACHE_DIR.mkdir(exist_ok=True)


class RAGEngine:
    """12345 历史工单向量检索引擎。

    优化点：
    1. embedding 模型进程内只加载一次；
    2. 历史库向量落盘缓存，Excel 不变时无需重复编码；
    3. 使用 FAISS 内积检索，向量归一化后等价于余弦相似度；
    4. 提供 batch_search，批量派单时一次性编码多条诉求。
    """

    _model = None
    _model_lock = threading.Lock()

    def __init__(self, history_file: str, model_path: str = MODEL_PATH):
        self.history_file = history_file
        self.model_path = model_path
        self.model = self._get_model(model_path)
        self.texts, self.depts, self.vectors = self._load_or_build_vectors(history_file)
        self.index = self._build_index(self.vectors)

    @classmethod
    def _get_model(cls, model_path: str):
        if cls._model is None:
            with cls._model_lock:
                if cls._model is None:
                    cls._model = SentenceTransformer(model_path)
        return cls._model

    def _cache_path(self, file_path: str) -> Path:
        p = Path(file_path).resolve()
        st = p.stat()
        raw = f"dispatch|{p}|{st.st_mtime_ns}|{st.st_size}|{self.model_path}"
        key = hashlib.md5(raw.encode("utf-8")).hexdigest()
        return CACHE_DIR / f"dispatch_{key}.pkl"

    def _load_or_build_vectors(self, history_file: str):
        cache_path = self._cache_path(history_file)
        if cache_path.exists():
            with cache_path.open("rb") as f:
                data = pickle.load(f)
            return data["texts"], data["depts"], data["vectors"]

        df = pd.read_excel(history_file, engine="openpyxl")
        required = {"诉求内容", "处理部门"}
        missing = required - set(df.columns)
        if missing:
            raise ValueError(f"历史工单缺少字段: {', '.join(missing)}")

        texts = df["诉求内容"].fillna("").astype(str).tolist()
        depts = df["处理部门"].fillna("未知部门").astype(str).tolist()
        vectors = self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32", copy=False)

        with cache_path.open("wb") as f:
            pickle.dump({"texts": texts, "depts": depts, "vectors": vectors}, f, protocol=pickle.HIGHEST_PROTOCOL)
        return texts, depts, vectors

    @staticmethod
    def _build_index(vectors: np.ndarray):
        if len(vectors) == 0 or faiss is None:
            return None
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        return index

    def search(self, query: str, top_k: int = 5):
        return self.batch_search([query], top_k=top_k)[0]

    def batch_search(self, queries, top_k: int = 5):
        queries = ["" if q is None else str(q) for q in queries]
        if not queries:
            return []
        if len(self.texts) == 0:
            return [[] for _ in queries]

        k = max(1, min(top_k, len(self.texts)))
        query_vecs = self.model.encode(
            queries,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32", copy=False)

        if self.index is not None:
            scores, indices = self.index.search(np.ascontiguousarray(query_vecs), k)
        else:
            sim = query_vecs @ self.vectors.T
            indices = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
            row = np.arange(sim.shape[0])[:, None]
            order = np.argsort(-sim[row, indices], axis=1)
            indices = indices[row, order]
            scores = sim[row, indices]

        all_results = []
        for row_indices, row_scores, query in zip(indices, scores, queries):
            results = [
                {
                    "text": self.texts[int(i)],
                    "dept": self.depts[int(i)],
                    "score": float(score),
                }
                for i, score in zip(row_indices, row_scores)
                if int(i) >= 0
            ]

            # 极低相似度时保留原来的 jieba 兜底，但只对该条执行。
            if not results or max(r["score"] for r in results) < 0.10:
                results = self._keyword_fallback(query, k)
            all_results.append(results)
        return all_results

    def _keyword_fallback(self, query: str, top_k: int):
        words = [w for w in jieba.cut(query) if w.strip()]
        if not words:
            return []
        scored = []
        for text, dept in zip(self.texts, self.depts):
            match_cnt = sum(1 for w in words if w in text)
            score = match_cnt / max(len(words), 1)
            scored.append((text, dept, score))
        scored.sort(key=lambda x: x[2], reverse=True)
        return [{"text": t, "dept": d, "score": float(s)} for t, d, s in scored[:top_k]]
