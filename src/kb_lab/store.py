"""索引层：Chroma 向量库（BGE 中文 embedding）+ 手写 BM25 词法索引 + RRF 混合检索。

为什么不用 chromadb 自带的 embedding_function：
它随版本改过接口（onnx 默认 / 名称参数变更），自己算向量再传进去，
升级 chromadb 也不会突然跑不起来。代价只是几十行代码。
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter
from functools import lru_cache
from typing import Sequence

# 必须在 sentence_transformers 首次 import 之前设好：它在加载权重前会向 HF Hub
# 查 revision，离线/不通网时会阻塞到超时（实测一次卡 5 分钟以上）。
# 权重本地有缓存，离线完全够用。
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import jieba

from .ingest import Chunk

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
# BGE 中文检索模型对「短查询」推荐的指令前缀
QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

_TOKEN_NOISE = re.compile(r"^[\s\W_]+$", re.UNICODE)


# ---------------------------------------------------------------- embedding


@lru_cache(maxsize=4)
def load_model(model_name: str = DEFAULT_MODEL):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


def embed_texts(texts: Sequence[str], model_name: str = DEFAULT_MODEL, batch_size: int = 32) -> list[list[float]]:
    model = load_model(model_name)
    vecs = model.encode(
        list(texts),
        batch_size=batch_size,
        normalize_embeddings=True,   # 归一化后内积 = 余弦相似度
        show_progress_bar=False,
    )
    return [v.tolist() for v in vecs]


# ---------------------------------------------------------------- 分词


def tokenize(text: str) -> list[str]:
    """检索用分词：搜索引擎模式切得更细，能匹配「向量检索」里的「向量」。"""
    out = []
    for tok in jieba.lcut_for_search(text.lower()):
        tok = tok.strip()
        if not tok or _TOKEN_NOISE.match(tok):
            continue
        out.append(tok)
    return out


# ---------------------------------------------------------------- BM25


class BM25:
    """标准 Okapi BM25，语料小（几千块）时纯 Python 足够快。"""

    def __init__(self, docs_tokens: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.N = len(docs_tokens)
        self.tfs = [Counter(d) for d in docs_tokens]
        self.lens = [len(d) for d in docs_tokens]
        self.avgdl = (sum(self.lens) / self.N) if self.N else 0.0
        df: Counter = Counter()
        for d in docs_tokens:
            df.update(set(d))
        self.idf = {
            t: math.log(1 + (self.N - n + 0.5) / (n + 0.5)) for t, n in df.items()
        }

    def scores(self, query_tokens: list[str]) -> list[float]:
        out = [0.0] * self.N
        for t in query_tokens:
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i, tf in enumerate(self.tfs):
                f = tf.get(t)
                if not f:
                    continue
                dl = self.lens[i] or 1
                denom = f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1))
                out[i] += idf * f * (self.k1 + 1) / denom
        return out


def rrf(
    rankings: list[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Reciprocal Rank Fusion：只吃名次不吃分数，避开两路分数量纲不可比的问题。

    weights 给每一路加权。哪个检索器在你的语料上更准，哪个就该重一点——
    这个应该在 qa 集上调，不要抄别人的默认值。
    """
    if weights is None:
        weights = [1.0] * len(rankings)
    fused: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank + 1)
    return fused


# ---------------------------------------------------------------- Store


class KBStore:
    def __init__(
        self,
        db_path: str,
        collection: str = "kb-default",
        model_name: str = DEFAULT_MODEL,
        hybrid_weights: tuple[float, float] = (1.0, 1.5),
    ):
        import chromadb

        self.model_name = model_name
        # (向量, BM25) 两路权重。经验：术语密集的中文技术资料，BM25 该更重；
        # 口语化提问多的话，把向量那一路加上去。
        self.hybrid_weights = hybrid_weights
        self.client = chromadb.PersistentClient(path=str(db_path))
        self.collection = self.client.get_or_create_collection(
            name=collection, metadata={"hnsw:space": "cosine"}
        )
        self._chunks: dict[str, Chunk] = {}
        self._bm25: BM25 | None = None
        self._bm25_ids: list[str] = []
        self._load_bm25()

    # -- 索引 --

    def add_chunks(self, chunks: list[Chunk], batch: int = 64) -> int:
        if not chunks:
            return 0
        existing = set(self.collection.get(ids=[c.id for c in chunks])["ids"])
        todo = [c for c in chunks if c.id not in existing]
        for i in range(0, len(todo), batch):
            part = todo[i : i + batch]
            vecs = embed_texts([c.text for c in part], self.model_name)
            self.collection.add(
                ids=[c.id for c in part],
                embeddings=vecs,
                documents=[c.text for c in part],
                metadatas=[
                    {"doc_id": c.doc_id, "source": c.source, "idx": c.idx, "page": c.page or 0}
                    for c in part
                ],
            )
        self._load_bm25()
        return len(todo)

    def _load_bm25(self) -> None:
        got = self.collection.get(include=["documents", "metadatas"])
        ids, docs = got["ids"], got["documents"]
        self._bm25_ids = list(ids)
        self._chunks = {}
        for cid, text, meta in zip(ids, docs, got["metadatas"]):
            self._chunks[cid] = Chunk(
                id=cid,
                doc_id=meta["doc_id"],
                source=meta["source"],
                text=text,
                idx=int(meta["idx"]),
                page=int(meta["page"]) or None,
            )
        self._bm25 = BM25([tokenize(t) for t in docs]) if docs else None

    def count(self) -> int:
        return self.collection.count()

    def chunk(self, cid: str) -> Chunk:
        return self._chunks[cid]

    # -- 检索 --

    def search_vector(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        qv = embed_texts([QUERY_INSTRUCTION + query], self.model_name)[0]
        res = self.collection.query(query_embeddings=[qv], n_results=min(k, max(1, self.count())))
        ids = res["ids"][0]
        dists = res["distances"][0]
        return [(cid, 1.0 - d) for cid, d in zip(ids, dists)]

    def search_bm25(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        if not self._bm25 or not self._bm25_ids:
            return []
        scores = self._bm25.scores(tokenize(query))
        ranked = sorted(zip(self._bm25_ids, scores), key=lambda x: x[1], reverse=True)
        return [(cid, s) for cid, s in ranked[:k] if s > 0]

    def search_hybrid(
        self,
        query: str,
        k: int = 5,
        pool: int = 20,
        weights: tuple[float, float] | None = None,
    ) -> list[tuple[str, float]]:
        pool = max(pool, k)
        vec = self.search_vector(query, pool)
        lex = self.search_bm25(query, pool)
        w = list(weights or self.hybrid_weights)
        fused = rrf([[c for c, _ in vec], [c for c, _ in lex]], weights=w)
        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        return ranked[:k]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list[tuple[Chunk, float]]:
        fn = {
            "vector": self.search_vector,
            "bm25": self.search_bm25,
            "hybrid": self.search_hybrid,
        }.get(mode)
        if fn is None:
            raise ValueError(f"未知检索模式: {mode}（可选 vector / bm25 / hybrid）")
        return [(self._chunks[cid], score) for cid, score in fn(query, k) if cid in self._chunks]

    def reset(self) -> None:
        name = self.collection.name
        self.client.delete_collection(name)
        self.collection = self.client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"}
        )
        self._load_bm25()