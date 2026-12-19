# -*- coding: utf-8 -*-
"""混合检索：BM25（稀疏）+ 向量（稠密）。

两种融合方式（config.retrieval.fusion）：
- "rrf"      ：倒数排名融合，final = α/(k+r_dense) + (1-α)/(k+r_bm25)。
               对两路分数尺度免疫，是默认值。
- "weighted" ：两路各自 min-max 归一后加权，final = α*cos + (1-α)*bm25_norm。
               保留了旧行为，但归一方式从「除以最高分」改为 min-max，避免尺度失真。

每条结果同时暴露三个量，便于下游做阈值判定：
- score：融合分（只用于排序）
- norm ：融合分在本次候选内做 min-max，落在 [0,1]，用于看相对置信度
- bm25 ：原始 BM25 分（可跨查询比较）
- dense：原始余弦相似度

未启用向量时（embedding.name 以 "none" 开头）自动退化为纯 BM25。
"""
import math


def _cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _minmax(values):
    """dict[doc_id -> 分值] 做 min-max 归一；只有一个值时记 1.0。"""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


class HybridRetriever:
    def __init__(self, bm25, embedding, alpha=0.7, fusion="rrf", rrf_k=60):
        self.bm25 = bm25
        self.embedding = embedding
        self.alpha = alpha          # 向量那一路的权重
        self.fusion = fusion
        self.rrf_k = rrf_k
        self.dense_enabled = not str(getattr(embedding, "name", "none")).startswith("none")
        self._by_id = {d["doc_id"]: d for d in bm25.docs}
        self._doc_vecs = None
        if self.dense_enabled:
            self._build_doc_vectors()

    @property
    def mode(self):
        return f"hybrid({self.fusion})" if self.dense_enabled else "bm25"

    def _build_doc_vectors(self):
        texts = [f"{d['title']} {d['content']} {d.get('aliases', '')}" for d in self.bm25.docs]
        self._doc_vecs = self.embedding.embed(texts)

    def search(self, query, top_k=5):
        bm_scored = self.bm25._scored(query)          # [(score, doc)] 已按分降序
        bm_score = {d["doc_id"]: s for s, d in bm_scored}
        bm_rank = {d["doc_id"]: i for i, (_, d) in enumerate(bm_scored, start=1)}

        dense_score, dense_rank = {}, {}
        if self.dense_enabled and self._doc_vecs:
            qvec = self.embedding.embed([query])[0]
            for i, d in enumerate(self.bm25.docs):
                c = max(0.0, _cosine(qvec, self._doc_vecs[i]))
                if c > 0:
                    dense_score[d["doc_id"]] = c
            for i, did in enumerate(sorted(dense_score, key=lambda k: -dense_score[k]), start=1):
                dense_rank[did] = i

        ids = set(bm_score) | set(dense_score)
        if not ids:
            return []

        if self.fusion == "rrf":
            k = self.rrf_k
            fused = {}
            for did in ids:
                s = 0.0
                if did in bm_rank:
                    s += (1 - self.alpha) / (k + bm_rank[did])
                if did in dense_rank:
                    s += self.alpha / (k + dense_rank[did])
                fused[did] = s
        else:  # weighted
            bm_norm = _minmax(bm_score)
            de_norm = _minmax(dense_score)
            fused = {
                did: (1 - self.alpha) * bm_norm.get(did, 0.0) + self.alpha * de_norm.get(did, 0.0)
                for did in ids
            }

        norm = _minmax(fused)
        ranked = sorted(ids, key=lambda did: -fused[did])[:top_k]
        out = []
        for did in ranked:
            d = self._by_id[did]
            out.append({
                "doc_id": did,
                "source": d["source"],
                "title": d["title"],
                "content": d["content"],
                "score": round(fused[did], 6),
                "norm": round(norm[did], 4),
                "bm25": round(bm_score.get(did, 0.0), 3),
                "dense": round(dense_score.get(did, 0.0), 4),
            })
        return out

    def search_union(self, query, m=15):
        """召回并集：BM25 top-m ∪ 向量 top-m（保序去重），交给下游 rerank 精排。

        相比 search() 的「两路融合后取 top-k」，并集保证「某一路强命中、另一路弱」的
        文档（如精确术语「尺寸」「型号」）不会被稀释出候选，让 rerank 有机会救回。
        """
        bm_top = [d["doc_id"] for _, d in self.bm25._scored(query)[:m]]
        dense_top = []
        if self.dense_enabled and self._doc_vecs:
            qvec = self.embedding.embed([query])[0]
            scored = sorted(
                ((max(0.0, _cosine(qvec, self._doc_vecs[i])), self.bm25.docs[i]["doc_id"])
                 for i in range(len(self.bm25.docs))),
                key=lambda x: -x[0],
            )
            dense_top = [did for c, did in scored[:m] if c > 0]
        union = list(dict.fromkeys(bm_top + dense_top))
        return [self._by_id[did] for did in union]
