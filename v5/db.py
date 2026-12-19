# -*- coding: utf-8 -*-
"""
v2 知识库与 BM25 检索器。

相比 v1 的「二元组 + n/df 加权」：
1. 换成标准 BM25（TF 饱和 + 文档长度归一化 + log-IDF），
   解决 v1 里「稀有词权重过高、常见词被过度压低、文档长度被忽略」的问题。
2. 增加 rerank：标题命中加分 + 整串命中加分。
3. 每个片段有稳定 doc_id，评测才能标注 query -> doc 计算 recall@k。

说明：SQLite FTS5 默认分词对中文不友好（不切词），所以这里直接手写 BM25，
公式更透明、更好讲清楚；生产环境可换成 Milvus/pgvector 或自建倒排索引。
"""
import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "knowledge.db"


def _norm(s: str) -> str:
    """只保留中文、字母、数字并小写。"""
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s.lower())


def _bigrams(s: str):
    """返回二元组列表（保留重复，用于统计词频 tf）。"""
    s = _norm(s)
    if len(s) < 2:
        return [s] if s else []
    return [s[i:i + 2] for i in range(len(s) - 1)]


def parse_manual(path: Path, source="manual"):
    text = path.read_text(encoding="utf-8")
    chunks = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        head, body = lines[0], lines[1:]
        section = head.strip("【】")
        # 若主体都是「键：值」行，则每一行独立成块（检索粒度更细）
        if body and all(("：" in l) or (":" in l) for l in body):
            for l in body:
                key = re.split(r"[：:]", l, 1)[0].strip()
                chunks.append({"source": source, "category": "spec", "title": key, "content": l})
        else:
            chunks.append({"source": source, "category": "spec", "title": section, "content": " ".join(body)})
    return chunks


def parse_faq(path: Path):
    chunks = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        chunks.append({"source": "faq", "category": "faq", "title": item["title"], "content": item["a"]})
    return chunks


def parse_policy(path: Path):
    chunks = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        chunks.append({"source": "policy", "category": "policy", "title": item["title"], "content": item["content"]})
    return chunks


def load_synonyms(path):
    """加载同义词别名：{doc_id: "别名1 别名2"}，用于检索时的数据治理（召回）。"""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


SYNONYMS = load_synonyms(BASE / "data" / "synonyms.json")


class BM25Retriever:
    def __init__(self, db_path=DB_PATH, auto_seed=True, k1=1.5, b=0.75):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.k1, self.b = k1, b
        self._init_schema()
        if auto_seed:
            self.refresh()
        self._build_index()

    def _init_schema(self):
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT
            )
            """
        )
        # 老库迁移：没有 content_hash 列就补上
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(knowledge)").fetchall()]
        if "content_hash" not in cols:
            self.conn.execute("ALTER TABLE knowledge ADD COLUMN content_hash TEXT")
        self.conn.commit()

    def _load_chunks(self):
        chunks = []
        chunks += parse_manual(BASE / "data" / "manual.txt")
        chunks += parse_faq(BASE / "data" / "faq.json")
        chunks += parse_policy(BASE / "data" / "policy.json")
        chunks += parse_manual(BASE / "data" / "manual_powerbank.txt", source="powerbank")
        return chunks

    @staticmethod
    def _hash(text):
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def seed(self):
        """全量重建（清空后全量插入）。增量更新请用 refresh()。"""
        self.conn.execute("DELETE FROM knowledge")
        self.conn.commit()
        chunks = self._load_chunks()
        for c in chunks:
            doc_id = f"{c['source']}:{c['title']}"
            self.conn.execute(
                "INSERT INTO knowledge(doc_id, source, category, title, content, content_hash) VALUES(?,?,?,?,?,?)",
                (doc_id, c["source"], c["category"], c["title"], c["content"],
                 self._hash(f"{c['title']}\n{c['content']}")),
            )
        self.conn.commit()
        self._build_index()
        return len(chunks)

    def refresh(self):
        """增量索引（文档 Hash + 热更新）：只增删改 hash 变化的 chunk。

        对比「数据文件解析出的 chunk」与「库里已存的 chunk_hash」：
        - 新增 doc_id -> INSERT
        - hash 变化  -> UPDATE
        - 消失的 doc_id -> DELETE
        返回 {added, updated, deleted, changed}；changed=True 时自动重建内存索引。
        """
        new_map = {}
        for c in self._load_chunks():
            doc_id = f"{c['source']}:{c['title']}"
            new_map[doc_id] = (c, self._hash(f"{c['title']}\n{c['content']}"))
        old_map = {r["doc_id"]: (r["content_hash"] or "")
                   for r in self.conn.execute("SELECT doc_id, content_hash FROM knowledge").fetchall()}
        added = updated = deleted = 0
        added_ids, updated_ids, deleted_ids = [], [], []
        for doc_id, (c, h) in new_map.items():
            if doc_id not in old_map:
                self.conn.execute(
                    "INSERT INTO knowledge(doc_id, source, category, title, content, content_hash) VALUES(?,?,?,?,?,?)",
                    (doc_id, c["source"], c["category"], c["title"], c["content"], h),
                )
                added += 1
                added_ids.append(doc_id)
            elif old_map[doc_id] != h:
                self.conn.execute(
                    "UPDATE knowledge SET source=?, category=?, title=?, content=?, content_hash=? WHERE doc_id=?",
                    (c["source"], c["category"], c["title"], c["content"], h, doc_id),
                )
                updated += 1
                updated_ids.append(doc_id)
        for doc_id in old_map:
            if doc_id not in new_map:
                self.conn.execute("DELETE FROM knowledge WHERE doc_id=?", (doc_id,))
                deleted += 1
                deleted_ids.append(doc_id)
        self.conn.commit()
        changed = bool(added or updated or deleted)
        if changed:
            self._build_index()
        return {"added": added, "updated": updated, "deleted": deleted, "changed": changed,
                "added_ids": added_ids, "updated_ids": updated_ids, "deleted_ids": deleted_ids}

    def count(self):
        return self.conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]

    def _all(self):
        return self.conn.execute("SELECT doc_id, source, category, title, content FROM knowledge").fetchall()

    def _build_index(self):
        """构建 BM25 所需统计量：每文档 tf、文档频率 df、平均文档长度。"""
        self.docs = []
        self.df = {}
        total_len = 0
        for r in self._all():
            aliases = SYNONYMS.get(r["doc_id"], "")
            text = f"{r['title']} {r['content']} {aliases}"
            toks = _bigrams(text)
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
            self.docs.append({
                "doc_id": r["doc_id"], "source": r["source"], "category": r["category"],
                "title": r["title"], "content": r["content"], "aliases": aliases,
                "tf": tf, "len": len(toks),
            })
            total_len += len(toks)
        self.n = len(self.docs)
        self.avgdl = total_len / self.n if self.n else 0.0

    def _scored(self, query):
        """返回 [(score, doc)]，按分数降序，只含 score>0 的文档（供混合检索复用）。"""
        qtoks = set(_bigrams(query))
        if not qtoks:
            return []
        n, avgdl = self.n, self.avgdl
        scored = []
        for d in self.docs:
            score = 0.0
            for t in qtoks:
                df = self.df.get(t, 0)
                f = d["tf"].get(t, 0)
                if df == 0 or f == 0:
                    continue
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                # BM25：TF 饱和 + 文档长度归一化
                score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * d["len"] / avgdl))
            if score <= 0:
                continue
            # rerank：标题命中加分 + 整串命中加分
            title_bigrams = set(_bigrams(d["title"]))
            score += 1.0 * sum(1 for t in qtoks if t in title_bigrams)
            if _norm(query) in _norm(d["title"] + d["content"]):
                score += 2.0
            scored.append((score, d))
        scored.sort(key=lambda x: -x[0])
        return scored

    def search(self, query, top_k=5):
        return [
            {
                "doc_id": d["doc_id"], "source": d["source"],
                "title": d["title"], "content": d["content"],
                "score": round(s, 3),
            }
            for s, d in self._scored(query)[:top_k]
        ]
