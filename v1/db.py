# -*- coding: utf-8 -*-
"""
知识库：SQLite 存储 + 简易检索。

v1 用「中文二元组重叠打分」做检索（零依赖、确定性）。
v2 会升级为 FTS5(BM25) + 向量 + rerank。
"""
import json
import re
import sqlite3
from pathlib import Path

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "knowledge.db"


def _norm(s: str) -> str:
    """只保留中文、字母、数字，并小写化。"""
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s.lower())


def _bigrams(s: str) -> set:
    """把文本切成相邻两字的集合，例如 '蓝牙版本' -> {'蓝牙','牙版','版本'}。"""
    s = _norm(s)
    if len(s) < 2:
        return set(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def parse_manual(path: Path):
    """解析商品手册：按段落切块；「键：值」行拆成独立块。"""
    text = path.read_text(encoding="utf-8")
    chunks = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        title, body = lines[0], lines[1:]
        # 若主体都是「键：值」行，则每一行独立成一个 chunk（检索粒度更细）
        if body and all(("：" in l) or (":" in l) for l in body):
            for l in body:
                key = re.split(r"[：:]", l, 1)[0].strip()
                chunks.append({
                    "source": "manual.txt", "category": "spec",
                    "title": f"{title} / {key}", "content": l,
                })
        else:
            chunks.append({
                "source": "manual.txt", "category": "spec",
                "title": title, "content": " ".join(body),
            })
    return chunks


def parse_faq(path: Path):
    chunks = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        chunks.append({
            "source": "faq.json", "category": "faq",
            "title": item["title"], "content": item["a"],
        })
    return chunks


def parse_policy(path: Path):
    chunks = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        chunks.append({
            "source": "policy.json", "category": "policy",
            "title": item["title"], "content": f"{item['title']}：{item['content']}",
        })
    return chunks


class KnowledgeBase:
    def __init__(self, db_path=DB_PATH, auto_seed=True):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        if auto_seed and self.count() == 0:
            self.seed()

    def _init_schema(self):
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def seed(self):
        chunks = []
        chunks += parse_manual(BASE / "data" / "manual.txt")
        chunks += parse_faq(BASE / "data" / "faq.json")
        chunks += parse_policy(BASE / "data" / "policy.json")
        for c in chunks:
            self.conn.execute(
                "INSERT INTO knowledge(source, category, title, content) VALUES(?,?,?,?)",
                (c["source"], c["category"], c["title"], c["content"]),
            )
        self.conn.commit()
        return len(chunks)

    def count(self):
        return self.conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]

    def _all(self):
        return self.conn.execute(
            "SELECT id, source, category, title, content FROM knowledge"
        ).fetchall()

    def search(self, query, top_k=3):
        """二元组 + IDF 加权检索：稀有词（如“续航”）比常见词（如“耳机”）更重要。"""
        qb = _bigrams(query)
        if not qb:
            return []
        rows = self._all()
        n = len(rows)
        # 统计每个二元组出现在多少个片段里（文档频率），用于 IDF 加权
        df = {}
        for r in rows:
            for g in _bigrams(f"{r['title']} {r['content']}"):
                df[g] = df.get(g, 0) + 1

        scored = []
        for r in rows:
            searchable = f"{r['title']} {r['content']}"  # 标题也参与检索
            cb = _bigrams(searchable)
            # 简版 IDF：n/df，稀有词权重更高；常见词（如“耳机”）被压低
            score = sum(n / df.get(g, 1) for g in qb if g in cb)
            if _norm(query) in _norm(searchable):
                score += 3.0  # 整串命中强加权
            if score > 0:
                scored.append((score, r))
        scored.sort(key=lambda x: -x[0])
        return [
            {
                "id": r["id"], "source": r["source"], "category": r["category"],
                "title": r["title"], "content": r["content"],
                "score": round(s, 3),
            }
            for s, r in scored[:top_k]
        ]
