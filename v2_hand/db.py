from pathlib import Path
import re
import json
import sqlite3
import math

def parse_manual(path:Path):
    chunks = []
    text = path.read_text(encoding="utf-8")

    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue

        lines = [l.strip() for l in block.split("\n") if l.strip()]
        if not lines:
            continue

        head, body = lines[0], lines[1:]
        section = head[1:-1].strip() if head.startswith("【") else head

        if body and all((":" in l) or ("：" in l) for l in body):
            for l in body:
                key = re.split(r"[:：]", l, 1)[0].strip()
                if not key:
                    continue

                chunks.append({
                    "source": path.stem,
                    "category": "spec",
                    "title": key,
                    "content": l,
                })
        else:
            if not body:
                continue
            chunks.append({
                "source": path.stem,
                "category": "spec",
                "title": section,
                "content": " ".join(body),
            })

    return chunks

def parse_faq(path: Path):
    chunks = []
    data = json.loads(path.read_text(encoding="utf-8"))

    for item in data:
        chunks.append({"source": path.stem, "category": "faq", "title": item["title"],
                       "content": item.get("answer", item.get("a", ""))})
    return chunks

def parse_policy(path: Path):
    chunks = []
    data = json.loads(path.read_text(encoding="utf-8"))

    for item in data:
        chunks.append({"source": path.stem, "category": "policy", "title": item["title"], "content": item["content"]})
    return chunks

def _norm(s: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s.lower())

def _bigrams(s:str):
    s = _norm(s)
    if len(s) < 2:
        return [s] if s else []
    return [s[i:i + 2] for i in range(len(s) - 1)]

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "knowledge.db"

class BM25Retriever:
    def __init__(self, db_path=DB_PATH, auto_seed=True, k1=1.5, b=0.75):
        self.conn = sqlite3.connect(str(db_path))
        self.conn.row_factory = sqlite3.Row
        self.k1, self.b = k1, b
        self._init_schema()
        if auto_seed and self.count() == 0:
            self.seed()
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
            doc_id = f"{c['source']}:{c['title']}"
            self.conn.execute(
                "INSERT INTO knowledge(doc_id, source, category, title, content) VALUES(?,?,?,?,?)",
                (doc_id, c["source"], c["category"], c["title"], c["content"]),
            )

        self.conn.commit()
        return len(chunks)

    def count(self):
        return self.conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]

    def _all(self):
        return self.conn.execute(
            "SELECT doc_id, source, category, title, content FROM knowledge"
        ).fetchall()

    def _build_index(self):
        self.docs = []
        self.df = {}
        total_len = 0

        for r in self._all():
            text = f"{r['title']} {r['content']}"
            toks = _bigrams(text)
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1

            self.docs.append({
                "doc_id": r["doc_id"], "source": r["source"], "category": r["category"],
                "title": r["title"], "content": r["content"], "tf": tf, "len": len(toks),
            })
            total_len += len(toks)
        self.n = len(self.docs)
        self.avgdl = total_len / self.n if self.n else 0.0

    def search(self, query, top_k=5):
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
                score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * d["len"] / avgdl))
            if score <= 0:
                continue

            title_bigrams = set(_bigrams(d["title"]))
            score += 1.0 * sum(1 for t in qtoks if t in title_bigrams)

            if _norm(query) in _norm(d["title"] + d["content"]):
                score += 2.0

            scored.append((score, d))
        scored.sort(key=lambda x: -x[0])

        return [
            {
                "doc_id": d["doc_id"], "source": d["source"],
                "title": d["title"], "content": d["content"],
                "score": round(s, 3),
            }
            for s, d in scored[:top_k]
        ]

