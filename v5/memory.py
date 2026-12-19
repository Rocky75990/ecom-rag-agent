# -*- coding: utf-8 -*-
"""
v4 记忆/状态层：SQLite 持久化「会话消息 + 用户画像 + 可观测 trace」。

三张表，对应三种记忆/观测：
- messages     短时记忆：一次会话内的对话轮次（checkpoint 断点恢复的依据）。
- user_profile 长时记忆：跨会话的用户画像（key-value，如「预算=200 以内」）。
- traces       可观测：每个工作流节点的耗时/代价（单位会话成本的计算依据）。
"""
import json
import os
import sqlite3
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "sessions.db"


class SessionStore:
    def __init__(self, db_path=DB_PATH):
        # check_same_thread=False：服务化（FastAPI 线程池）下，连接在别的线程复用，
        # 否则报 "SQLite objects created in a thread can only be used in that same thread"。
        # 注意：多线程并发写需加锁或换连接池，这里演示场景（顺序请求）够用。
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init()

    def _init(self):
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS messages(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                turn INTEGER NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS user_profile(
                user_id TEXT NOT NULL,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, key)
            );
            CREATE TABLE IF NOT EXISTS traces(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                node TEXT NOT NULL,
                meta TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
        self.conn.commit()

    # ---- 短时记忆：会话消息 ----
    def save_message(self, session_id, role, content):
        turn = self._next_turn(session_id)
        self.conn.execute(
            "INSERT INTO messages(session_id, role, content, turn, created_at) VALUES(?,?,?,?,?)",
            (session_id, role, content, turn, self._now()),
        )
        self.conn.commit()

    def get_history(self, session_id, limit=10):
        """返回最近 limit 轮 [{role, content}]，按时间正序（checkpoint 恢复用）。"""
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE session_id=? ORDER BY turn DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def _next_turn(self, session_id):
        row = self.conn.execute(
            "SELECT MAX(turn) AS t FROM messages WHERE session_id=?", (session_id,)
        ).fetchone()
        return (row["t"] or 0) + 1

    # ---- 长时记忆：跨会话用户画像 ----
    def set_profile(self, user_id, key, value):
        self.conn.execute(
            "INSERT INTO user_profile(user_id, key, value, updated_at) VALUES(?,?,?,?) "
            "ON CONFLICT(user_id, key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (user_id, key, value, self._now()),
        )
        self.conn.commit()

    def get_profile(self, user_id):
        if not user_id:
            return {}
        rows = self.conn.execute(
            "SELECT key, value FROM user_profile WHERE user_id=?", (user_id,)
        ).fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ---- 可观测：trace ----
    def add_trace(self, session_id, node, meta):
        self.conn.execute(
            "INSERT INTO traces(session_id, node, meta, created_at) VALUES(?,?,?,?)",
            (session_id, node, json.dumps(meta, ensure_ascii=False), self._now()),
        )
        self.conn.commit()

    def traces(self, session_id=None):
        if session_id:
            rows = self.conn.execute(
                "SELECT session_id, node, meta, created_at FROM traces WHERE session_id=?",
                (session_id,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT session_id, node, meta, created_at FROM traces"
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _now():
        return time.strftime("%Y-%m-%d %H:%M:%S")


class MySQLStore:
    """MySQL 实现（pymysql）：多实例共享同一份画像/trace，生产持久化层。"""

    def __init__(self, host="127.0.0.1", port=3306, user="root", password="", database="ecom", charset="utf8mb4"):
        import pymysql
        self.conn = pymysql.connect(
            host=host, port=port, user=user, password=password,
            database=database, charset=charset, cursorclass=pymysql.cursors.DictCursor,
        )
        self._init()

    def _init(self):
        with self.conn.cursor() as cur:
            cur.execute(
                "CREATE TABLE IF NOT EXISTS messages("
                "id INT AUTO_INCREMENT PRIMARY KEY, session_id VARCHAR(64) NOT NULL,"
                "role VARCHAR(16) NOT NULL, content TEXT NOT NULL,"
                "turn INT NOT NULL, created_at VARCHAR(32) NOT NULL)"
            )
            cur.execute(
                "CREATE TABLE IF NOT EXISTS user_profile("
                "user_id VARCHAR(64) NOT NULL, `key` VARCHAR(64) NOT NULL, value TEXT NOT NULL,"
                "updated_at VARCHAR(32) NOT NULL, PRIMARY KEY (user_id, `key`))"
            )
            cur.execute(
                "CREATE TABLE IF NOT EXISTS traces("
                "id INT AUTO_INCREMENT PRIMARY KEY, session_id VARCHAR(64) NOT NULL,"
                "node VARCHAR(32) NOT NULL, meta TEXT NOT NULL, created_at VARCHAR(32) NOT NULL)"
            )
        self.conn.commit()

    def save_message(self, session_id, role, content):
        turn = self._next_turn(session_id)
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO messages(session_id, role, content, turn, created_at) VALUES(%s,%s,%s,%s,%s)",
                (session_id, role, content, turn, self._now()),
            )
        self.conn.commit()

    def get_history(self, session_id, limit=10):
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT role, content FROM messages WHERE session_id=%s ORDER BY turn DESC LIMIT %s",
                (session_id, limit),
            )
            rows = cur.fetchall()
        return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]

    def _next_turn(self, session_id):
        with self.conn.cursor() as cur:
            cur.execute("SELECT MAX(turn) AS t FROM messages WHERE session_id=%s", (session_id,))
            row = cur.fetchone()
        return (row["t"] or 0) + 1

    def set_profile(self, user_id, key, value):
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO user_profile(user_id, `key`, value, updated_at) VALUES(%s,%s,%s,%s) "
                "ON DUPLICATE KEY UPDATE value=VALUES(value), updated_at=VALUES(updated_at)",
                (user_id, key, value, self._now()),
            )
        self.conn.commit()

    def get_profile(self, user_id):
        if not user_id:
            return {}
        with self.conn.cursor() as cur:
            cur.execute("SELECT `key`, value FROM user_profile WHERE user_id=%s", (user_id,))
            rows = cur.fetchall()
        return {r["key"]: r["value"] for r in rows}

    def add_trace(self, session_id, node, meta):
        with self.conn.cursor() as cur:
            cur.execute(
                "INSERT INTO traces(session_id, node, meta, created_at) VALUES(%s,%s,%s,%s)",
                (session_id, node, json.dumps(meta, ensure_ascii=False), self._now()),
            )
        self.conn.commit()

    def traces(self, session_id=None):
        with self.conn.cursor() as cur:
            if session_id:
                cur.execute("SELECT session_id, node, meta, created_at FROM traces WHERE session_id=%s", (session_id,))
            else:
                cur.execute("SELECT session_id, node, meta, created_at FROM traces")
            return cur.fetchall()

    @staticmethod
    def _now():
        return time.strftime("%Y-%m-%d %H:%M:%S")


def build_store(config):
    """按 config.store.provider 选后端（sqlite | mysql），环境变量可覆盖（docker-compose 用）。"""
    cfg = config.get("store", {})
    provider = os.environ.get("STORE_PROVIDER", cfg.get("provider", "sqlite"))
    if provider == "mysql":
        return MySQLStore(
            host=os.environ.get("MYSQL_HOST", cfg.get("host", "127.0.0.1")),
            port=int(os.environ.get("MYSQL_PORT", cfg.get("port", 3306))),
            user=os.environ.get("MYSQL_USER", cfg.get("user", "root")),
            password=os.environ.get("MYSQL_PASSWORD", cfg.get("password", "")),
            database=os.environ.get("MYSQL_DATABASE", cfg.get("database", "ecom")),
        )
    return SessionStore(cfg.get("path", DB_PATH))
