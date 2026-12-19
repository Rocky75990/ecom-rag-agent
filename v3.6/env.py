# -*- coding: utf-8 -*-
"""极简 .env 加载器：把 .env 里的 KEY=VALUE 读进 os.environ（不覆盖已存在的值）。"""
import os
from pathlib import Path


def load_env(path=None):
    if path is None:
        path = Path(__file__).resolve().parent / ".env"
    path = Path(path)
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, value)
