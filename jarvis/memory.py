"""Long-term memory + saved conversations, in one SQLite file.

Memories are short facts ("Emilian studies at ETTI, year 3"). Each one is stored with an
embedding vector, so recall works by meaning, not exact words. If the embedding model is
unavailable, recall falls back to keyword overlap so the agent keeps working.
"""
import json
import math
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import httpx

from .llm.base import ToolCall

Embedder = Callable[[list[str]], list[list[float]]]


def ollama_embedder(url: str = "http://localhost:11434", model: str = "nomic-embed-text") -> Embedder:
    def embed(texts: list[str]) -> list[list[float]]:
        r = httpx.post(f"{url.rstrip('/')}/api/embed", json={"model": model, "input": texts}, timeout=60)
        r.raise_for_status()
        return r.json()["embeddings"]
    return embed


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if len(w) > 2}


@dataclass
class Memory:
    id: int
    text: str
    created_at: float
    score: float = 0.0


SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  text TEXT NOT NULL,
  embedding TEXT,               -- JSON list of floats, NULL if the embedder was down
  created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
  session_id TEXT NOT NULL,
  idx INTEGER NOT NULL,
  data TEXT NOT NULL,           -- one neutral history entry as JSON
  created_at REAL NOT NULL,
  PRIMARY KEY (session_id, idx)
);
"""


class MemoryStore:
    # 0.6: measured on nomic-embed-text, right answers score >= ~0.62, unrelated facts <= ~0.56
    def __init__(self, path: Path | str, embedder: Embedder | None = None, min_score: float = 0.6):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.lock = threading.Lock()   # tools run in worker threads
        self.embedder = embedder
        self.min_score = min_score

    # ---------- embeddings ----------
    def _embed(self, text: str) -> list[float] | None:
        if not self.embedder:
            return None
        try:
            return self.embedder([text])[0]
        except Exception:
            return None

    # ---------- memories ----------
    def add(self, text: str) -> Memory:
        text = text.strip()
        if not text:
            raise ValueError("empty memory")
        emb = self._embed(text)
        # near-duplicate? update instead of storing the same fact twice
        if emb:
            for m in self.search(text, k=1, min_score=0.92):
                with self.lock:
                    self.db.execute("UPDATE memories SET text=?, embedding=?, created_at=? WHERE id=?",
                                    (text, json.dumps(emb), time.time(), m.id))
                    self.db.commit()
                return Memory(m.id, text, time.time())
        now = time.time()
        with self.lock:
            cur = self.db.execute("INSERT INTO memories (text, embedding, created_at) VALUES (?,?,?)",
                                  (text, json.dumps(emb) if emb else None, now))
            self.db.commit()
        return Memory(cur.lastrowid, text, now)

    def all(self) -> list[Memory]:
        with self.lock:
            rows = self.db.execute("SELECT id, text, created_at FROM memories ORDER BY id").fetchall()
        return [Memory(*r) for r in rows]

    def delete(self, memory_id: int) -> bool:
        with self.lock:
            cur = self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
            self.db.commit()
        return cur.rowcount > 0

    def search(self, query: str, k: int = 5, min_score: float | None = None) -> list[Memory]:
        min_score = self.min_score if min_score is None else min_score
        with self.lock:
            rows = self.db.execute("SELECT id, text, embedding, created_at FROM memories").fetchall()
        if not rows:
            return []
        q = self._embed(query)
        scored = []
        qw = _words(query)
        for mid, text, emb, created in rows:
            if q and emb:
                s = cosine(q, json.loads(emb))
            else:  # keyword fallback
                tw = _words(text)
                s = len(qw & tw) / max(1, len(qw)) if qw else 0.0
                s = 0.6 + 0.4 * s if s else 0.0  # put keyword hits on a comparable scale
            if s >= min_score:
                scored.append(Memory(mid, text, created, round(s, 3)))
        scored.sort(key=lambda m: m.score, reverse=True)
        return scored[:k]

    # ---------- conversations ----------
    @staticmethod
    def _encode(entry: dict) -> str:
        e = dict(entry)
        if e.get("role") == "assistant":
            e["tool_calls"] = [asdict(c) for c in e.get("tool_calls", [])]
            raw = e.get("raw")
            if raw is not None:
                try:   # Anthropic content blocks -> plain dicts (the API accepts them back)
                    e["raw"] = [b.model_dump(exclude_none=True) if hasattr(b, "model_dump") else b for b in raw]
                except Exception:
                    e["raw"] = None
        return json.dumps(e, ensure_ascii=False, default=str)

    @staticmethod
    def _decode(data: str) -> dict:
        e = json.loads(data)
        if e.get("role") == "assistant":
            e["tool_calls"] = [ToolCall(**c) for c in e.get("tool_calls", [])]
        return e

    def save_history(self, session_id: str, history: list[dict], start: int = 0) -> None:
        now = time.time()
        with self.lock:
            self.db.executemany(
                "INSERT OR REPLACE INTO messages (session_id, idx, data, created_at) VALUES (?,?,?,?)",
                [(session_id, i, self._encode(h), now) for i, h in enumerate(history[start:], start)],
            )
            self.db.commit()

    def load_history(self, session_id: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT data FROM messages WHERE session_id=? ORDER BY idx", (session_id,)).fetchall()
        return [self._decode(r[0]) for r in rows]

    def delete_session(self, session_id: str) -> None:
        with self.lock:
            self.db.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            self.db.commit()
