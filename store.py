import json
import math
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class Passage:
    id: str
    source: str
    text: str


LOCAL_EMBEDDING_MODEL = "hashed-words-v1"


def local_embeddings(texts: list[str]) -> list[list[float]]:
    vectors = []
    for text in texts:
        vector = [0.0] * 2048
        tokens = re.findall(r"\w+", text.casefold()) or [text.strip()]
        for token in set(tokens):
            digest = blake2b(token.encode("utf-8"), digest_size=4).digest()
            vector[int.from_bytes(digest, "little") % len(vector)] += 1
        vectors.append(vector)
    return vectors


def chunk(text: str) -> list[str]:
    words = text.split()
    return [
        " ".join(words[start:start + 220])
        for start in range(0, len(words), 180)
        if start == 0 or start + 40 < len(words)
    ]


class VectorStore:
    def __init__(
        self, path: Path, model: str, embed: Callable[[list[str]], list[list[float]]]
    ):
        self.path = path
        self.model = model
        self.embed = embed
        with closing(sqlite3.connect(path)) as db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS passages (
                    model TEXT, source TEXT, position INTEGER, text TEXT, vector TEXT,
                    PRIMARY KEY (model, source, position)
                )
            """)

    @staticmethod
    def normalize(vector: list[float]) -> list[float]:
        norm = math.hypot(*vector)
        if not norm or not math.isfinite(norm):
            raise ValueError("Embedding must have a finite nonzero norm")
        return [value / norm for value in vector]

    def ingest(self, source: str, text: str) -> int:
        passages = chunk(text)
        rows = []
        for start in range(0, len(passages), 32):
            batch = passages[start:start + 32]
            for position, (passage, vector) in enumerate(
                zip(batch, self.embed(batch), strict=True), start=start
            ):
                rows.append((self.model, source, position, passage, json.dumps(self.normalize(vector))))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("DELETE FROM passages WHERE model = ? AND source = ?", (self.model, source))
            db.executemany("INSERT INTO passages VALUES (?, ?, ?, ?, ?)", rows)
        return len(rows)

    def search(self, query: str, limit: int) -> list[Passage]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT source, position, text, vector FROM passages WHERE model = ? ORDER BY source, position",
                (self.model,),
            ).fetchall()
        if not rows:
            return []
        vector, = self.embed([query])
        query_vector = self.normalize(vector)
        ranked = []
        for source, position, text, stored_vector in rows:
            similarity = math.fsum(
                a * b for a, b in zip(query_vector, json.loads(stored_vector), strict=True)
            )
            ranked.append((similarity, Passage(f"{source}#{position + 1}", source, text)))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [passage for _, passage in ranked[:limit]]
