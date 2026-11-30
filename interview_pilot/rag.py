"""Небольшой офлайн-RAG по базе знаний: TF-IDF + косинусная близость.

Намеренно не используются внешние embedding-модели/векторные БД - для
небольшой базы markdown-документов этого достаточно, и это убирает
зависимость от ещё одного сетевого API.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .config import DATA_DIR

_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) > 2]


@dataclass
class Chunk:
    source: str
    heading: str
    text: str
    term_freq: Counter


class KnowledgeBase:
    def __init__(self, knowledge_dir: Path | None = None) -> None:
        self.knowledge_dir = knowledge_dir or (DATA_DIR / "knowledge")
        self.chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._load()

    def _load(self) -> None:
        for path in sorted(self.knowledge_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            heading = text.splitlines()[0].lstrip("# ").strip() if text else path.stem
            for para in text.split("\n\n"):
                para = para.strip()
                if len(para) < 40 or para.startswith("# "):
                    continue
                self.chunks.append(Chunk(path.stem, heading, para, Counter(_tokenize(para))))
        self._build_idf()

    def _build_idf(self) -> None:
        n_docs = len(self.chunks) or 1
        doc_freq: Counter = Counter()
        for chunk in self.chunks:
            doc_freq.update(chunk.term_freq.keys())
        self._idf = {term: math.log((n_docs + 1) / (df + 1)) + 1 for term, df in doc_freq.items()}

    def _vector(self, term_freq: Counter) -> dict[str, float]:
        return {term: freq * self._idf.get(term, 0.0) for term, freq in term_freq.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        common = set(a) & set(b)
        if not common:
            return 0.0
        dot = sum(a[t] * b[t] for t in common)
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        query_vec = self._vector(Counter(_tokenize(query)))
        if not query_vec:
            return []
        scored = []
        for chunk in self.chunks:
            score = self._cosine(query_vec, self._vector(chunk.term_freq))
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            {"source": chunk.source, "heading": chunk.heading, "text": chunk.text, "score": round(score, 3)}
            for score, chunk in scored[:top_k]
        ]


_kb: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb
