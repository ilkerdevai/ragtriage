"""A small Okapi BM25 index, used as a lexical second opinion on retrieval."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from .text import content_tokens


class BM25:
    def __init__(self, documents: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._docs = [Counter(content_tokens(d)) for d in documents]
        self._lengths = [sum(c.values()) for c in self._docs]
        self._avg = (sum(self._lengths) / len(self._lengths)) if self._lengths else 0.0
        df: Counter[str] = Counter()
        for counts in self._docs:
            df.update(counts.keys())
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = content_tokens(query)
        out = []
        for counts, length in zip(self._docs, self._lengths, strict=True):
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self._avg) if self._avg else self.k1
            for term in terms:
                tf = counts.get(term)
                if tf:
                    score += self._idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out.append(score)
        return out

    def rank_of(self, query: str, index: int) -> int:
        """1-based rank of document ``index`` for ``query`` (ties share the better rank)."""
        scores = self.scores(query)
        target = scores[index]
        return 1 + sum(1 for s in scores if s > target)
