"""The indexed corpus: where evidence should live."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from .bm25 import BM25
from .io import to_chunk
from .models import Chunk
from .text import coverage


@dataclass
class Location:
    index: int
    coverage: float


class Corpus:
    """Every chunk in your index, in document order.

    Chunks that share a ``doc_id`` are ordered by ``position`` (or by the
    order they were given in). Chunks without a ``doc_id`` are assumed to be
    in reading order, so consecutive chunks are treated as neighbours.
    """

    def __init__(self, chunks: Iterable[object]) -> None:
        self.chunks: list[Chunk] = [to_chunk(c) for c in chunks]
        for i, chunk in enumerate(self.chunks):
            if chunk.id is None:
                chunk.id = f"chunk-{i + 1}"
        self._next = self._build_adjacency()
        self._bm25: BM25 | None = None

    def __len__(self) -> int:
        return len(self.chunks)

    def _build_adjacency(self) -> dict[int, int]:
        groups: dict[str | None, list[int]] = {}
        for i, chunk in enumerate(self.chunks):
            groups.setdefault(chunk.doc_id, []).append(i)
        nxt: dict[int, int] = {}
        for members in groups.values():
            ordered = sorted(members, key=lambda i: (self.chunks[i].position is None, self.chunks[i].position or 0, i))
            for a, b in pairwise(ordered):
                nxt[a] = b
        return nxt

    @property
    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([c.text for c in self.chunks])
        return self._bm25

    def locate(self, needle: str, threshold: float) -> Location | None:
        """The chunk that best contains ``needle``, if any chunk does."""
        best: Location | None = None
        for i, chunk in enumerate(self.chunks):
            cov = coverage(needle, chunk.text)
            if cov >= threshold and (best is None or cov > best.coverage):
                best = Location(i, cov)
        return best

    def find_split(self, needle: str, threshold: float) -> tuple[int, int] | None:
        """Two neighbouring chunks that only contain ``needle`` together."""
        partial = {i: coverage(needle, c.text) for i, c in enumerate(self.chunks)}
        best: tuple[float, tuple[int, int]] | None = None
        for a, b in self._next.items():
            if partial[a] == 0 or partial[b] == 0:
                continue
            joined = coverage(needle, self.chunks[a].text + " " + self.chunks[b].text)
            if joined >= threshold and (best is None or joined > best[0]):
                best = (joined, (a, b))
        return best[1] if best else None

    def lexical_rank(self, question: str, index: int) -> int:
        return self.bm25.rank_of(question, index)

    def ids(self, indices: Sequence[int]) -> list[str]:
        return [str(self.chunks[i].id) for i in indices]
