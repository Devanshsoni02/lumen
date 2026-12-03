"""Attaches the exact spoken words to the moment that was on screen when they
were said. Every word lands in exactly one moment, so nothing is dropped here."""

from __future__ import annotations

from bisect import bisect_right

from .manifest import Moment
from .transcript import Word


def attach_words(moments: list[Moment], words: list[Word], sentences: list[dict]) -> None:
    if not moments:
        return
    starts = [m.start for m in moments]

    def owner(t: float) -> int:
        return max(0, bisect_right(starts, t) - 1)

    buckets: list[list[str]] = [[] for _ in moments]
    for w in words:
        # use the word's midpoint: a word straddling a cut belongs where most of it was said
        buckets[owner((w.t0 + w.t1) / 2)].append(w.w)
    for m, toks in zip(moments, buckets):
        m.text = " ".join(toks)
        m.sentence_ids = []
    for s in sentences:
        moments[owner(s["start"])].sentence_ids.append(s["id"])
