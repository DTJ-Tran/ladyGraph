"""Text longer than a tagger can take: cut it into overlapping word windows, tag each, move the spans back, merge.

A fixed-shape model takes a few words (the converted GLiNER: 28 subwords, a 13-word sentence did not fit). `recognize_windowed` makes the
call work on any text: windows of `size` words that overlap by `overlap` words (so a name cut at one edge is whole in the next), a window the
tagger still cannot take is cut in half and retried, and the spans come back in the coordinates of the full text, merged so an entity found
twice is kept once. A single word the tagger cannot take is dropped.
"""
from __future__ import annotations

import re
from collections.abc import Sequence

from ladygraph.ner.base import Span, SpanTagger
from ladygraph.ner.labels import merge_spans, recognize_all

_WORD = re.compile(r"\S+")


def word_windows(text: str, size: int, overlap: int = 2) -> list[tuple[int, str]]:
    """[(character offset of the window in `text`, window text)], `size` words each, stepping `size - overlap` words."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError(f"need size >= 1 and 0 <= overlap < size, got size={size}, overlap={overlap}")
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    out, i = [], 0
    while i < len(words):
        j = min(i + size, len(words))
        out.append((words[i][0], text[words[i][0]:words[j - 1][1]]))
        if j == len(words):
            break
        i += size - overlap
    return out


def _tag(tagger: SpanTagger, text: str, labels: Sequence[str], size: int, overlap: int, threshold: float, flat: bool, base: int) -> list[Span]:
    windows = word_windows(text, size, overlap)
    results = recognize_all(tagger, [w for _, w in windows], labels, threshold=threshold, flat=flat)
    spans: list[Span] = []
    for (offset, window), found in zip(windows, results):
        if found is not None:
            spans += [Span(s.start + offset + base, s.end + offset + base, s.text, s.label, s.score) for s in found]
        elif size > 1:                                        # too big for the model: halve it and try again
            half = max(1, size // 2)
            spans += _tag(tagger, window, labels, half, min(overlap, half - 1), threshold, flat, base + offset)
    return spans


def recognize_windowed(tagger: SpanTagger, text: str, labels: Sequence[str], *, size: int = 10, overlap: int = 2,
                       threshold: float = 0.5, flat: bool = True) -> list[Span]:
    """The spans of one long text, in its own coordinates. `size` words per window: start below the tagger's limit (`LiteRtGliner.max_words`)."""
    if not text.strip():
        return []
    return merge_spans([_tag(tagger, text, labels, size, min(overlap, size - 1), threshold, flat, 0)], flat=flat)
