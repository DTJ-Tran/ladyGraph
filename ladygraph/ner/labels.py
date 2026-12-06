"""Working with a tagger that carries few labels per call: split the labels, run each group, merge the spans."""
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Sequence

from ladygraph.ner.base import Span, SpanTagger


def clashes(a_start: int, a_end: int, b_start: int, b_end: int, *, flat: bool) -> bool:
    """Whether two spans (end exclusive, in any unit: characters or words) cannot both be kept. The same span under two labels clashes;
    disjoint spans do not; overlapping ones clash, except nested ones when `flat` is False."""
    if (a_start, a_end) == (b_start, b_end):
        return True
    if a_start >= b_end or b_start >= a_end:
        return False
    if flat:
        return True
    nested = (a_start <= b_start and a_end >= b_end) or (b_start <= a_start and b_end >= a_end)
    return not nested


def _clash(a: Span, b: Span, flat: bool) -> bool:
    return clashes(a.start, a.end, b.start, b.end, flat=flat)


def merge_spans(groups: Iterable[Sequence[Span]], *, flat: bool = True) -> list[Span]:
    """One list of spans that do not clash, from several lists (for example, one per group of labels). Highest score first wins; ties go to
    the earlier, then the longer span. Same rules as the model's own decoder, so merging after the fact gives what one big call would."""
    ranked = sorted((s for g in groups for s in g), key=lambda s: (-s.score, s.start, -(s.end - s.start)))
    kept: list[Span] = []
    for span in ranked:
        if not any(_clash(span, k, flat) for k in kept):
            kept.append(span)
    return sorted(kept, key=lambda s: (s.start, s.end))


def _groups(labels: Sequence[str], per_call: int | None) -> list[list[str]]:
    labels = list(dict.fromkeys(labels))
    if not per_call or per_call >= len(labels):
        return [labels]
    return [labels[i:i + per_call] for i in range(0, len(labels), per_call)]


def _combine(runs: list[list[list[Span] | None]], flat: bool) -> list[list[Span] | None]:
    return [None if any(run[i] is None for run in runs) else merge_spans((run[i] for run in runs), flat=flat) for i in range(len(runs[0]))]


def recognize_all(tagger: SpanTagger, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
    """`tagger.recognize` for any number of labels. A text one group skipped is skipped (None) in the answer."""
    runs = [tagger.recognize(texts, group, threshold=threshold, flat=flat) for group in _groups(labels, tagger.labels_per_call)]
    return _combine(runs, flat)


async def arecognize_all(tagger: SpanTagger, texts: Sequence[str], labels: Sequence[str], *, threshold: float = 0.5, flat: bool = True) -> list[list[Span] | None]:
    runs = await asyncio.gather(*(tagger.arecognize(texts, group, threshold=threshold, flat=flat) for group in _groups(labels, tagger.labels_per_call)))
    return _combine(list(runs), flat)
