"""Spans as candidates: the join between a tagger and the extractor's grounding.

`LlmOkfExtractor` grounds each candidate by finding its `quote` in a changed passage (`locate_quote`), which is what makes it evidence. A span
already is a quote: its text came from the passage. So a tagger-based extractor maps labels to ontology types, builds candidates here, and
hands them to the same grounding step. The description is a plain template, since a tagger cannot say what a term means in the passage;
`describe` replaces it.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping

from ladygraph.ner.base import Span


def _default_description(span: Span) -> str:
    return f"{span.label}: {span.text}"


def spans_to_candidates(spans: Iterable[Span], label_to_type: Mapping[str, str], *, min_score: float = 0.0,
                        describe: Callable[[Span], str] = _default_description) -> list[dict]:
    """Candidate dicts (word, type, description, quote) with the shape of the extraction schema's candidate.
    A label that is not in `label_to_type` is skipped. One candidate per (word, type): the highest score, first seen on a tie."""
    best: dict[tuple[str, str], Span] = {}
    for span in spans:
        type_ = label_to_type.get(span.label)
        text = span.text.strip()
        if type_ is None or not text or span.score < min_score:
            continue
        key = (text.lower(), type_)
        if key not in best or span.score > best[key].score:
            best[key] = span
    return [{"word": s.text.strip(), "type": label_to_type[s.label], "description": describe(s), "quote": s.text.strip()}
            for s in sorted(best.values(), key=lambda s: (s.start, s.end))]
