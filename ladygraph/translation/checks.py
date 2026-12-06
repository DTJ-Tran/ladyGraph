"""Checks on a translation, as a function `check(source, translation) -> [problems]`; an empty list means it passed."""
from __future__ import annotations

from collections.abc import Callable, Sequence

from ladygraph.translation.aligned import numbers_match

Check = Callable[[str, str], list[str]]


def basic(source: str, translation: str) -> list[str]:
    """Empty answer, or numbers that differ from the source's. Needs no language knowledge."""
    if not translation.strip():
        return ["empty answer"]
    return [] if numbers_match(source, translation) else ["numbers differ from the source"]


def make_check(glossary=None, extra: Sequence[Check] = ()) -> Check:
    """`basic`, plus the term-list gate of `ladygraph.llm.translate` when a Glossary is given, plus any checks of your own.
    The gate was written for one language pair, so pass a glossary only when it fits yours."""
    def check(source: str, translation: str) -> list[str]:
        problems = basic(source, translation)
        if glossary is not None and translation.strip():
            from ladygraph.llm.translate import gate
            problems += gate(source, translation, glossary)
        for fn in extra:
            problems += fn(source, translation)
        return list(dict.fromkeys(problems))
    return check
