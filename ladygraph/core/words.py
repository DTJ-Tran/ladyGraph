"""Matching a question against the words a human declared for a concept.

A configuration keyword is a human-declared User word: what people type for a concept. It is either a phrase
(`hồ sơ rfc`) or a clause that follows the routing syntax of the host_app backend: terms joined by `&` must all
appear and a term that starts with `!` must not (`thay đổi & request & !huỷ`). A clause with no positive term never
matches. Matching is lossy on purpose (`core.normalize.for_matching`): case, accents and punctuation are ignored, so a
question typed without accents still finds the word. A term matches whole words only, so `rfc` does not match `rfcs`.

A code is never cut. `qt.it.007` and `QT-IT-007` are the same code, and so are `PL01B` and `PL01 B`: a form code with
one variant letter is a single unit however it is spaced. Other phrases are left as written, so `pl01 qt.it.007`
(form PL01 of document QT.IT.007) is still one keyword and `pl01 quy` is not joined.
"""
import re
from functools import cache

from .normalize import for_matching

_VARIANT = re.compile(r"\b([a-z]{1,3}\d{1,3}) ([a-z])\b")      # "pl01 b": a form code and its variant letter


def canonical(normalized: str) -> str:
    """Join a form code to its variant letter, on text that `for_matching` has already normalized."""
    return _VARIANT.sub(r"\1\2", normalized)

MIN_TERM = 2                          # a one-character term would match almost any question


@cache
def split_clause(clause: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The normalized positive and negative terms of a clause."""
    parts = [p.strip() for p in clause.split("&") if p.strip()]
    positive = tuple(t for t in (canonical(for_matching(p)) for p in parts if not p.startswith("!")) if t)
    negative = tuple(t for t in (canonical(for_matching(p[1:])) for p in parts if p.startswith("!")) if t)
    return positive, negative


def positive_terms(clause: str) -> list[str]:
    """The terms of a clause that must appear, as written (with their accents), for showing a person."""
    return [p.strip() for p in clause.split("&") if p.strip() and not p.strip().startswith("!")]


def prepare_question(question: str) -> str:
    """The question in the form `matches` needs, so it is normalized once per search."""
    return f" {canonical(for_matching(question))} "


def matches(prepared_question: str, clause: str) -> bool:
    positive, negative = split_clause(clause)
    if not positive or any(len(t) < MIN_TERM for t in positive):
        return False
    return (all(f" {t} " in prepared_question for t in positive)
            and not any(f" {t} " in prepared_question for t in negative))
