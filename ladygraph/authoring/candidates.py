"""Candidate terms: what the builder is asked to decide. Found by patterns over the passage texts, counted, and capped."""
import re
from collections import Counter
from dataclasses import dataclass
from typing import Iterable

from ladygraph.authoring.config import Candidates


@dataclass(frozen=True)
class Candidate:
    term: str
    count: int          # passages that contain it
    context: str        # the first line that contains it, cut to 140 characters


def find_candidates(texts: Iterable[str], cfg: Candidates, known: Iterable[str] = ()) -> list[Candidate]:
    patterns = [re.compile(p) for p in cfg.patterns]
    ignore = [re.compile(p) for p in cfg.ignore]
    skip = {k.lower() for k in known}
    count: Counter[str] = Counter()
    context: dict[str, str] = {}
    for text in texts:
        seen: set[str] = set()
        for line in text.splitlines():
            for pattern in patterns:
                for term in pattern.findall(line):
                    if term.lower() in skip or any(i.search(term) for i in ignore) or term in seen:
                        continue
                    seen.add(term)
                    context.setdefault(term, line.strip()[:140])
        count.update(seen)
    ranked = sorted((t for t, n in count.items() if n >= cfg.min_count), key=lambda t: (-count[t], t))
    return [Candidate(t, count[t], context[t]) for t in ranked[:cfg.max_terms]]
