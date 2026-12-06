"""Term hints: the glossary entries that occur in a text, as a note appended to a translation prompt."""
from __future__ import annotations

import re
import unicodedata


def term_hint(text: str, glossary, *, statuses: tuple[str, ...] = ("approved", "proposed"), header: str = "Glossary (use these renderings)") -> str:
    """"\\n\\nGlossary (...): term = rendering; ..." for the terms of `glossary` found in `text`, longest first, or "" when none is.
    A term inside a longer matched term is left out (an acronym that is part of a full name). A proposed term is a hint, not a rule, so it is
    included by default. Whole words only, ignoring case."""
    norm = unicodedata.normalize("NFC", text).lower()
    found: list[tuple[str, str]] = []
    for term in sorted(glossary.terms, key=lambda t: -max(len(v) for v in t.vi)):
        if term.status not in statuses:
            continue
        for form in sorted(term.vi, key=len, reverse=True):
            if re.search(r"(?<!\w)" + re.escape(form) + r"(?!\w)", norm):
                found.append((form, term.en))
                break
    kept = [(f, e) for i, (f, e) in enumerate(found) if not any(f in longer for longer, _ in found[:i])]
    return f"\n\n{header}: " + "; ".join(f"{f} = {e}" for f, e in kept) if kept else ""
