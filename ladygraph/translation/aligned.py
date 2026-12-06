"""Aligned translation: the map between a source span and its translation is exact because the cuts are ours.

A passage is cut into one segment per non-empty line, each with its offset in the passage as ladyGraph reads it (`faithful` text). The segments go
to the model as numbered lines in ONE call, so the model keeps the passage context; the numbering is parsed back, and only the segments that did
not come back are translated again, one by one. Measured on one document (24 chunks): the numbering came back valid on all 24 first tries.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import BaseModel, ConfigDict

from ladygraph.core.normalize import faithful

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_LINE = re.compile(r"^\s*\[(\d+)\]\s*(.*\S)\s*$")


class AlignedConfig(BaseModel):
    """The wording of the two prompts. Defaults name no language and no domain."""
    model_config = ConfigDict(extra="forbid")
    source_language: str = "the source language"
    target_language: str = "English"
    domain: str = "text"                              # "bank policy text": what the passages are
    keep: str = "Keep numbers, percentages, acronyms and formulas exactly; keep proper names as written."

    def numbered(self, lines: str) -> str:
        return (f"Translate each numbered line of {self.domain} from {self.source_language} into {self.target_language}. Output exactly one line per "
                f"input line, in the form [n] translation. Do not merge, split, skip or reorder lines. {self.keep} Output only the numbered lines.\n\n{lines}")

    def single(self, text: str) -> str:
        return (f"Translate this line of {self.domain} from {self.source_language} into {self.target_language}. {self.keep} "
                f"Output only the translation.\n\n{text}")


@dataclass(frozen=True)
class Segment:
    start: int          # in the faithful passage
    length: int
    text: str           # faithful(line): equal to passage[start:start + length]


def segments(raw: str) -> tuple[str, list[Segment]]:
    """(the faithful passage, one Segment per non-empty line). Offsets index the faithful passage, the text evidence is located in."""
    passage, cursor, out = faithful(raw), 0, []
    for line in (ln for ln in raw.splitlines() if ln.strip()):
        norm = faithful(line)
        pos = passage.find(norm, cursor)
        if pos < 0:
            raise ValueError(f"segment {norm[:40]!r} is not in its own passage")
        out.append(Segment(pos, len(norm), norm))
        cursor = pos + len(norm)
    return passage, out


def parse_numbered(reply: str, n: int) -> dict[int, str]:
    """{number: text} for the lines of `reply` that read `[k] text` with 1 <= k <= n. The first line of a number wins."""
    got: dict[int, str] = {}
    for line in reply.splitlines():
        m = _LINE.match(line)
        if m and 1 <= int(m.group(1)) <= n:
            got.setdefault(int(m.group(1)), m.group(2))
    return got


def numbers_match(source: str, translation: str) -> bool:
    """The same numbers, as a multiset: a dropped or changed digit is the error that matters most in a rule."""
    return sorted(_NUM.findall(source)) == sorted(_NUM.findall(translation))


@dataclass
class Aligned:
    segments: list[Segment]
    translations: list[str]
    first_try_ok: bool                                  # the numbered reply had every line
    refilled: int                                       # segments translated again one by one
    numbers_ok: list[bool] = field(default_factory=list)


class AlignedTranslator:
    """`ask(prompt) -> reply text`: any model, local or remote. `hint` (a term list, a note) is appended to every prompt."""

    def __init__(self, ask: Callable[[str], str], config: AlignedConfig | None = None):
        self.ask, self.config = ask, config or AlignedConfig()

    def translate(self, raw: str, hint: str = "") -> Aligned:
        _, segs = segments(raw)
        if not segs:
            return Aligned([], [], True, 0)
        lines = "\n".join(f"[{i}] {s.text}" for i, s in enumerate(segs, 1))
        got = parse_numbered(self.ask(self.config.numbered(lines) + hint), len(segs))
        first_ok, refilled = len(got) == len(segs), 0
        for i in range(1, len(segs) + 1):
            if i not in got:
                got[i] = self.ask(self.config.single(segs[i - 1].text) + hint).strip()
                refilled += 1
        english = [got[i] for i in range(1, len(segs) + 1)]
        return Aligned(segs, english, first_ok, refilled, [numbers_match(s.text, e) for s, e in zip(segs, english)])
