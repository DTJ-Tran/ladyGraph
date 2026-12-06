"""Verification: a second model reads (source, translation) pairs and reports what is wrong, in a fixed vocabulary of error types.

The verifier is any `LlmClient`. The model that checks should be stronger than the one that translated; through a gateway that can be a hosted
model such as Claude (an alias served by the gateway you run: ladyGraph never calls it directly). A verdict is a REPORT. It never edits a
translation and never marks a concept verified: what to do with `major` is the caller's choice (`verifier_check` turns it into an escalation check).

Lesson kept from the experiment: verdicts came back attached to the wrong item (6 of 29 in one baseline). So each verdict must echo the first
characters of its source, and a verdict whose echo does not match is replaced by `unchecked`, never trusted.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from ladygraph.llm.base import LlmClient

log = logging.getLogger("ladygraph.translation.verify")
ECHO = 40
ERROR_TYPES = ("untranslated", "name_mistranslated", "wrong_term", "number_dropped_or_changed", "meaning_changed", "added_text", "missing_text")


class VerdictError(BaseModel):
    type: Literal["untranslated", "name_mistranslated", "wrong_term", "number_dropped_or_changed", "meaning_changed", "added_text", "missing_text"]
    source: str = ""
    translation: str = ""
    correct: str = ""


class Verdict(BaseModel):
    id: str
    verdict: Literal["ok", "minor", "major", "unchecked"]
    errors: list[VerdictError] = []
    note: str = ""


class _Item(BaseModel):
    source_start: str = Field(description=f"the first {ECHO} characters of the source, copied exactly")
    verdict: Literal["ok", "minor", "major"]
    errors: list[VerdictError] = []
    note: str = ""


class _Batch(BaseModel):
    verdicts: list[_Item]


class Verifier(Protocol):
    def verify(self, pairs: Sequence[tuple[str, str, str]]) -> list[Verdict]:
        """`pairs` are (id, source, translation). One verdict per pair, in the same order."""
        ...


class LlmVerifier:
    def __init__(self, llm: LlmClient, *, source_language: str = "the source language", target_language: str = "English",
                 domain: str = "text", batch: int = 8):
        self.llm, self.batch = llm, batch
        self.system = (f"You check translations of {domain} from {source_language} into {target_language}. For each item decide: ok (no error), minor "
                       f"(a small slip that does not change a rule), or major (a wrong term, a wrong or invented name, a changed or dropped number, a "
                       f"changed meaning). List each error with its type ({', '.join(ERROR_TYPES)}), the source words, the translation words and the "
                       f"correct rendering. Copy the first {ECHO} characters of each source into source_start. Answer for every item, in order.")

    def verify(self, pairs: Sequence[tuple[str, str, str]]) -> list[Verdict]:
        out: list[Verdict] = []
        for i in range(0, len(pairs), self.batch):
            chunk = pairs[i:i + self.batch]
            prompt = "\n\n".join(f"### item {n}\nSOURCE:\n{s}\nTRANSLATION:\n{t}" for n, (_, s, t) in enumerate(chunk, 1))
            reply = self.llm.complete(self.system, prompt, _Batch)
            for n, (pid, source, _) in enumerate(chunk):
                item = reply.verdicts[n] if n < len(reply.verdicts) else None
                if item is None or item.source_start.strip()[:ECHO] != source.strip()[:ECHO]:
                    log.warning("verdict %d of a batch does not match its source: not trusted", n + 1)
                    out.append(Verdict(id=pid, verdict="unchecked", note="the verdict did not echo this source"))
                else:
                    out.append(Verdict(id=pid, verdict=item.verdict, errors=item.errors, note=item.note))
        return out


def verifier_check(verifier: Verifier, fail_on: tuple[str, ...] = ("major",)):
    """An escalation check (`check(source, translation) -> problems`) backed by a verifier: a verdict in `fail_on` becomes the problems."""
    def check(source: str, translation: str) -> list[str]:
        (v,) = verifier.verify([("x", source, translation)])
        if v.verdict not in fail_on:
            return []
        return [f"{e.type}: {e.source!r} -> {e.correct!r}" for e in v.errors] or [f"verifier: {v.verdict}"]
    return check
