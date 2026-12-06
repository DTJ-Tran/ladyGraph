"""Vietnamese to English translation behind the `LlmClient` Protocol.

A small model cannot be trusted to keep amounts, keep a question a question, or use the house terms,
so every answer goes through `gate()`. The gate is plain code. A translation that fails it is retried once
with the reasons shown, and if it still fails the caller gets `ok=False` and decides what to do (for example
fall back to the Vietnamese text).

What the gate cannot see: a wrong word outside the glossary. It checks numbers, form and glossary terms only.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from ladygraph.llm.base import LlmClient

GLOSSARY_FILE = Path(__file__).with_name("glossary.yaml")

_VI_LETTERS = re.compile(r"[ăâđêôơưàáạảãầấậẩẫằắặẳẵèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ]", re.I)
_PREAMBLE = re.compile(r"^\s*(here[’']?s|okay|sure|translation:)|\b(vietnamese|english):", re.I)
_CURRENCY = re.compile(r"[$£€]|\bUSD\b")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _numbers(text: str) -> set[str]:
    """The digit groups in `text`, with thousands separators removed (5.000.000 and 5,000,000 agree)."""
    return set(re.findall(r"\d+", re.sub(r"(?<=\d)[.,](?=\d)", "", text)))


@dataclass(frozen=True)
class Term:
    vi: tuple[str, ...]
    en: str
    expect: tuple[str, ...]
    ok_if: tuple[str, ...]
    contamination: bool = True
    status: str = "approved"      # approved: the gate enforces it. proposed: the model is shown it as a hint, the gate ignores it
    kind: str = ""                # public (a real-world name or standard term) | internal (defined by the documents); informational
    confidence: str = ""          # high | medium | low, as the term-list builder reported it; informational
    source: str = ""              # where the English came from; informational


@dataclass(frozen=True)
class Glossary:
    terms: tuple[Term, ...]
    examples: tuple[tuple[str, str], ...]

    @property
    def enforced(self) -> tuple[Term, ...]:
        """The terms the gate checks: the approved ones. A proposed term (written by the authoring tool, not yet read by a
        person) must not reject a good translation, so it only reaches the model as a hint."""
        return tuple(t for t in self.terms if t.status == "approved")

    @classmethod
    def load(cls, path: str | Path = GLOSSARY_FILE) -> "Glossary":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        terms = []
        for entry in raw["terms"]:
            vi = tuple(_norm(v) for v in entry["vi"])
            status = entry.get("status", "approved")
            if status not in ("approved", "proposed"):
                raise ValueError(f"glossary term {entry['vi'][0]!r}: status must be approved or proposed, not {status!r}")
            terms.append(Term(vi=vi, en=entry["en"], expect=tuple(_norm(e) for e in entry.get("expect") or [entry["en"]]),
                              ok_if=tuple(_norm(v) for v in entry.get("ok_if", vi)),
                              contamination=entry.get("contamination", True), status=status,
                              kind=entry.get("kind", ""), confidence=entry.get("confidence", ""), source=entry.get("source", "")))
        examples = tuple((e["vi"], e["en"]) for e in raw.get("examples", []))
        return cls(tuple(terms), examples)


def gate(source: str, english: str, glossary: Glossary) -> list[str]:
    """Why `english` is not an acceptable translation of `source`. An empty list means it passed."""
    out = english.strip()
    if not out:
        return ["empty answer"]
    flags: list[str] = []
    missing = sorted(_numbers(source) - _numbers(out))
    invented = sorted(_numbers(out) - _numbers(source))
    if missing:
        flags.append(f"missing numbers {missing}: keep every number exactly")
    if invented:
        flags.append(f"invented numbers {invented}: add nothing that is not in the text")
    if ("?" in source) != ("?" in out):
        flags.append("a question must stay a question and a statement must stay a statement")
    if _VI_LETTERS.search(out):
        flags.append("Vietnamese words left in the answer")
    if _PREAMBLE.search(out):
        flags.append("answer contains a preamble or a label: output only the translation")
    if _CURRENCY.search(out):
        flags.append("currency symbol: the currency is the Vietnamese dong")
    s, o = _norm(source), _norm(out)
    for term in glossary.enforced:
        has_stem = any(stem in o for stem in term.expect)
        if any(v in s for v in term.vi) and not has_stem:
            flags.append(f"translate '{term.vi[0]}' as '{term.en}'")
        if term.contamination and has_stem and not any(v in s for v in term.ok_if):
            flags.append(f"'{term.en}' is used but the text does not mention '{term.vi[0]}'")
    return flags


class _English(BaseModel):
    english: str = Field(description="The English translation only, with no preamble, quotes or notes.")


@dataclass
class Translated:
    text: str                       # the last answer; empty only when the model returned nothing
    ok: bool                        # the gate passed
    flags: list[str] = field(default_factory=list)   # why the last attempt failed
    attempts: int = 0               # model calls made


_SYSTEM = """You are a fast, accurate translator. Translate the following text into natural English, preserving domain terms and polite register. Output ONLY the final translation.
Rules:
1. Translate the whole sentence. Never leave out or add information.
2. Keep every number, amount, percentage, unit and code exactly as written (for example 5.000.000, 10%, MB01). The currency is the Vietnamese dong, never dollars.
3. "x triệu" is "x million". "x tỷ" is "x billion".
4. If the text is a question, the translation is a question. If it is a statement, the translation is a statement.
Use these terms:
{terms}
Examples (text, then the answer):
{examples}
Answer as JSON: {{"english": "<the translation>"}}.
If the text is followed by a [Fix: ...] note, translate the text again and apply the note."""


class Translator:
    """Translate with any `LlmClient`; gate every answer; retry with the reasons.

    `LlmError` from the client is not caught here: a dead endpoint is not a bad translation.
    """

    def __init__(self, llm: LlmClient, glossary: Glossary | None = None, *, retries: int = 1):
        self.llm = llm
        self.glossary = glossary or Glossary.load()
        self.retries = retries
        terms = "\n".join(f"- {t.vi[0]} = {t.en}" for t in self.glossary.terms)
        examples = "\n".join(f'"{vi}" -> {{"english": "{en}"}}' for vi, en in self.glossary.examples)
        self.system = _SYSTEM.format(terms=terms, examples=examples)

    @staticmethod
    def _prompt(text: str, previous: str, flags: list[str]) -> str:
        if not flags:
            return text
        return f'{text}\n\n[Fix: your answer "{previous}" was rejected. Reasons: {"; ".join(flags)}.]'

    async def atranslate(self, text: str) -> Translated:
        if not text.strip():
            return Translated("", True, [], 0)
        previous, flags = "", []
        for attempt in range(1, self.retries + 2):
            reply = await self.llm.acomplete(self.system, self._prompt(text, previous, flags), _English)
            previous = reply.english.strip()
            flags = gate(text, previous, self.glossary)
            if not flags:
                return Translated(previous, True, [], attempt)
        return Translated(previous, False, flags, attempt)

    def translate(self, text: str) -> Translated:
        if not text.strip():
            return Translated("", True, [], 0)
        previous, flags = "", []
        for attempt in range(1, self.retries + 2):
            reply = self.llm.complete(self.system, self._prompt(text, previous, flags), _English)
            previous = reply.english.strip()
            flags = gate(text, previous, self.glossary)
            if not flags:
                return Translated(previous, True, [], attempt)
        return Translated(previous, False, flags, attempt)
