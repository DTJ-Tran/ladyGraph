"""Deterministic signals that tell knowledge from system configuration, for any config in any domain.

Nothing here knows a domain, a language or a product. It reads the shape of a value and the words in a field name,
and gives each leaf a score with the reasons for it, so a reader can see why a field was kept or dropped.

What a value looks like decides most of it:

    kind       example                               explains itself?
    contact    someone@example.com, 0912 345 678     no alone; context for the entry it sits in
    flag       true                                  no
    number     0.55, 30, 5%                          no
    time       2026-11-30T09:13:35Z                  no
    address    https://...                           no: an endpoint is plumbing
    token      direct_rag, periodic, policy_qa       no: a code word the system reads
    word       Mật                                   a little
    phrase     "Quản lý sự cố"  (2 to 5 words)       yes
    sentence   six words or more                     yes
    vocab      ["sự cố cntt", "xử lý sự cố"]         yes: keywords, aliases, options, tags, taxonomy

A field name adds a little: `label`, `markers`, `aliases`, `options` lean to knowledge, `enabled`, `max_rows`, `route`
lean to configuration. A leaf that refers to another entry, by its id or by a term that entry defines, explains why the
neighbouring context is related, so it earns points too. That is decided in `sources/auto.py`, which sees the whole file.
"""
from __future__ import annotations

import re
from typing import Any

from ladygraph.core.normalize import for_matching
from ladygraph.core.redaction import EMAIL, EMAIL_MASK, PHONE, PHONE_MASK

_URL = re.compile(r"^(?:https?|ftp)://\S+$|^www\.\S+$", re.I)
_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?$")
_NUMBER = re.compile(r"^[-+]?\d[\d.,]*\s*(?:%|ms|s|kb|mb|gb)?$", re.I)
_HEX = re.compile(r"^(?:[0-9a-f]{16,}|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})$", re.I)
_TOKEN = re.compile(r"^[A-Za-z0-9_.:/#@+-]{1,48}$")

PROSE_WORDS = 6                                     # this many words is a sentence

BASE_SCORE = {"flag": -3, "number": -3, "time": -3, "address": -3, "contact": -3, "token": -2, "tokens": -2,
              "word": 1, "phrase": 2, "sentence": 3, "vocab": 3}

# Generic words of configuration files. They lean, they do not decide.
KNOWLEDGE_STEMS = ("label", "title", "name", "term", "alias", "synonym", "keyword", "marker", "tag", "topic", "option",
                   "categor", "note", "desc", "text", "summar", "purpos", "scope", "definit", "question", "answer",
                   "owner", "unit", "depart", "role", "body", "content", "example", "phrase", "filter", "glossar",
                   "taxonom", "vocab")
SYSTEM_WORDS = {"enabled", "enable", "disabled", "mode", "route", "strategy", "version", "format", "schema", "type",
                "required", "channel", "channels", "refresh", "interval", "timeout", "threshold", "ratio", "score",
                "budget", "temperature", "penalty", "topk", "limit", "max", "min", "ms", "sec", "seconds", "retries",
                "retry", "cache", "page", "size", "flag", "toggle", "id", "ids", "uuid", "kind", "at", "created",
                "updated", "exported", "policy", "check"}
NAMING_KEYS = ("label", "title", "name", "term", "display_name", "heading", "subject")
ID_KEYS = ("id", "key", "code", "slug", "uid")
PROTECTED_VALUES = {"secret", "private", "confidential", "restricted", "hidden", "internal", "internal_only", "admin"}
PROTECTED_KEYS = {"kind", "visibility", "access", "level", "classification", "sensitivity", "audience"}


def key_words(key: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", key)
    return [w for w in re.split(r"[^A-Za-z0-9]+", spaced.lower()) if w]


def value_kind(value: Any) -> str:
    """One of: empty, flag, number, time, contact, address, token, tokens, word, phrase, sentence, vocab, objects, mixed."""
    if value is None:
        return "empty"
    if isinstance(value, bool):
        return "flag"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, dict):
        return "objects"
    if isinstance(value, (list, tuple)):
        items = [v for v in value if value_kind(v) != "empty"]
        if not items:
            return "empty"
        if any(isinstance(v, dict) for v in items):
            return "objects"
        kinds = [value_kind(v) for v in items]
        natural = sum(k in ("word", "phrase", "sentence") for k in kinds)
        if natural * 2 >= len(kinds):
            return "vocab"
        return "tokens" if all(k == "token" for k in kinds) else "mixed"
    text = str(value).strip()
    if not text:
        return "empty"
    if EMAIL.fullmatch(text) or PHONE.fullmatch(text):
        return "contact"                      # alone it is no concept; inside a kept entry it is context
    if _URL.match(text):
        return "address"
    if _TIME.match(text):
        return "time"
    if _HEX.match(text):
        return "token"
    if _NUMBER.match(text):
        return "number"
    if _TOKEN.match(text):
        return "token"
    words = len(text.split())
    return "word" if words == 1 else "phrase" if words < PROSE_WORDS else "sentence"


def name_lean(key: str, extra_knowledge: tuple[str, ...] = (), extra_system: tuple[str, ...] = ()) -> int:
    """+1 for a field name that suggests knowledge, -1 for one that suggests configuration, 0 otherwise."""
    words = key_words(key)
    if extra_knowledge and any(w.startswith(extra_knowledge) for w in words):
        return 1                                          # a name the user listed wins over every built-in word
    if any(w in SYSTEM_WORDS or w in extra_system for w in words):
        return -1
    if any(w.startswith(KNOWLEDGE_STEMS + extra_knowledge) for w in words):
        return 1
    return 0


REFERS_BY_ID = 5                                    # an explicit link to another entry by its id
REFERS_BY_TERM = 3                                  # the same term another entry defines


def effective_kind(key: str, value: Any, extra_knowledge: tuple[str, ...] = (), extra_system: tuple[str, ...] = ()) -> str:
    """`value_kind`, except that single words under a name that leans to knowledge are a vocabulary:
    `["laptop", "invoice"]` under `aliases` is keywords, under `route_codes` it is code words."""
    kind = value_kind(value)
    if kind == "tokens" and name_lean(key, extra_knowledge, extra_system) > 0:
        return "vocab"
    return kind


def score_leaf(key: str, value: Any, *, refers: int = 0, extra_knowledge: tuple[str, ...] = (),
               extra_system: tuple[str, ...] = ()) -> tuple[int, list[str]]:
    """The score of one leaf and the reasons, in plain words. `refers` is the bonus for pointing at another entry."""
    kind = effective_kind(key, value, extra_knowledge, extra_system)
    lean = name_lean(key, extra_knowledge, extra_system)
    score = BASE_SCORE.get(kind, 0)
    reasons = [f"value is {kind}" + (f" ({len(value)} items)" if isinstance(value, (list, tuple)) else "")]
    if lean:
        score += lean
        reasons.append(f"name '{key}' leans to {'knowledge' if lean > 0 else 'configuration'} ({lean:+d})")
    if refers:
        score += refers
        reasons.append(f"refers to another entry by {'its id' if refers == REFERS_BY_ID else 'a term it defines'} (+{refers})")
    return score, reasons


def redact(text: str, kinds: tuple[str, ...] = ("email", "phone")) -> str:
    """Mask contact details, for a deployment that must not send them to a model. Off by default (`AutoConfig.redact`):
    a contact detail is usually context for a concept. The marker keeps the sentence readable."""
    if "email" in kinds:
        text = EMAIL.sub(EMAIL_MASK, text)
    if "phone" in kinds:
        text = PHONE.sub(PHONE_MASK, text)
    return text


def is_protected(key: str, value: Any) -> bool:
    """A field that marks its entry as secret or private, such as `kind: secret` or `visibility: restricted`."""
    words = key_words(key)
    if value is True and any(w in ("secret", "private", "hidden") for w in words):
        return True
    return key.split(".")[-1].lower() in PROTECTED_KEYS and str(value).strip().lower() in PROTECTED_VALUES


def describe_clause(clause: str) -> str:
    """`a & b & !c` as words. A plain phrase is returned as it is."""
    parts = [p.strip() for p in clause.split("&") if p.strip()]
    positive = [p for p in parts if not p.startswith("!")]
    negative = [p[1:].strip() for p in parts if p.startswith("!") and p[1:].strip()]
    if len(parts) == 1 and not negative:
        return parts[0]
    if not positive:
        return ""
    text = " and ".join(f'"{p}"' for p in positive)
    return text + (" but not " + " or ".join(f'"{n}"' for n in negative) if negative else "")


def normalized(text: Any) -> str:
    return for_matching(str(text))
