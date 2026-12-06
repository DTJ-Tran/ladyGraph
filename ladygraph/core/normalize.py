"""The two text normalizations. They must never be swapped.

- `faithful`: for Evidence. Keeps case, diacritics, punctuation, digits and
  symbols, because "tăng"/"tầng", "70%"/"70" and "≤"/"≥" are different rules.
- `for_matching`: for matching User words to Document words. Lossy on purpose,
  because users often type without accents.
"""
import re
import unicodedata
from hashlib import sha256

_WHITESPACE = re.compile(r"\s+")


def faithful(text: str) -> str:
    return _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text)).strip()


def for_matching(text: str) -> str:
    text = text.replace("đ", "d").replace("Đ", "D")
    stripped = "".join(
        ch for ch in unicodedata.normalize("NFD", text.lower())
        if unicodedata.category(ch) != "Mn"
    )
    return " ".join(re.sub(r"[^a-z0-9_]+", " ", stripped).split())


def fingerprint(text: str) -> str:
    """Fingerprint of text that is already faithfully normalized."""
    return sha256(text.encode("utf-8")).hexdigest()


def passage_fingerprint(raw_passage: str) -> str:
    return fingerprint(faithful(raw_passage))


def locate(normalized_passage: str, span_fingerprint: str, length: int,
           hint_start: int | None = None) -> int | None:
    """Where the span with this fingerprint starts in the passage, or None.

    Checks `hint_start` first, then slides a window over the whole passage.
    Each window is hashed with sha256; passages are short (about 2,000
    characters), so this is cheap.
    """
    n = len(normalized_passage)
    if length <= 0 or length > n:
        return None
    if (hint_start is not None and 0 <= hint_start <= n - length
            and fingerprint(normalized_passage[hint_start:hint_start + length]) == span_fingerprint):
        return hint_start
    for start in range(n - length + 1):
        if fingerprint(normalized_passage[start:start + length]) == span_fingerprint:
            return start
    return None


def slug(text: str) -> str:
    return for_matching(text).replace(" ", "-") or "untitled"
