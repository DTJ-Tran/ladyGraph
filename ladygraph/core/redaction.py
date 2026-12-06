"""Contact details: patterns, the optional masks, and the rule that a contact detail is never a concept.

An e-mail address or a phone number in a configuration or a document is context for a concept, so it stays in the
text. The sentence that holds it is evidence for the larger concept it elaborates (`contact_sentences` finds it, and
the extractor attaches it). Two things are still wrong:

  * making the address, or the sentence around it, a concept of its own. "desk@example.com" answers no question, and the
    sentence is not a thing to look up: it belongs to a bigger concept. `only_contact_detail` tells an extractor to
    refuse a candidate that is only a contact detail;
  * sending personal data to a model when a deployment does not want to. Masking is available and off by default
    (`AutoConfig.redact`); a mask is replaced by `EMAIL_MASK` or `PHONE_MASK`, and a mask is never a concept either.
"""
import re

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<![\w.])\+?\d(?:[ .-]?\d){8,13}(?![\w])")
EMAIL_MASK = "[email]"
PHONE_MASK = "[phone]"
MASKS = (EMAIL_MASK, PHONE_MASK)


_END = re.compile(r"[.!?](?=\s|$)")


def contact_sentences(text: str) -> list[tuple[int, int]]:
    """The (start, end) of each sentence of `text` that holds a contact detail or a mask, in order, without repeats.
    `text` is the faithfully normalized passage, so a sentence ends at `. `, `! ` or `? ` or at the end of the text."""
    spans: list[tuple[int, int]] = []
    found = sorted((m.start(), m.end()) for pattern in (EMAIL, PHONE) for m in pattern.finditer(text))
    found += sorted((i, i + len(mask)) for mask in MASKS for i in _all(text, mask))
    for start, end in sorted(found):
        before = [m.end() for m in _END.finditer(text, 0, start)]
        after = _END.search(text, end)
        left = before[-1] if before else 0
        right = after.end() if after else len(text)
        span = (left + (len(text[left:]) - len(text[left:].lstrip())), right)
        if span not in spans:
            spans.append(span)
    return spans


def _all(text: str, needle: str) -> list[int]:
    out, at = [], text.find(needle)
    while at >= 0:
        out.append(at)
        at = text.find(needle, at + 1)
    return out


def only_contact_detail(text: str) -> bool:
    """True when `text` is a contact detail or a mask with, at most, a stray word around it. A longer sentence that
    merely contains one (`contact the desk at x@y.vn`) is fine: the concept is about the sentence."""
    rest = text
    for mask in MASKS:
        rest = rest.replace(mask, " ")
    rest = PHONE.sub(" ", EMAIL.sub(" ", rest))
    if rest == text:
        return False                    # nothing was removed: a single word ("KPI", "limit") or a bare figure ("70%") is not a contact detail
    return len(re.findall(r"\w+", rest)) < 2
