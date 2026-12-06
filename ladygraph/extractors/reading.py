"""Write each flattened config entry as a cohesive reading before it is extracted (`ReadingExtractor`).

A flattened entry is a list of `label: value` lines. A model extracts better from prose that says what the entry is,
when it applies and what it leads to than from fragments, so each entry that asks for it (`rewrite: true` on its rule,
or in `auto:`) is first written out by an LLM, one call per entry, and that text goes to the extractor next to the
passages:

    entry lines --LLM--> reading --+
                                   +--> LlmOkfExtractor --> concepts
    entry lines (passages) --------+

The reading is context for the model and never evidence. Evidence is a position and a fingerprint in a passage, and
the Resolver reads that passage again from the source at search time, so every quote must still be copied from the
passages. A quote taken from the reading is not found in any passage and is dropped by the extractor. The source stays
free of LLM calls: `manifest` and `read` give the same Document every time, and the reading is made only for a unit
that is being extracted, so an unchanged entry costs nothing on the next run.

Text in quotation marks is what a person wrote as a term. It is kept in two ways:
  * a quote is never rewritten and never reaches the model as a quote: each one is masked as a token `[[Q1: term]]`,
    the model places the tokens in its prose, and the original is put back character for character. A rewrite that
    leaves a token out is asked again once and then dropped;
  * each quoted term becomes a User word (stamped `human:<source>`) on the concept whose evidence is nearest to it, so
    search matches it with no model. A marker rule rendered as `mentions "a" and "b" but not "c"` becomes the clause
    `a & b & !c`, so `c` never matches by itself.

A failed rewrite never blocks extraction: the entry is extracted from its passages alone, as without this stage.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Callable
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from ladygraph.core.model import Actorstamp, Contribution, ContextChoice, Document, Word
from ladygraph.core.normalize import faithful, fingerprint, for_matching
from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import Extractor
from ladygraph.core.redaction import EMAIL, MASKS, PHONE
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.core.words import MIN_TERM, split_clause
from ladygraph.llm.base import LlmClient

log = logging.getLogger("ladygraph.reading")

MAX_READING_CHARS = 3000
MAX_TERM_WORDS = 6                    # a longer quotation is a sentence, not something people type

SYSTEM = """You rewrite one configuration entry of a Vietnamese bank's assistant as plain, cohesive prose, so that a reader who has never seen the configuration understands it.

The entry is given as `label: value` lines. Fill in the fields of the answer, each with full sentences in the language of the entry: what the entry is, when it applies, what it leads to or requires, and how its parts relate. Use every line that carries meaning, be full enough to stand alone, and add nothing the lines do not say: no examples, no advice, no figures or names of your own. Leave a list empty when the entry says nothing for it.

A term people type or a literal value is given as a token such as [[Q1: tiếp khách]]. Use every token in your text, exactly as given, where it belongs in a sentence, and never write the term without its token. A token that follows "but not" is an exclusion.

Answer with a JSON object with the keys what, when, leads_to and related."""


Sentence = Annotated[str, StringConstraints(max_length=320)]


class Reading(BaseModel):
    """The entry as a few short typed fields that the code stitches into one block of prose, in a fixed order. Measured
    on Gemma through the schema-constrained path: one long free-text field (`text: str`) ran to the token limit on every
    variant, so the model fills short sentences and never writes the whole paragraph itself."""
    what: Sentence = Field(description="What this entry is, in one or two sentences.")
    when: list[Sentence] = Field(max_length=4, description="When it applies or what triggers it, one sentence each. Empty when not stated.")
    leads_to: Sentence = Field(description="What it leads to or requires. Empty when not stated.")
    related: list[Sentence] = Field(max_length=4, description="How its parts relate to each other or to other things, one sentence each. Empty when not stated.")

    @property
    def text(self) -> str:
        return " ".join(s.strip() for s in (self.what, *self.when, self.leads_to, *self.related) if s.strip())


# ---------- text in quotation marks ----------

_TERM = r'"[^"\n]+"'
_MARKERS = re.compile(rf"mentions ({_TERM}(?: and {_TERM})*)(?: but not ({_TERM}(?: or {_TERM})*))?")
_PLAIN = re.compile(r'"([^"\n]{1,80})"|“([^”\n]{1,80})”|«([^»\n]{1,80})»')


def _is_contact(term: str) -> bool:
    """A quotation that is an e-mail address or a phone number (or a mask of one) is a contact, not a keyword. This is
    not `only_contact_detail`, which is also true of any single word and would drop "RFC" and "TKTT"."""
    return bool(EMAIL.search(term) or PHONE.search(term) or any(mask in term for mask in MASKS))


def _usable(term: str) -> bool:
    folded = for_matching(term)
    return (len(folded) >= MIN_TERM and re.search(r"\w", term) is not None and len(folded.split()) <= MAX_TERM_WORDS
            and not _is_contact(term))


def quoted_words(text: str) -> list[str]:
    """The words a person put in quotation marks, as match clauses (`a & b & !c`), in order and without repeats.

    A marker rule written by `describe_markers` (`mentions "a" and "b" but not "c"`) is one clause, because its
    terms must appear together. Any other quoted text is one term each."""
    found: list[str] = []
    for m in _MARKERS.finditer(text):
        positive = [t.strip('"').strip() for t in re.findall(_TERM, m.group(1))]
        negative = [t.strip('"').strip() for t in re.findall(_TERM, m.group(2) or "")]
        if positive and all(_usable(t) for t in positive):
            found.append(" & ".join([*positive, *(f"!{t}" for t in negative if _usable(t))]))
    for m in _PLAIN.finditer(_MARKERS.sub(" ", text)):
        term = next(g for g in m.groups() if g is not None).strip()
        if _usable(term):
            found.append(term)
    out: dict[str, str] = {}
    for clause in found:
        out.setdefault(for_matching(clause), clause)
    return [c for c in out.values() if split_clause(c)[0]]


def quoted_spans(text: str) -> list[str]:
    """Every usable quotation in the text, with its quotation marks, exactly as written. A quote is not paraphrased:
    the rewrite must contain each of these character for character."""
    spans = [m.group(0) for m in _PLAIN.finditer(text)
             if _usable(next(g for g in m.groups() if g is not None))]
    return list(dict.fromkeys(spans))


_TOKEN = re.compile(r"\[\[Q(\d+)[^\]\n]*\]\]")


def mask_quotes(text: str, spans: list[str]) -> str:
    """Each quotation as a token `[[Q1: term]]`. The model never writes a quotation: it places a token, and
    `unmask_quotes` puts the original back. This also keeps double quotes out of the JSON the model must produce,
    where, measured on Gemma, 7 of 8 quote-heavy entries ran to the token limit."""
    for n, span in enumerate(spans, 1):
        text = text.replace(span, f"[[Q{n}: {span[1:-1]}]]")
    return text


def unmask_quotes(text: str, spans: list[str]) -> tuple[str, list[str]]:
    """The text with every token replaced by the original quotation, character for character, whatever the model wrote
    inside the token. Returns the tokens that are missing or have no original, so the caller can ask again."""
    used: set[int] = set()
    bad = False

    def put(m: re.Match) -> str:
        nonlocal bad
        n = int(m.group(1))
        if not 1 <= n <= len(spans):
            bad = True
            return m.group(0)
        used.add(n)
        return spans[n - 1]

    out = _TOKEN.sub(put, text)
    missing = [f"[[Q{n}: {spans[n - 1][1:-1]}]]" for n in range(1, len(spans) + 1) if n not in used]
    return ("" if bad else out), (missing or (["[[Q?]]"] if bad else []))


# ---------- the stage ----------

class ReadingExtractor:
    """Wraps an extractor. An entry that asks for a rewrite gets a reading and its quoted words; any other Document
    (declared, prose, SQL) goes straight to the inner extractor."""

    def __init__(self, inner: Extractor, llm: LlmClient, *,
                 clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ)):
        self.inner = inner
        self.llm = llm
        self.clock = clock
        self._memo: dict[str, str] = {}          # text of the entry -> reading, so a re-extraction does not ask again

    def extract(self, doc: Document, changed: set[str], ontology: Ontology, registry: ContextRegistry,
                pinned: list[ContextChoice], context_only: bool) -> Contribution:
        if doc.declared is not None or not doc.rewrite:
            return self.inner.extract(doc, changed, ontology, registry, pinned, context_only)
        reading = self._reading(doc)
        seen = doc.model_copy(update={"reading": reading}) if reading else doc
        contribution = self.inner.extract(seen, changed, ontology, registry, pinned, context_only)
        self._attach_words(doc, contribution)
        return contribution

    # --- the rewrite ---

    def _reading(self, doc: Document) -> str:
        entry = "\n".join(p.text for p in doc.passages)
        key = fingerprint(f"{doc.title}\x1f{entry}")
        if key in self._memo:
            return self._memo[key]
        spans = quoted_spans(entry)
        masked = mask_quotes(entry, spans)
        kind = doc.metadata.get("kind", "")
        prompt = f"Entry: {doc.title}\n" + (f"Kind: {kind}\n" if kind else "") + f"\n{masked}"
        missing: list[str] = []
        for _ in range(2):
            ask = prompt if not missing else (
                f"{prompt}\n\nYour last answer left out these tokens: {' '.join(missing)}. "
                "Write it again and use every token exactly as given.")
            try:
                text = self.llm.complete(SYSTEM, ask, Reading).text.strip()
            except Exception as error:                                   # the model failing must not block indexing
                log.warning("reading for %s failed: %s", doc.unit, error)
                return ""
            text, missing = unmask_quotes(unicodedata.normalize("NFC", text), spans)
            if text and not missing and len(text) <= MAX_READING_CHARS:
                self._memo[key] = text
                return text
        log.warning("reading for %s dropped: unusable tokens %s", doc.unit, missing)
        return ""

    # --- the quoted words ---

    def _attach_words(self, doc: Document, contribution: Contribution) -> None:
        """Each quoted clause becomes a User word on the concept whose evidence in the same passage is nearest."""
        stamp = Actorstamp(by=f"human:{doc.source or 'config'}", at=self.clock())
        for passage in doc.passages:
            text = faithful(passage.text)
            hosts = [(c, e) for c in contribution.concepts for e in c.evidence if e.passage == passage.fingerprint]
            if not hosts:
                continue
            for clause in quoted_words(text):
                at = max(text.find(clause.split("&")[0].strip()), 0)     # the term as written, so it shares offsets with evidence

                def distance(item) -> tuple:
                    concept, e = item
                    gap = 0 if e.start <= at < e.start + e.length else min(abs(at - e.start), abs(at - (e.start + e.length)))
                    return (gap, -e.length, concept.id)

                host = min(hosts, key=distance)[0]
                if for_matching(clause) not in {for_matching(w.text) for w in host.words}:
                    host.words.append(Word(text=clause, kind="user", generated=stamp))
