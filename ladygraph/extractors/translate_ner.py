"""`translate_ner`: concepts found in a TRANSLATION, grounded in the ORIGINAL.

A tagger works best in one language, but evidence must be a verbatim span of the source. So the passage is cut into segments with offsets,
translated, tagged, and each find is mapped back by number, then by asking a model which original words express it; code verifies that answer:

    original segment ──translate──► segment in the tagger's language ──tag──► span ("a concept")
         ▲                                                                       │
         └── verbatim quote, checked in code ◄── "which original words say this?" ┘

The quote is accepted only if it is in the segment AND occurs once in the passage (otherwise a quote could point at the wrong copy of a repeated
phrase: 65% of exact spans repeat within a passage on the measured document), else the whole segment is the evidence. Everything after candidate
finding is the shared `LlmOkfExtractor` flow: `locate_quote` makes the Evidence, a model places each concept, the contribution is validated.
The concept's word is in the tagger's language, the evidence in the source's: a question in either finds it through the user words and vectors.
"""
from __future__ import annotations

import logging
import re
from collections import Counter
from collections.abc import Callable
from datetime import datetime

from pydantic import BaseModel

from ladygraph.core.normalize import faithful
from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import Embedder
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.config import TranslateSettings, NerConfig
from ladygraph.extractors.llm_okf import MAX_ITEMS
from ladygraph.extractors.ner_extractor import WORD_MAX_CHARS, NerExtractor
from ladygraph.extractors.prompt import PromptConfig
from ladygraph.llm.base import LlmClient, LlmError
from ladygraph.ner.base import SpanTagger
from ladygraph.ner.windows import recognize_windowed
from ladygraph.translation import AlignedTranslator, Step, escalate, make_check, segments
from ladygraph.translation.escalation import Outcome

log = logging.getLogger("ladygraph.extractors.translate_ner")
_BARE = re.compile(r"[\d\W_]+")


class _Text(BaseModel):
    text: str


def _asker(llm: LlmClient) -> Callable[[str], str]:
    """`ask(prompt) -> text`. Plain text when the client has `complete_text` (the local client does: numbered lines survive it); else a one-field schema."""
    if hasattr(llm, "complete_text"):
        return lambda prompt: llm.complete_text("Follow the instruction in the message. Answer with the requested text only.", prompt)
    system = "Follow the instruction in the message. Put only the requested text in the `text` field."
    return lambda prompt: llm.complete(system, prompt, _Text).text


class TranslateNerExtractor(NerExtractor):
    kind = "translate_ner"

    def __init__(self, llm: LlmClient, tagger: SpanTagger, config: NerConfig, settings: TranslateSettings | None = None, *,
                 translate_llm: LlmClient | None = None, escalate_llm: LlmClient | None = None, backquote_llm: LlmClient | None = None,
                 hints: Callable[[str], str] | None = None, check: Callable[[str, str], list[str]] | None = None,
                 embedder: Embedder | None = None, producer: str | None = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ), prompt: PromptConfig | None = None,
                 relations: bool = True, relations_llm: LlmClient | None = None):
        super().__init__(llm, tagger, config, embedder=embedder, producer=producer, clock=clock, prompt=prompt,
                         relations=relations, relations_llm=relations_llm)
        self.settings = settings or TranslateSettings()
        self.translate_llm, self.escalate_llm, self.backquote_llm = translate_llm or llm, escalate_llm, backquote_llm or llm
        self.hints, self.check = hints, check or make_check()
        self._ignore = [re.compile(p) for p in self.settings.ignore]
        self._ask_quote = _asker(self.backquote_llm)      # plain text: a schema with an optional field let a small model answer "" every time
        self.stats: Counter = Counter()                  # what the last extract did: segments, refilled, escalated, exact, segment_level, ...

    # --- translation ---

    def _translate(self, raw: str) -> tuple[list, list[str]]:
        cfg = self.settings.translation
        translator = AlignedTranslator(_asker(self.translate_llm), cfg)
        aligned = translator.translate(raw, self.hints(raw) if self.hints else "")
        self.stats["segments"] += len(aligned.segments)
        self.stats["refilled"] += aligned.refilled
        self.stats["numbering_valid_first_try"] += int(aligned.first_try_ok)
        english = list(aligned.translations)
        if self.escalate_llm is not None:
            ask = _asker(self.escalate_llm)
            for i, (seg, en) in enumerate(zip(aligned.segments, english)):
                if self.check(seg.text, en):
                    steps = [Step("first", lambda s, h, en=en: en), Step("escalated", lambda s, h: ask(cfg.single(s) + h).strip())]
                    out: Outcome = escalate(seg.text, steps, self.check, self.hints(seg.text) if self.hints else "")
                    english[i] = out.text
                    self.stats["escalated"] += int(out.route == "escalated")
        self.stats["still_flagged"] += sum(bool(self.check(s.text, e)) for s, e in zip(aligned.segments, english))
        return aligned.segments, english

    # --- tagging and mapping back ---

    def _junk(self, text: str) -> bool:
        s = self.settings
        return len(text.strip()) < s.min_chars or (s.drop_bare_numbers and bool(_BARE.fullmatch(text.strip()))) or any(rx.search(text) for rx in self._ignore)

    def _back_quote(self, passage: str, segment: str, english: str, label: str) -> str:
        """The verbatim words of `segment` that express a concept, or the whole segment. Never anything that is not in the passage."""
        cfg = self.settings.translation
        prompt = (f"{cfg.source_language} line: {segment}\nConcept found in its {cfg.target_language} translation: {english} ({label})\n"
                  f"Copy, exactly as written (same characters), the shortest {cfg.source_language} words in the line that express this concept. "
                  f"Reply with only those words, or NONE if there are none.")
        try:
            quote = faithful(self._ask_quote(prompt).strip().strip("\"“”«»'"))
        except LlmError as exc:
            log.warning("back-quote failed: %s", exc)
            quote = ""
        if quote.upper() == "NONE":
            quote = ""
        if quote and quote in segment and passage.count(quote) == 1:
            self.stats["exact"] += 1
            return quote
        self.stats["ambiguous_exact_refused" if quote and quote in segment else "segment_level"] += 1
        return segment

    def _translated_candidates(self, doc, changed: set[str]) -> list[dict]:
        cfg, best, found = self.config, {}, {}
        for passage in doc.passages:
            if passage.fingerprint not in changed:
                continue
            text = faithful(passage.text)
            segs, english = self._translate(passage.text)
            for seg, en in zip(segs, english):
                for span in recognize_windowed(self.tagger, en, list(cfg.labels), size=cfg.window_words, overlap=cfg.overlap_words, threshold=cfg.threshold):
                    word, type_ = span.text.strip(), cfg.labels.get(span.label)
                    if not word or type_ is None or len(word) > WORD_MAX_CHARS or self._junk(word):
                        self.stats["junk"] += 1
                        continue
                    key = (word.lower(), type_)
                    if key in found:
                        best[key] = max(best[key], span.score)
                        continue
                    found[key] = {"word": word, "type": type_, "description": cfg.description.format(label=span.label, text=word),
                                  "quote": self._back_quote(text, seg.text, word, span.label)}
                    best[key] = span.score
        self.stats["concepts"] += len(found)
        return [found[k] for k in sorted(found, key=lambda k: -best[k])][:MAX_ITEMS]

    def _extract(self, doc, changed: set[str], ontology: Ontology) -> BaseModel:
        self.stats = Counter()
        schema, relations = self._schema_for(ontology)
        candidates = self._translated_candidates(doc, changed)
        found = self._relations(doc, changed, ontology, candidates, schema, relations)
        log.info("%s: %s", doc.unit, dict(self.stats))
        return schema.model_validate({"candidates": candidates, **({"relations": found} if relations else {})})
