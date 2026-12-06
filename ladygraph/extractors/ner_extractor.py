"""Extractors that find concepts with a span tagger instead of (or beside) a model's reading of the document.

`NerExtractor` replaces ONE step of `LlmOkfExtractor`: finding the concepts. Everything after it is shared and unchanged, so the variants cannot
drift apart: a candidate's quote is found in the passage as written (that is the evidence), the concept is placed in the topic tree (a small
model call per concept), relations are checked against the ontology, the result is validated. What changes is the cost and the character:

    llm_okf   one model call per document reads it; descriptions say what each term means; slow on a small local model
    ner       the tagger runs in milliseconds; a term's description is a template; the model places each concept and reads the relations

A tagger asks only for the labels named in `ner.labels` and names no relation. Relations come from ONE model call per document, with the schema and the
checks of `llm_okf` (`_relations`): the model is `relations_llm`, or the extractor's own model when that is not set, and `relations: false` turns it off.
"""
from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable
from datetime import datetime

from pydantic import BaseModel

from ladygraph.core.concept import extraction_schema
from ladygraph.core.normalize import faithful
from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import Embedder
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.config import NerConfig
from ladygraph.extractors.llm_okf import MAX_ITEMS, LlmOkfExtractor, render_document
from ladygraph.extractors.prompt import PromptConfig
from ladygraph.llm.base import LlmClient, LlmError
from ladygraph.ner.base import SpanTagger
from ladygraph.ner.candidates import spans_to_candidates
from ladygraph.ner.windows import recognize_windowed

log = logging.getLogger("ladygraph.extractors.ner")
WORD_MAX_CHARS = 60              # the extraction schema's limit on a concept's word


class NerExtractor(LlmOkfExtractor):
    kind = "ner"

    def __init__(self, llm: LlmClient, tagger: SpanTagger, config: NerConfig, *, embedder: Embedder | None = None,
                 producer: str | None = None, clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ),
                 prompt: PromptConfig | None = None, relations: bool = True, relations_llm: LlmClient | None = None):
        super().__init__(llm, embedder=embedder, producer=producer or f"{self.kind}-okf", clock=clock, prompt=prompt)
        self.tagger, self.config = tagger, config
        self.relations, self.relations_llm = relations, relations_llm or llm     # a tagger names no relations: a model reads the text for them
        self.stats: Counter = Counter()

    def _tagger_candidates(self, doc, changed: set[str]) -> list[dict]:
        """The candidates of the changed passages, best score first, one per (word, type), cut to what the schema allows."""
        cfg, best, found = self.config, {}, {}
        for passage in doc.passages:
            if passage.fingerprint not in changed:
                continue
            spans = recognize_windowed(self.tagger, faithful(passage.text), list(cfg.labels), size=cfg.window_words,
                                       overlap=cfg.overlap_words, threshold=cfg.threshold)
            for span in spans:
                key = (span.text.strip().lower(), cfg.labels.get(span.label))
                best[key] = max(best.get(key, 0.0), span.score)
            for cand in spans_to_candidates(spans, cfg.labels, min_score=cfg.threshold,
                                            describe=lambda s: cfg.description.format(label=s.label, text=s.text.strip())):
                if len(cand["word"]) <= WORD_MAX_CHARS:
                    found.setdefault((cand["word"].lower(), cand["type"]), cand)
        return [found[k] for k in sorted(found, key=lambda k: -best.get(k, 0.0))][:MAX_ITEMS]

    def _schema_for(self, ontology: Ontology) -> tuple[type[BaseModel], list[str]]:
        types = list(ontology.types)
        unknown = sorted(set(self.config.labels.values()) - set(types))
        if unknown:
            raise ValueError(f"extractor.ner.labels maps to types the ontology does not have: {unknown} (it has {types})")
        relations = [r for r, spec in ontology.relations.items() if spec.requires_actor != "human" and spec.origin != "entities"]
        return extraction_schema(types, relations, MAX_ITEMS), relations

    def _relations(self, doc, changed: set[str], ontology: Ontology, candidates: list[dict], schema, relations: list[str]) -> list[dict]:
        """The relations the text states between the concepts already found: ONE call, with the same schema and the same checks as `llm_okf`.
        The model is `relations_llm`, or `extractor.llm` when that is not set. `_relate` then verifies each quote in the passage, the types and
        the cardinality, and drops what fails, so a weak model costs coverage and not correctness. A failed call gives no relations, not an error."""
        if not self.relations or not relations or len(candidates) < 2:
            return []
        found = "\n".join(f"- {c['word']} ({c['type']}); found at: {c['quote']}" for c in candidates)
        prompt = f"{render_document(doc, changed)}\n\nConcepts already found. Use exactly these words for source and target:\n{found}"
        system = self.prompt.render_relations_system(brief=ontology.extractor_brief(), relations=relations)
        self.stats["relation_calls"] += 1
        try:
            reply = self.relations_llm.complete(system, prompt, schema)
        except LlmError as exc:
            log.warning("relations call failed: %s", exc)
            self.stats["relation_calls_failed"] += 1
            return []
        self.stats["relations_proposed"] += len(reply.relations)
        return [r.model_dump() for r in reply.relations]

    def _extract(self, doc, changed: set[str], ontology: Ontology) -> BaseModel:
        self.stats = Counter()
        schema, relations = self._schema_for(ontology)
        candidates = self._tagger_candidates(doc, changed)
        found = self._relations(doc, changed, ontology, candidates, schema, relations)
        return schema.model_validate({"candidates": candidates, **({"relations": found} if relations else {})})
