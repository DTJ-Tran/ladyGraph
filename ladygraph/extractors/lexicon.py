"""Lexicon entries as concepts, chained to the concepts of the documents (`LexiconExtractor`).

The `entities:` config (sources/entities.py) finds codes and abbreviations and what they stand for. This extractor makes
the ones that deserve it into concepts, so a question that names a code finds it and can follow the links to the
document concepts that use it:

    document D --inner extractor--> concepts of D
                +-- LexiconExtractor adds, to the same contribution -->  a concept for each code D mentions
                                                                         and REFERS_TO links from D's concepts

  * title        the code as first written (`PL01B / QĐ.AA.007`). The title makes the concept id, so it must not change
                 when the meaning is reworded; the meaning is in the description.
  * description  one sentence with the meaning and the code (`describe_resolved`), or the code alone when no document
                 spells it out (`describe_unresolved`). Search embeds `title. description`, so a question that names
                 the code and a question that names the meaning both reach it.
  * User word    the code, stamped `human:<actor>` because the person who wrote the pattern in the config defined it.
  * evidence     where the meaning is written first, then up to `evidence_per_document` other mentions in this document.
                 Every document's contribution carries only its own evidence, so one concept collects evidence from many
                 documents, and the store merges them.
  * context      one top-level context per kind ("Form codes"), reused when it exists.

The concepts ride inside each document's own contribution, because a second contribution for the same unit would replace
the first. For the same reason a document is only read for the passages that changed.

A document concept gets `REFERS_TO` a code when its passage mentions the code and either the code is in the concept's own
words, or the concept is the heading of its passage (its evidence starts in the first `heading_chars`) and the passage is
not crowded (at most `max_codes_in_passage` codes). A concept that only shares a long passage or a table row with a code
is not linked: measured on the local example_kb, half of the links were of that kind (docs/PROGRESS.md).

A code with no known meaning that ends up with no link in this document gets no concept here: it would have nothing to
say and nothing to connect.

Known limit: the first evidence of a merged concept is the first unit's, not necessarily the one that holds the meaning.
This extractor puts the meaning first inside its own contribution; guaranteeing it across units is for the store.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from datetime import datetime

from ladygraph.core.model import (Actorstamp, Concept, Context, ContextChoice, Contribution, Document, Evidence, Relation, Word,
                        concept_id, concept_path, context_id)
from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import Embedder, Extractor
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.llm_okf import evidence_id
from ladygraph.sources.entities import Entry, EntityEngine, Lexicon


class LexiconExtractor:
    def __init__(self, inner: Extractor, engine: EntityEngine, lexicon: Lexicon, *, embedder: Embedder | None = None,
                 producer: str = "lexicon", clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ)):
        if engine.config.concepts is None:
            raise ValueError("the entities config has no `concepts:` section, so there is nothing to make concepts from")
        self.inner, self.engine, self.lexicon = inner, engine, lexicon
        self.rules = engine.config.concepts
        self.embedder = embedder
        self.producer = producer
        self.clock = clock
        self._eligible: dict[tuple[str, ...], bool] = {}

    # --- Extractor protocol ---

    def extract(self, doc: Document, changed: set[str], ontology: Ontology, registry: ContextRegistry,
                pinned: list[ContextChoice], context_only: bool) -> Contribution:
        contribution = self.inner.extract(doc, changed, ontology, registry, pinned, context_only)
        now = self.clock()
        human = Actorstamp(by=f"human:{self.rules.actor}", at=now)
        machine = Actorstamp(by=f"process:{self.producer}/1", at=now)

        concepts: dict[str, Concept] = {}
        contexts: dict[str, Context] = {}
        mentioned: dict[str, list[str]] = {}          # passage fingerprint -> ids of the concepts it mentions, in order
        meaningless: set[str] = set()                 # concepts of codes that no document spells out
        for passage in doc.passages:
            if passage.fingerprint not in changed:
                continue
            for key, pointer in self.engine.mentions(doc, passage):
                entry = self.lexicon.entries.get(key)
                if entry is None or not self._deserves(key, entry):
                    continue
                context = self._context(doc, registry, contexts, entry, now)
                cid = concept_id(doc.scope, context.id, entry.code)
                concept = concepts.get(cid)
                if concept is None:
                    concept = concepts[cid] = self._concept(doc, registry, context, cid, entry, human, machine)
                    if entry.best() is None:
                        meaningless.add(cid)
                evidence = Evidence(id=evidence_id(passage, pointer.start, pointer.length), resource=passage.address,
                                    passage=passage.fingerprint, start=pointer.start, length=pointer.length,
                                    fingerprint=pointer.fingerprint, unit=doc.unit, access_labels=list(doc.access_labels),
                                    stale_after=doc.valid_until)
                self._keep(concept, evidence, self._is_meaning(entry, passage.address, pointer.start))
                ids = mentioned.setdefault(passage.fingerprint, [])
                if cid not in ids:
                    ids.append(cid)

        linked = self._link(contribution, concepts, mentioned, doc)
        for cid in meaningless - linked:
            del concepts[cid]                          # nothing to say, nothing to connect
        if concepts and self.embedder is not None:
            vectors = self.embedder.embed([f"{k.title}. {k.description}" for k in concepts.values()], kind="document")
            for k, vector in zip(concepts.values(), vectors):
                k.embedding, k.embedding_model = vector, self.embedder.model
        used = {k.context for k in concepts.values()}                      # a context nothing ended up in is not made
        have = {x.id for x in contribution.contexts}
        contribution.concepts = [*contribution.concepts, *concepts.values()]
        contribution.contexts = [*contribution.contexts, *(c for c in contexts.values() if c.id in used and c.id not in have)]
        return contribution

    # --- which entries ---

    def _deserves(self, key: tuple[str, ...], entry: Entry) -> bool:
        if key not in self._eligible:
            self._eligible[key] = self.engine.kinds[entry.kind].concept and self.lexicon.eligible(entry, self.rules)
        return self._eligible[key]

    # --- one concept ---

    def _concept(self, doc: Document, registry: ContextRegistry, context: Context, cid: str, entry: Entry,
                 human: Actorstamp, machine: Actorstamp) -> Concept:
        best = entry.best()
        template = self.rules.describe_resolved if best else self.rules.describe_unresolved
        description = template.format(code=entry.code, meaning=best.text if best else "", count=entry.passages)
        concept = Concept(
            id=cid, scope=doc.scope, type=self.rules.type, context=context.id, title=entry.code,
            path=concept_path(doc.scope, registry.path(context.id) if registry.get(context.id) else [context.label], entry.code),
            words=[Word(text=entry.code, kind="user", generated=human)], description=description,
            evidence=[], generated=machine)
        if best is not None and best.at.start < 0:        # a title or a field names it: the document itself is the pointer
            concept.resource = best.at.document
        return concept

    @staticmethod
    def _is_meaning(entry: Entry, passage_address: str, start: int) -> bool:
        """Is this mention the code inside the line that spells it out? The answer's span is the whole definition line
        ("a) TKTT: Tài khoản thanh toán;") and the mention is the code in it, so the mention has to lie inside the span."""
        best = entry.best()
        return (best is not None and best.at.start >= 0 and best.at.passage == passage_address
                and best.at.start <= start < best.at.start + best.at.length)

    def _keep(self, concept: Concept, evidence: Evidence, is_meaning: bool) -> None:
        """The written meaning goes first and is never cut by the cap; other mentions fill what is left."""
        if evidence.id in {e.id for e in concept.evidence}:
            return
        cap = self.rules.evidence_per_document
        if is_meaning:
            concept.evidence.insert(0, evidence)
            del concept.evidence[cap:]
        elif len(concept.evidence) < cap:
            concept.evidence.append(evidence)

    def _context(self, doc: Document, registry: ContextRegistry, made: dict[str, Context], entry: Entry, now: datetime) -> Context:
        label = self.engine.label_of(entry.kind)
        wanted = label.casefold()
        for existing in registry.children(None):               # reuse a top-level context with the same name
            if existing.label.casefold() == wanted:
                return existing
        if label not in made:
            description = f"{label}: codes of kind {entry.kind} and what they stand for."
            embedding = self.embedder.embed([f"{label}. {description}"], kind="document")[0] if self.embedder else None
            made[label] = Context(id=context_id(doc.scope, None, label), scope=doc.scope, parent=None, label=label,
                                  description=description, metadata_seen={}, embedding=embedding,
                                  embedding_model=self.embedder.model if self.embedder else "", status="draft", created_at=now)
        return made[label]

    # --- the chain ---

    def _link(self, contribution: Contribution, concepts: dict[str, Concept], mentioned: dict[str, list[str]],
              doc: Document) -> set[str]:
        """REFERS_TO from each document concept to the codes its passage mentions, when the link is a real one."""
        rules, linked = self.rules, set()
        for concept in contribution.concepts:
            words = f"{concept.title} {concept.description}"
            have = {r.target for r in concept.relations if r.type == rules.relation}
            for evidence in concept.evidence:
                codes = mentioned.get(evidence.passage, [])
                for cid in codes:
                    if cid in have or len(have) >= rules.max_links:
                        continue
                    code = concepts[cid].title
                    in_words = re.search(r"(?<!\w)" + re.escape(code) + r"(?!\w)", words) is not None
                    heading = evidence.start <= rules.heading_chars and len(codes) <= rules.max_codes_in_passage
                    if in_words or heading:
                        have.add(cid)
                        linked.add(cid)
                        concept.relations.append(Relation(type=rules.relation, target=cid, evidence_ids=[evidence.id], unit=doc.unit))
        return linked
