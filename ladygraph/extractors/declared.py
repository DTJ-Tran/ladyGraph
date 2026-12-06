"""Concepts from entries that a human already described, with no LLM (INTERFACE §6, `DeclaredExtractor`).

A routing rule, a glossary term or a taxonomy is not prose to interpret. It already says what it is called and which
words people use for it. Asking a model to read it only produces fragments: a concept made of one keyword out of
sixteen, or of a route name. So a Document with `declared` set becomes exactly one Concept:

  * title        the entry's name (`Declared.word`), also stored as a Document word;
  * User words   its keywords and aliases, stamped `human:<source>` because a person declared them. Search matches a
                 question against them (`retrieval/searcher.py`), and `a & b & !c` clauses work as in the backend;
  * description  its other lines plus a sample of its keywords. The vector and the Decider read this text, so even a
                 question that contains no keyword exactly can still find the concept by meaning;
  * evidence     the title, where it stands in the entry's passage, with its fingerprint, like any other evidence;
  * context      one top-level context per list the entry came from ("Query route rules"), reused when it exists.

`DeclaredOrLlm` sends each Document to this extractor when it is declared and to the LLM extractor when it is not, so a
source can hold both, such as a blueprint with rules and a prompt that needs reading.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime

from ladygraph.core.model import (Actorstamp, Concept, Context, ContextChoice, Contribution, Declared, Document, Evidence, Word,
                        concept_id, concept_path, context_id)
from ladygraph.core.normalize import faithful, fingerprint, for_matching
from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import Embedder, Extractor, contribution_scope, replaces_for
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.core.words import positive_terms, split_clause
from ladygraph.extractors.llm_okf import evidence_id

DESCRIPTION_WORDS = 8                 # how many keywords the description repeats, for the vector and the Decider
DESCRIPTION_CHARS = 420


class DeclaredExtractor:
    def __init__(self, *, embedder: Embedder | None = None, types: dict[str, str] | None = None,
                 producer: str = "declared", clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ)):
        """`types` maps an entry kind to an ontology type. A kind it does not name uses `Declared.type`, then the
        type `term` if the ontology has one, then the first type of the ontology."""
        self.embedder = embedder
        self.types = types or {}
        self.producer = producer
        self.clock = clock

    # --- Extractor protocol ---

    def extract(self, doc: Document, changed: set[str], ontology: Ontology, registry: ContextRegistry,
                pinned: list[ContextChoice], context_only: bool) -> Contribution:
        scope = contribution_scope(doc, replaces_for(doc, changed, pinned, context_only))
        declared = doc.declared
        if declared is None:
            return Contribution(**scope)
        evidence = self._evidence(doc, declared.word)
        if evidence is None:                                   # the name is not in the text: nothing to point at
            return Contribution(**scope)
        now = self.clock()
        machine = Actorstamp(by=f"process:{self.producer}/1", at=now)
        human = Actorstamp(by=f"human:{declared.source}", at=now)

        label = declared.kind[:1].upper() + declared.kind[1:] if declared.kind else doc.title
        context = self._context(doc, registry, label, declared.kind, now)
        new_contexts = [] if registry.get(context.id) is not None else [context]

        description = self._description(declared)
        words = [Word(text=declared.word, kind="document", generated=machine)]
        seen = {for_matching(declared.word)}
        for keyword in declared.keywords:
            if not split_clause(keyword)[0] or for_matching(keyword) in seen:      # a clause with no positive term never matches
                continue
            seen.add(for_matching(keyword))
            words.append(Word(text=keyword, kind="user", generated=human))
        concept = Concept(
            id=concept_id(doc.scope, context.id, declared.word), scope=doc.scope,
            path=concept_path(doc.scope, registry.path(context.id) if registry.get(context.id) else [context.label],
                              declared.word),
            type=self._type(declared.kind, declared.type, ontology), context=context.id, title=declared.word,
            words=words, description=description, evidence=[evidence], generated=machine)
        if self.embedder is not None:
            concept.embedding = self.embedder.embed([f"{concept.title}. {description}"], kind="document")[0]
            concept.embedding_model = self.embedder.model
        return Contribution(**scope, concepts=[concept], contexts=new_contexts)

    # --- parts ---

    def _type(self, kind: str, declared_type: str, ontology: Ontology) -> str:
        for candidate in (self.types.get(kind), declared_type, "term"):
            if candidate and ontology.is_known_type(candidate):
                return candidate
        return next(iter(ontology.types))

    @staticmethod
    def _description(declared: Declared) -> str:
        """Readable and deterministic. Clauses are written as their positive terms, which is what a person would say."""
        shown = [" ".join(positive_terms(keyword)) for keyword in declared.keywords]
        sample = list(dict.fromkeys(s for s in shown if s))[:DESCRIPTION_WORDS]
        sentences = [*declared.facts, *([f"Related words: {'; '.join(sample)}"] if sample else [])]
        return ". ".join(s.rstrip(".") for s in sentences)[:DESCRIPTION_CHARS]

    @staticmethod
    def _evidence(doc: Document, title: str) -> Evidence | None:
        quote = faithful(title)
        for passage in doc.passages:
            text = faithful(passage.text)
            start = text.find(quote)
            if quote and start >= 0:
                return Evidence(id=evidence_id(passage, start, len(quote)), resource=passage.address,
                                passage=passage.fingerprint, start=start, length=len(quote),
                                fingerprint=fingerprint(quote), unit=doc.unit, access_labels=list(doc.access_labels),
                                stale_after=doc.valid_until)
        return None

    def _context(self, doc: Document, registry: ContextRegistry, label: str, kind: str, now: datetime) -> Context:
        wanted = for_matching(label)
        for existing in registry.children(None):               # reuse a top-level context with the same name
            if for_matching(existing.label) == wanted:
                return existing
        description = f"Configuration entries of kind {kind}." if kind else f"Entries of {label}."
        embedding = self.embedder.embed([f"{label}. {description}"], kind="document")[0] if self.embedder else None
        return Context(id=context_id(doc.scope, None, label), scope=doc.scope, parent=None, label=label,
                       description=description, metadata_seen={"kind": [kind]} if kind else {}, embedding=embedding,
                       embedding_model=self.embedder.model if self.embedder else "", status="draft", created_at=now)


class DeclaredOrLlm:
    """A declared Document goes to the declared extractor, any other to the LLM extractor."""

    def __init__(self, declared: Extractor, llm: Extractor):
        self.declared, self.llm = declared, llm

    def extract(self, doc: Document, changed: set[str], ontology: Ontology, registry: ContextRegistry,
                pinned: list[ContextChoice], context_only: bool) -> Contribution:
        target = self.declared if doc.declared is not None else self.llm
        return target.extract(doc, changed, ontology, registry, pinned, context_only)
