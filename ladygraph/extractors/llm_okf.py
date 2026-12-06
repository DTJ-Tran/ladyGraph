"""LLM extractor: one changed Document in, one Contribution out (see extractors/docs/LOGIC.md).

Flow: render the whole document, one LLM call for concepts and relations, ground every quote as
Evidence in code, place each concept in a context (pinned choices replay without the LLM),
assemble the Contribution. The LLM is untrusted: only quotes that are found in a changed passage
survive, and `validate_contribution` still checks the result afterwards.
"""
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from typing import Callable

from pydantic import BaseModel, Field

from ladygraph.core.concept import extraction_schema
from ladygraph.core.model import (Actorstamp, Concept, Context, ContextChoice, Contribution, Document, Evidence,
                        Passage, Relation, Word, concept_id, concept_path, context_id)
from ladygraph.core.normalize import faithful, fingerprint, for_matching
from ladygraph.core.ontology import Ontology, RelationCheck
from ladygraph.core.pipeline import Embedder, contribution_scope, replaces_for
from ladygraph.core.redaction import contact_sentences, only_contact_detail
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.prompt import PromptConfig      # CONTACT_NOTE: re-exported, the default wording
from ladygraph.llm.base import LlmClient

PROMPT_VERSION = "2"     # 2: the wording moved to the `prompt:` config (extractors/prompt.py) and the default names no domain
MAX_ITEMS = 40          # candidates (and relations) per document; keeps a runaway answer from hitting the token limit
MAX_DEPTH = 5           # context levels walked for one concept

class ContextPick(BaseModel):
    choice: int | None = Field(description="Number of the best existing topic, or null if none fits.")
    new_label: str | None = Field(default=None, description="Label of a new topic, when choice is null.")
    new_description: str | None = Field(default=None, description="One sentence saying what the new topic covers.")


@dataclass
class _Grounded:
    """A candidate whose quote was found in a changed passage."""
    word: str
    type: str
    description: str
    passage: Passage
    evidence: Evidence


@dataclass
class _Run:
    """State of one `extract` call."""
    doc: Document
    stamp: Actorstamp
    registry: ContextRegistry                       # a private copy; new draft contexts are added here
    pins: dict[tuple[str, str], ContextChoice]      # (passage fingerprint, word key) -> choice under this metadata
    new_contexts: list[Context] = field(default_factory=list)
    choices: list[ContextChoice] = field(default_factory=list)
    placed: dict[str, str] = field(default_factory=dict)   # word key -> context id, so one word gives one concept


class LlmOkfExtractor:
    kind = "llm_okf"                         # the value of `extractor.kind` that builds this one (extractors/build.py)

    def __init__(self, llm: LlmClient, *, embedder: Embedder | None = None, producer: str = "llm-okf",
                 clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ), prompt: PromptConfig | None = None):
        self.prompt = prompt or PromptConfig()          # the wording: the `prompt:` section of ladygraph.yaml (`load_prompt`)
        self.llm = llm
        self.embedder = embedder
        self.producer = producer
        self.clock = clock

    # --- Extractor protocol ---

    def extract(self, doc: Document, changed: set[str], ontology: Ontology, registry: ContextRegistry,
                pinned: list[ContextChoice], context_only: bool) -> Contribution:
        # `context_only` still re-extracts the reopened passages: replacing their evidence means
        # sending it again, and a pinned choice stores no quote to rebuild it from.
        replaces = replaces_for(doc, changed, pinned, context_only)
        scope = contribution_scope(doc, replaces)
        now = self.clock()
        stamp = Actorstamp(by=f"{self.producer}/{self.llm.model}/p{PROMPT_VERSION}{self.prompt.stamp_suffix()}", at=now)
        targets = [(p, faithful(p.text)) for p in doc.passages if p.fingerprint in changed]
        if not targets:
            return Contribution(**scope)

        found = self._extract(doc, changed, ontology)
        grounded = self._ground(doc, targets, found.candidates)

        run = _Run(doc=doc, stamp=stamp, registry=registry.copy(),
                   pins={(c.passage_fingerprint, for_matching(c.word)): c
                         for c in pinned if c.metadata_version == doc.version.metadata})
        concepts = self._assemble(run, grounded, now)
        noted = self._attach_contacts(doc, targets, concepts)
        if noted and self.embedder is not None:                 # the note changed the text the vector is made from
            vectors = self.embedder.embed([f"{c.title}. {c.description}" for c in noted], kind="document")
            for concept, vector in zip(noted, vectors):
                concept.embedding, concept.embedding_model = vector, self.embedder.model
        self._relate(run, concepts, targets, getattr(found, "relations", []), ontology)
        return Contribution(**scope, concepts=list(concepts.values()), contexts=run.new_contexts,
                            choices=run.choices)

    # --- contact details are context ---

    def _attach_contacts(self, doc: Document, targets: list[tuple[Passage, str]], concepts: dict[str, Concept]) -> list[Concept]:
        """A contact detail is never a concept. The sentence that holds one is evidence for the larger concept it
        elaborates: the concept of the same passage whose own quote is nearest, preferring one that comes before it,
        because a sentence usually continues the one above. A passage with no concept has nothing to attach to.

        Search ranks a concept by its title and description, not by its evidence, so a question about who to contact
        would never reach a concept that only holds the sentence as evidence. The concept's description therefore
        gets one short, fixed note saying what context it carries (`contact_note` of the prompt config). The note holds no source text,
        so the index still points and never copies. Returns the concepts whose description changed."""
        noted: dict[str, Concept] = {}
        for passage, text in targets:
            hosts = [(c, e) for c in concepts.values() for e in c.evidence if e.passage == passage.fingerprint]
            if not hosts:
                continue
            for start, end in contact_sentences(text):
                def nearness(item: tuple[Concept, Evidence]) -> tuple:
                    _, e = item
                    e_end = e.start + e.length
                    if e.start < end and start < e_end:                    # overlapping: it already covers part of it
                        return (0, 0, -e.length, item[0].id)
                    if e_end <= start:                                     # a concept before it
                        return (1, start - e_end, -e.length, item[0].id)
                    return (2, e.start - end, -e.length, item[0].id)       # a concept after it
                host = min(hosts, key=nearness)[0]
                hit = locate_quote(doc, [(passage, text)], text[start:end])
                if hit is not None and hit[1].id not in {e.id for e in host.evidence}:
                    host.evidence.append(hit[1])
                    if self.prompt.contact_note not in host.description:
                        host.description = f"{host.description} {self.prompt.contact_note}".strip()
                    noted[host.id] = host
        return list(noted.values())

    # --- [A] render and [B] extract ---

    def _extract(self, doc: Document, changed: set[str], ontology: Ontology) -> BaseModel:
        types = list(ontology.types)
        relations = [r for r, spec in ontology.relations.items() if spec.requires_actor != "human" and spec.origin != "entities"]
        schema = extraction_schema(types, relations, MAX_ITEMS)
        system = self.prompt.render_system(brief=ontology.extractor_brief(), types=types, relations=relations)
        return self.llm.complete(system, render_document(doc, changed), schema)

    # --- [G] ground ---

    def _ground(self, doc: Document, targets: list[tuple[Passage, str]], candidates) -> list[_Grounded]:
        grounded = []
        for cand in candidates:
            hit = locate_quote(doc, targets, cand.quote)
            if hit is None or not cand.word.strip() or only_contact_detail(cand.quote) or only_contact_detail(cand.word):
                continue                             # not in a changed passage, or a contact detail alone: dropped
            grounded.append(_Grounded(cand.word.strip(), cand.type, cand.description.strip(), hit[0], hit[1]))
        return grounded

    # --- [C] place and [E] assemble ---

    def _assemble(self, run: _Run, grounded: list[_Grounded], now: datetime) -> dict[str, Concept]:
        concepts: dict[str, Concept] = {}
        for g in grounded:
            key = for_matching(g.word)
            context = run.placed.get(key) or self._place(run, g, now)
            run.placed[key] = context
            run.choices.append(ContextChoice(passage_fingerprint=g.passage.fingerprint,
                                             metadata_version=run.doc.version.metadata,
                                             word=g.word, context=context, generated=run.stamp))
            cid = concept_id(run.doc.scope, context, g.word)
            concept = concepts.get(cid)
            if concept is None:
                concepts[cid] = Concept(
                    id=cid, scope=run.doc.scope, type=g.type, context=context, title=g.word,
                    path=concept_path(run.doc.scope, run.registry.path(context), g.word),
                    words=[Word(text=g.word, kind="document", generated=run.stamp)],
                    description=g.description, evidence=[g.evidence], generated=run.stamp)
            elif g.evidence.id not in {e.id for e in concept.evidence}:
                concept.evidence.append(g.evidence)
        if self.embedder is not None and concepts:       # one batch per document, so search can start from vectors
            vectors = self.embedder.embed([f"{c.title}. {c.description}" for c in concepts.values()], kind="document")
            for concept, vector in zip(concepts.values(), vectors):
                concept.embedding, concept.embedding_model = vector, self.embedder.model
        return concepts

    def _place(self, run: _Run, g: _Grounded, now: datetime) -> str:
        """Walk the context tree one level at a time, from the top. A pinned choice skips the LLM."""
        pin = run.pins.get((g.passage.fingerprint, for_matching(g.word)))
        if pin is not None and run.registry.get(pin.context) is not None:
            return pin.context

        vector = None
        if self.embedder is not None:
            vector = self.embedder.embed([f"{g.word}. {g.description}"])[0]
        metadata = {k: v if isinstance(v, list) else str(v)
                    for k, v in run.doc.metadata.items() if v not in (None, "", [])}
        parent: str | None = None
        for _ in range(MAX_DEPTH):
            options = run.registry.rank([parent], vector, metadata, g.passage.section)
            pick = self.llm.complete(self.prompt.render_pick_system(), pick_prompt(run.doc, g, [o.context for o in options]),
                                     ContextPick)
            if pick.choice is not None and 1 <= pick.choice <= len(options):
                parent = options[pick.choice - 1].context.id
                if not run.registry.children(parent):
                    return parent                    # nothing deeper to choose from
                continue
            if options and not (pick.new_label or "").strip():
                return options[0].context.id         # an unusable answer: take the best-ranked topic
            return self._new_context(run, g, pick, parent, now).id
        return parent

    def _new_context(self, run: _Run, g: _Grounded, pick: ContextPick, parent: str | None,
                     now: datetime) -> Context:
        label = (pick.new_label or "").strip() or g.passage.section or run.doc.title
        cid = context_id(run.doc.scope, parent, label)
        existing = run.registry.get(cid)
        if existing is not None:
            return existing
        description = (pick.new_description or "").strip()
        embedding = None
        if self.embedder is not None:
            embedding = self.embedder.embed([f"{label}. {description}"])[0]
        seen = {k: [str(x) for x in (v if isinstance(v, list) else [v])]
                for k, v in run.doc.metadata.items() if v not in (None, "", [])}
        if g.passage.section:
            seen["section"] = [g.passage.section]
        context = Context(id=cid, scope=run.doc.scope, parent=parent, label=label, description=description,
                          metadata_seen=seen, embedding=embedding,
                          embedding_model=self.embedder.model if self.embedder else "",
                          status="draft", created_at=now)
        run.registry.add(context)
        run.new_contexts.append(context)
        return context

    # --- relations ---

    def _relate(self, run: _Run, concepts: dict[str, Concept], targets, relations, ontology: Ontology) -> None:
        """Attach grounded relations. Type and cardinality rules are enforced here, so one bad relation is
        dropped and does not make `validate_contribution` reject the whole document."""
        by_word = {for_matching(c.title): c for c in concepts.values()}
        targets_of: dict[tuple[str, str], set[str]] = {}      # (source, type) -> targets
        sources_of: dict[tuple[str, str], set[str]] = {}      # (target, type) -> sources
        for rel in relations:
            source, target = by_word.get(for_matching(rel.source)), by_word.get(for_matching(rel.target))
            hit = locate_quote(run.doc, targets, rel.quote)
            if source is None or target is None or source.id == target.id or hit is None:
                continue                             # an endpoint or a quote we cannot verify
            check, _ = ontology.check_relation(rel.type, source.type, target.type, run.stamp.by)
            if check is RelationCheck.VIOLATION:
                continue                             # the model got the direction or the types wrong
            out = targets_of.setdefault((source.id, rel.type), set())
            into = sources_of.setdefault((target.id, rel.type), set())
            check, _ = ontology.check_cardinality(rel.type, len(out | {target.id}), len(into | {source.id}))
            if check is RelationCheck.VIOLATION:
                continue
            out.add(target.id)
            into.add(source.id)
            evidence = hit[1]
            if evidence.id not in {e.id for e in source.evidence}:
                source.evidence.append(evidence)
            if not any(r.type == rel.type and r.target == target.id for r in source.relations):
                source.relations.append(Relation(type=rel.type, target=target.id,
                                                 evidence_ids=[evidence.id], unit=run.doc.unit))


# ---------- helpers ----------

def render_document(doc: Document, changed: set[str]) -> str:
    """The whole document as one text. Passages to extract from are marked, the rest is context."""
    lines = [f"Document: {doc.title}"]
    meta = "; ".join(f"{k}={v}" for k, v in doc.metadata.items() if v not in (None, "", []))
    if meta:
        lines.append(f"Metadata: {meta}")
    if doc.reading:
        lines += ["", "Reading of this document, written to help you understand it. It is not a passage: never quote it.",
                  doc.reading]
    for n, p in enumerate(doc.passages, 1):
        mark = "extract" if p.fingerprint in changed else "context only"
        title = f" {p.section}" if p.section else ""
        lines += ["", f"=== passage {n} ({mark}){title} ===", p.text]
    return "\n".join(lines)


def evidence_id(passage: Passage, start: int, length: int) -> str:
    return "ev_" + sha256(f"{passage.fingerprint}|{start}|{length}".encode()).hexdigest()[:10]


def locate_quote(doc: Document, targets: list[tuple[Passage, str]], quote: str) -> tuple[Passage, Evidence] | None:
    """Find `quote` in the faithfully normalized text of a changed passage. The first match wins.

    The model never supplies a position: start and length come from this search, so a quote that
    is not in the text cannot become evidence.
    """
    wanted = faithful(quote)
    if not wanted:
        return None
    for passage, normalized in targets:
        start = normalized.find(wanted)
        if start >= 0:
            return passage, Evidence(
                id=evidence_id(passage, start, len(wanted)), resource=passage.address,
                passage=passage.fingerprint, start=start, length=len(wanted),
                fingerprint=fingerprint(normalized[start:start + len(wanted)]), unit=doc.unit,
                access_labels=doc.access_labels, stale_after=doc.valid_until)
    return None


def pick_prompt(doc: Document, g: _Grounded, options: list[Context]) -> str:
    topics = "\n".join(f"{n}. {c.label}: {c.description}" for n, c in enumerate(options, 1)) or "none yet"
    return (f"Document: {doc.title}\nSection: {g.passage.section or '-'}\n"
            f"Concept: {g.word}\nMeaning: {g.description}\n\nExisting topics:\n{topics}")
