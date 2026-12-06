"""Pipeline interfaces and the update stage (INTERFACE §6).

Source and Resolver are separate: a Source feeds the index in batches during
update; a Resolver serves search requests, many addresses at once.
"""
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

from .model import (
    ContextChoice,
    Contribution,
    Document,
    DocVersion,
    Evidence,
    Resolution,
    Shape,
)
from .ontology import Ontology
from .query import Hit, Query
from .registry import ContextRegistry
from .validate import Report, validate_contribution


class Source(Protocol):
    scheme: str
    shape: Shape

    def manifest(self, scope: str, now: datetime) -> dict[str, DocVersion]:
        """Valid change units only, with their versions. Must be cheap.
        Skips units still being processed."""
        ...

    def read(self, scope: str, unit: str) -> Document: ...

    def next_boundary(self, scope: str, now: datetime) -> datetime | None:
        """The earliest upcoming valid_from or valid_until.
        Specifically: An update scheduler's clock. It returns the next instant 
        any document becomes effective, expires or is replaced, so the pipeline 
        reruns exactly then. Documents enter or leave the index on time, and 
        concepts that lose all their evidence get deleted or deprecated, 
        without waiting for database changes.
        """
        ...


class Resolver(Protocol):
    scheme: str

    def resolve_many(self, evidence: list[Evidence], timeout_s: float,
                     with_content: bool = False) -> dict[str, Resolution]:
        """Keyed by evidence id. On timeout, `unconfirmed`, never dropped."""
        ...


class Extractor(Protocol):
    def extract(self, doc: Document, changed: set[str], ontology: Ontology,
                registry: ContextRegistry, pinned: list[ContextChoice],
                context_only: bool) -> Contribution:
        """Produce Concepts for the passages in `changed` (Fingerprints); leave
        every other passage alone. With `context_only`, the text is unchanged:
        re-choose contexts for `changed` without re-extracting. The returned
        Contribution must set `replaces`, `access_labels` and `stale_after`
        (use `contribution_scope`)."""
        ...


class GraphStore(Protocol):
    def apply(self, contribution: Contribution) -> None: ...      # atomic; ownership rules
    def drop_unit(self, scope: str, unit: str) -> None: ...
    def versions(self, scope: str) -> dict[str, DocVersion]: ...
    def pinned(self, scope: str, unit: str) -> list[ContextChoice]: ...
    def known_types(self, scope: str) -> dict[str, str]: ...      # concept id -> type
    def registry(self, scope: str) -> ContextRegistry: ...
    def search(self, q: Query) -> list[Hit]: ...
    def export(self, scope: str, path: Path) -> None: ...


EmbedKind = Literal["document", "query"]


@runtime_checkable
class Embedder(Protocol):
    """Text to vectors, sync and async like `llm.LlmClient`.

    Contract (the helpers in `embedding.base` check it):
      * one vector per text, in the order given; an empty list gives an empty list;
      * every vector has `dimensions` values and unit length (L2), so cosine similarity is a dot product.
        A text with no content may embed to the zero vector;
      * `model` names the vector space. Vectors from different models are never compared, and a store records
        the model next to each vector (`Context.embedding_model`);
      * `kind` is "document" for text that is stored (concepts, contexts) and "query" for a search question.
        Models trained with separate query and document prompts use it; the others ignore it.
    """
    model: str
    dimensions: int | None          # None until the first call, for an endpoint that reports its size then

    def embed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]: ...

    async def aembed(self, texts: Sequence[str], *, kind: EmbedKind = "document") -> list[list[float]]: ...


# ---------- update ----------

Action = Literal["add", "file", "passages", "metadata", "unchanged", "drop"]


def classify(old: DocVersion | None, new: DocVersion | None) -> Action:
    if new is None:
        return "drop"
    if old is None:
        return "add"
    if old == new:
        return "unchanged"
    if old.file != new.file:
        return "file"
    if old.passages != new.passages:
        return "passages"
    return "metadata"


def plan_update(source_versions: dict[str, DocVersion],
                store_versions: dict[str, DocVersion]) -> dict[str, Action]:
    units = source_versions.keys() | store_versions.keys()
    plan = {u: classify(store_versions.get(u), source_versions.get(u)) for u in units}
    return {u: a for u, a in plan.items() if a != "unchanged"}


def changed_passages(doc: Document, action: Action,
                     pinned: list[ContextChoice]) -> tuple[set[str], set[str] | None]:
    """(passages the extractor runs on, passages whose evidence is replaced).

    - add: everything; replace the whole unit.
    - metadata: re-open choices made under other metadata, context only.
    - file / passages: new or changed passages are extracted; evidence of
      those and of passages that disappeared is replaced. Unchanged passages
      keep their evidence and pinned choices.
    """
    current = {p.fingerprint for p in doc.passages}
    before = {c.passage_fingerprint for c in pinned}
    if action == "add" or not pinned:
        return current, None
    if action == "metadata":
        reopened = {c.passage_fingerprint for c in pinned
                    if c.metadata_version != doc.version.metadata} & current
        return reopened, reopened
    changed = current - before
    return changed, changed | (before - current)


def replaces_for(doc: Document, changed: set[str], pinned: list[ContextChoice],
                 context_only: bool) -> set[str] | None:
    """The `replaces` set `run_update` expects, from what an extractor is given.

    Same rule as `changed_passages`, for an extractor that sees `changed` but not the action:
    no pinned choices means a new unit, so the whole unit is replaced (None).
    """
    if not pinned:
        return None
    if context_only:
        return set(changed)
    before = {c.passage_fingerprint for c in pinned}
    current = {p.fingerprint for p in doc.passages}
    return set(changed) | (before - current)


def contribution_scope(doc: Document, replaces: set[str] | None) -> dict:
    """Fields every Contribution from `doc` must carry."""
    return {
        "scope": doc.scope, "unit": doc.unit, "version": doc.version,
        "replaces": None if replaces is None else sorted(replaces),
        "access_labels": doc.access_labels, "stale_after": doc.valid_until,
    }


@dataclass
class UpdateResult:
    applied: dict[str, Action] = field(default_factory=dict)
    dropped: list[str] = field(default_factory=list)
    rejected: dict[str, Report] = field(default_factory=dict)
    next_run: datetime | None = None


def run_update(scope: str, source: Source, extractor: Extractor, store: GraphStore,
               ontology: Ontology, now: datetime) -> UpdateResult:
    result = UpdateResult()
    plan = plan_update(source.manifest(scope, now), store.versions(scope))
    registry = store.registry(scope)

    for unit, action in sorted(plan.items()):
        if action == "drop":
            store.drop_unit(scope, unit)
            result.dropped.append(unit)
            continue
        doc = source.read(scope, unit)
        pinned = store.pinned(scope, unit)
        run_on, replaces = changed_passages(doc, action, pinned)
        contribution = extractor.extract(doc, run_on, ontology, registry, pinned,
                                         context_only=(action == "metadata"))
        expected = contribution_scope(doc, replaces)
        if contribution.replaces != expected["replaces"]:
            raise ValueError(f"extractor set replaces={contribution.replaces} for unit {unit}, "
                             f"expected {expected['replaces']}")
        cleaned, report = validate_contribution(contribution, ontology, store.known_types(scope))
        if not report.ok:
            result.rejected[unit] = report
            continue
        store.apply(cleaned)
        for ctx in cleaned.contexts:
            registry.add(ctx)
        result.applied[unit] = action

    result.next_run = source.next_boundary(scope, now)
    return result
