"""Applying a Contribution, and merging Concepts (INTERFACE §3, ownership).

A change unit owns the Evidence and Relations it contributed, not the Concepts.
These functions work on an in-memory view of one scope; a GraphStore applies
the same rules atomically in its own storage.
"""
from dataclasses import dataclass, field
from typing import Literal

from .model import Concept, Contribution, Evidence, is_human

Event = Literal["created", "updated", "deprecated", "deleted", "merged"]


@dataclass
class ApplyResult:
    concepts: dict[str, Concept]
    events: list[tuple[Event, str]] = field(default_factory=list)


def _text_winner(old: Concept, new: Concept) -> Concept:
    """Human content wins; otherwise the newest generated.at."""
    old_h, new_h = is_human(old.generated.by), is_human(new.generated.by)
    if old_h != new_h:
        return old if old_h else new
    return new if new.generated.at >= old.generated.at else old


def _merge_into(base: Concept, incoming: Concept) -> Concept:
    text = _text_winner(base, incoming)
    seen_words = {(w.text, w.kind) for w in base.words}
    seen_evidence = {e.id for e in base.evidence}
    seen_relations = {(r.type, r.target, r.unit) for r in base.relations}
    return base.model_copy(update={
        "title": text.title,
        "description": text.description,
        "embedding": text.embedding,            # the vector describes the winning text, so it travels with it
        "embedding_model": text.embedding_model,
        "body": text.body,
        "generated": text.generated,
        "words": base.words + [w for w in incoming.words if (w.text, w.kind) not in seen_words],
        "evidence": base.evidence + [e for e in incoming.evidence if e.id not in seen_evidence],
        "relations": base.relations + [r for r in incoming.relations
                                       if (r.type, r.target, r.unit) not in seen_relations],
        "verified": base.verified + [v for v in incoming.verified if v not in base.verified],
    })


def _replaced(e: Evidence, c: Contribution) -> bool:
    return e.unit == c.unit and (c.replaces is None or e.passage in c.replaces)


def apply_contribution(concepts: dict[str, Concept], c: Contribution) -> ApplyResult:
    """1. Remove this unit's Evidence for the replaced passages (all of them when
    `replaces` is None), and Relations that lose all their Evidence. Relations
    with no Evidence (structural ones, from the database) are re-sent with every
    Contribution, so they are always replaced. 2. Restamp the unit's remaining
    Evidence with the current access labels and stale_after. 3. Merge in the
    new Concepts. 4. A Concept left with no Evidence is deprecated if a human
    verified it, otherwise deleted."""
    result = ApplyResult(concepts={})
    touched: set[str] = set()
    stamp = {"access_labels": c.access_labels, "stale_after": c.stale_after}

    for cid, concept in concepts.items():
        if concept.scope != c.scope:
            result.concepts[cid] = concept
            continue
        removed = {e.id for e in concept.evidence if _replaced(e, c)}
        kept_ev = [e.model_copy(update=stamp) if e.unit == c.unit else e
                   for e in concept.evidence if e.id not in removed]
        kept_rel = [r for r in concept.relations
                    if r.unit != c.unit
                    or (r.evidence_ids and not set(r.evidence_ids) <= removed)]
        if removed or len(kept_rel) != len(concept.relations):
            touched.add(cid)
        result.concepts[cid] = concept.model_copy(update={"evidence": kept_ev, "relations": kept_rel})

    for incoming in c.concepts:
        incoming = incoming.model_copy(update={"evidence": [
            e.model_copy(update=stamp) if e.unit == c.unit else e for e in incoming.evidence]})
        current = result.concepts.get(incoming.id)
        if current is None:
            result.concepts[incoming.id] = incoming
            result.events.append(("created", incoming.id))
        else:
            result.concepts[incoming.id] = _merge_into(current, incoming)
            result.events.append(("updated", incoming.id))
        touched.discard(incoming.id)

    for cid in touched:
        concept = result.concepts[cid]
        if concept.evidence or concept.merged_into:
            continue
        if any(is_human(v.by) for v in concept.verified):
            result.concepts[cid] = concept.model_copy(update={"status": "deprecated"})
            result.events.append(("deprecated", cid))
        else:
            del result.concepts[cid]
            result.events.append(("deleted", cid))
    return result


def merge_concepts(keep: Concept, other: Concept) -> tuple[Concept, Concept]:
    """Merge `other` into `keep`. The older id survives; the caller passes the
    older one as `keep`. `other` becomes a Redirect."""
    if keep.scope != other.scope:
        raise ValueError("concepts in different scopes never merge")
    merged = _merge_into(keep, other)
    redirect = other.model_copy(update={
        "merged_into": keep.id, "evidence": [], "relations": [], "status": "deprecated",
    })
    return merged, redirect
