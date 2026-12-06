"""Validating a Contribution before it is applied (INTERFACE §4).

OKF tolerance: anything conformant is kept. Errors are only for what would
break an invariant; everything else is a warning or a status change.
"""
from dataclasses import dataclass, field

from .model import Concept, Contribution, is_human
from .ontology import Ontology, RelationCheck


@dataclass
class Report:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate_contribution(c: Contribution, ontology: Ontology,
                          known_types: dict[str, str]) -> tuple[Contribution, Report]:
    """Return a cleaned copy of `c` and a report.

    `known_types` maps concept ids already in the store to their type, so
    relations to existing concepts can be checked against the ontology.
    """
    report = Report()
    types = {**known_types, **{k.id: k.type for k in c.concepts}}
    context_ids = {ctx.id for ctx in c.contexts}

    for ctx in c.contexts:
        if ctx.scope != c.scope:
            report.errors.append(f"context {ctx.id} is in scope {ctx.scope}, not {c.scope}")

    # Cardinality is counted within this contribution only; the store is not consulted.
    targets_of: dict[tuple[str, str], set[str]] = {}    # (source, type) -> targets
    sources_of: dict[tuple[str, str], set[str]] = {}    # (target, type) -> sources

    cleaned: list[Concept] = []
    for concept in c.concepts:
        where = f"concept {concept.id}"
        if concept.scope != c.scope:
            report.errors.append(f"{where} is in scope {concept.scope}, not {c.scope}")
            continue
        if not ontology.is_known_type(concept.type):
            report.warnings.append(f"{where}: unknown type {concept.type!r}, kept as generic")
        if c.contexts and concept.context not in context_ids:
            report.warnings.append(f"{where}: context {concept.context} not in this contribution")

        evidence = []
        for e in concept.evidence:
            if e.unit != c.unit:
                report.errors.append(f"{where}: evidence {e.id} belongs to unit {e.unit}")
            else:
                evidence.append(e)

        for w in concept.words:
            if w.kind == "user" and not is_human(w.generated.by):
                report.errors.append(f"{where}: user word {w.text!r} must come from a human glossary")

        relations = []
        for r in concept.relations:
            if r.unit != c.unit:
                report.errors.append(f"{where}: relation {r.type} belongs to unit {r.unit}")
                continue
            check, why = ontology.check_relation(r.type, concept.type, types.get(r.target),
                                                 concept.generated.by)
            if check is RelationCheck.VIOLATION:
                report.errors.append(f"{where}: {why}")
                continue
            if check is RelationCheck.UNDECLARED:
                report.warnings.append(f"{where}: {why}; kept as an untyped link")
            targets = targets_of.setdefault((concept.id, r.type), set())
            sources = sources_of.setdefault((r.target, r.type), set())
            card, why = ontology.check_cardinality(
                r.type, len(targets | {r.target}), len(sources | {concept.id}))
            if card is RelationCheck.VIOLATION:
                report.errors.append(f"{where}: {why} ({r.target})")
                continue
            targets.add(r.target)
            sources.add(concept.id)
            if r.target not in types:
                report.warnings.append(f"{where}: {r.type} → {r.target} is unresolved")
            relations.append(r)

        status = concept.status
        if not evidence and status == "stable":
            status = "draft"
            report.warnings.append(f"{where}: no evidence, set to draft")
        cleaned.append(concept.model_copy(update={
            "evidence": evidence, "relations": relations, "status": status}))

    return c.model_copy(update={"concepts": cleaned}), report
