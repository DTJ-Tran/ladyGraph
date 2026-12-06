"""How a save is PLANNED: the exact list of statements that applies a Contribution, worked out before any is run.

A save used to read the database between its own writes (which concepts does this unit touch, which edges now exist).
That cannot work through a server one request at a time, and it is also the reason a save was hard to reason about.
So a save is split in two. PLANNING only reads, and ends with a list of (query, parameters) steps. EXECUTING runs the
list, nothing else, inside one transaction: `LadybugStore` runs it in its own transaction, `LadybugFlightStore` sends it
to the server as one atomic `transaction` action. Both run the same plan, so they cannot disagree about what a save does.

The rules of what a save does are still not written here: `core.merge.apply_contribution` holds them. This module turns
their result into statements.

A plan ends with one step that moves the index REVISION (a counter in the Meta table) forward. The plan also records the
revision it was made against. A writer that cannot hold the database during planning (a remote one) sends "apply this
only if the revision is still R"; if another writer saved in between, the check fails, nothing is written, and the
writer plans again from the new state. A lost update is therefore impossible, and no lock has to be held while the
plan is made. (An embedded store plans inside its write transaction, so it never loses a race anyway.)

Parameters in the steps are plain Python values. Whoever executes them applies the `~` escape of `stores.reads`.
"""
from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from ladygraph.core.merge import apply_contribution
from ladygraph.core.model import Concept, Contribution, DocVersion
from ladygraph.core.normalize import for_matching
from ladygraph.stores.reads import CONCEPT_COLUMNS, CONTEXT_COLUMNS, EVIDENCE_COLUMNS, _Reads, _rows

Step = tuple[str, dict[str, Any]]


@dataclass(frozen=True)
class Plan:
    steps: list[Step]
    revision: str | None            # the revision the plan was made against; None when the index has none yet
    next_revision: str


class _Recorder:
    """Stands in for a writer while planning: it records each statement instead of running it."""

    def __init__(self) -> None:
        self.steps: list[Step] = []

    def run(self, query: str, params: dict[str, Any] | None = None) -> None:
        self.steps.append((query, dict(params or {})))


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False)


def _set_clause(alias: str, columns: Iterable[str]) -> str:
    return ", ".join(f"{alias}.{c} = ${c}" for c in columns)


REVISION_QUERY = "MATCH (m:Meta {key: 'revision'}) RETURN m.value"
REVISION_STEP = "MERGE (m:Meta {key: 'revision'}) ON CREATE SET m.value = $value ON MATCH SET m.value = $value"


class _Plans(_Reads):
    """Planning of saves. A subclass supplies nothing: it only needs a connection to read from, which every method here
    takes as `conn` (anything with `execute(query, params)` whose result has `has_next` and `get_next`)."""

    def plan_apply(self, conn, c: Contribution) -> Plan:
        """The steps that save `c`, planned against the state `conn` can see."""
        revision = self._revision(conn)          # FIRST, before anything else is read: see `_revision`
        w = _Recorder()
        self._plan_concepts(conn, w, c)
        self._save_pins(w, c)
        self._save_contexts(w, c)
        w.run("MERGE (v:Version {key: $key}) ON CREATE SET v.scope = $scope, v.unit = $unit, v.file = $file, "
              "v.metadata = $metadata, v.passages = $passages ON MATCH SET v.file = $file, v.metadata = $metadata, "
              "v.passages = $passages",
              {"key": f"{c.scope}|{c.unit}", "scope": c.scope, "unit": c.unit, **c.version.model_dump()})
        return self._seal(w, revision)

    def plan_drop(self, conn, scope: str, unit: str) -> Plan:
        """The steps that remove everything a unit contributed."""
        nothing = Contribution(scope=scope, unit=unit, version=DocVersion(file="", metadata="", passages=""),
                               replaces=None, access_labels=[], stale_after=None, concepts=[])
        revision = self._revision(conn)
        w = _Recorder()
        self._plan_concepts(conn, w, nothing)
        w.run("MATCH (p:Pin) WHERE p.scope = $scope AND p.unit = $unit DELETE p", {"scope": scope, "unit": unit})
        w.run("MATCH (v:Version {key: $key}) DELETE v", {"key": f"{scope}|{unit}"})
        return self._seal(w, revision)

    @staticmethod
    def _revision(conn) -> str | None:
        """The index revision. It is read BEFORE the state a plan is made from, and that order is the whole point: a
        writer that commits after this read moves the revision on, so the plan's check ("the revision is still R") fails
        and the plan is made again. Read at the END instead, it would already include a commit that the plan's earlier
        reads missed, the check would pass, and that writer's save would be lost."""
        found = list(_rows(conn.execute(REVISION_QUERY)))
        return found[0][0] if found else None

    @staticmethod
    def _seal(w: _Recorder, current: str | None) -> Plan:
        """Add the step that moves the revision on, and note which revision this plan starts from."""
        following = str(int(current or "0") + 1)
        w.run(REVISION_STEP, {"value": following})
        return Plan(w.steps, current, following)

    def _plan_concepts(self, conn, w: _Recorder, c: Contribution) -> None:
        """Steps 1 to 4 of a save, by the rules of core.merge, on the concepts this unit has anything to do with."""
        owners = {cid for (cid,) in _rows(conn.execute(
            "MATCH (k:Concept)-[:SUPPORTED_BY]->(e:Evidence) WHERE k.scope = $scope AND e.unit = $unit RETURN DISTINCT k.id",
            {"scope": c.scope, "unit": c.unit}))}
        owners |= {owner for (owner,) in _rows(conn.execute(
            "MATCH (r:Relation) WHERE r.scope = $scope AND r.unit = $unit RETURN DISTINCT r.owner",
            {"scope": c.scope, "unit": c.unit}))}
        ids = owners | {concept.id for concept in c.concepts}
        before = self._load_concepts(conn, c.scope, ids)
        after = apply_contribution(before, c).concepts
        old_evidence: set[str] = set()
        touched: set[str] = set()
        for cid in sorted(ids):
            old, new = before.get(cid), after.get(cid)
            if old == new:
                continue                                              # nothing about this concept changed
            touched.add(cid)
            if old is not None:
                old_evidence |= {self._evidence_key(c.scope, e.id) for e in old.evidence}
                w.run("MATCH (k:Concept {id: $id}) DETACH DELETE k", {"id": cid})
                w.run("MATCH (r:Relation) WHERE r.owner = $id DELETE r", {"id": cid})
            if new is not None:
                self._insert_concept(w, new)
        if old_evidence:                                              # evidence that no concept cites any more
            w.run("MATCH (e:Evidence) WHERE e.key IN $keys AND NOT EXISTS { MATCH (:Concept)-[:SUPPORTED_BY]->(e) } "
                  "DELETE e", {"keys": sorted(old_evidence)})
        self._plan_edges(conn, w, c.scope, touched, after)

    def _plan_edges(self, conn, w: _Recorder, scope: str, touched: set[str], after: dict[str, Concept]) -> None:
        """Rebuild every edge that touches a changed concept, from the relation rows as they will be after the save.

        Edges are a derived copy of the rows (see stores/ladybug.py): one for each row whose two ends exist. The rows
        after the save are the new rows of the changed concepts, plus the rows OTHER concepts own that point at a changed
        one (those are unchanged by this save, so they are read now). Which concepts exist afterwards is the set that
        exists now, minus the changed concepts that are gone, plus the changed ones that exist."""
        if not touched:
            return
        wanted = sorted(touched)
        w.run("MATCH (a:Concept)-[e:RELATES]->(b:Concept) WHERE a.id IN $ids OR b.id IN $ids DELETE e", {"ids": wanted})
        rows: dict[str, tuple] = {}
        for cid in wanted:                                            # rows owned by a changed concept: its new ones
            concept = after.get(cid)
            for seq, r in enumerate(concept.relations if concept else []):
                rows[f"{cid}#{seq}"] = (cid, r.target, r.type, r.weight, r.unit)
        for key, owner, target, kind, weight, unit in _rows(conn.execute(
                "MATCH (r:Relation) WHERE r.scope = $scope AND r.target IN $ids RETURN r.key, r.owner, r.target, r.type, "
                "r.weight, r.unit", {"scope": scope, "ids": wanted})):
            if owner not in touched:                                  # an owner that changed is replaced by its new rows
                rows[key] = (owner, target, kind, weight, unit)
        endpoints = sorted({end for owner, target, *_ in rows.values() for end in (owner, target)})
        existing = {cid for (cid,) in _rows(conn.execute(
            "MATCH (c:Concept) WHERE c.scope = $scope AND c.id IN $ids RETURN c.id",
            {"scope": scope, "ids": endpoints}))} if endpoints else set()
        existing = (existing - {cid for cid in touched if cid not in after}) | {cid for cid in touched if cid in after}
        for key in sorted(rows):
            owner, target, kind, weight, unit = rows[key]
            if owner in existing and target in existing:
                w.run("MATCH (a:Concept {id: $owner}), (b:Concept {id: $target}) "
                      "CREATE (a)-[:RELATES {type: $type, weight: $weight, unit: $unit, rid: $rid}]->(b)",
                      {"owner": owner, "target": target, "type": kind, "weight": weight, "unit": unit, "rid": key})

    def _insert_concept(self, w: _Recorder, concept: Concept) -> None:
        d = concept.model_dump(mode="json")
        params = {"id": d["id"], "scope": d["scope"], "path": d["path"], "type": d["type"], "context": d["context"],
                  "title": d["title"], "description": d["description"], "resource": d["resource"], "body": d["body"],
                  "generated_by": d["generated"]["by"], "generated_at": d["generated"]["at"],
                  "verified": _json(d["verified"]), "status": d["status"], "merged_into": d["merged_into"],
                  "embedding": d["embedding"], "embedding_model": d["embedding_model"], "words": _json(d["words"]),
                  "extra": _json(d["extra"])}
        w.run("CREATE (:Concept {" + ", ".join(f"{col}: ${col}" for col in CONCEPT_COLUMNS) + "})", params)
        for seq, e in enumerate(d["evidence"]):
            key = self._evidence_key(concept.scope, e["id"])
            fields = {"scope": concept.scope, "id": e["id"], "resource": e["resource"], "passage": e["passage"],
                      "start": e["start"], "length": e["length"], "fingerprint": e["fingerprint"], "unit": e["unit"],
                      "access_labels": e["access_labels"], "stale_after": e["stale_after"]}
            w.run(f"MERGE (x:Evidence {{key: $key}}) ON CREATE SET {_set_clause('x', EVIDENCE_COLUMNS)} "
                  f"ON MATCH SET {_set_clause('x', EVIDENCE_COLUMNS)}", {"key": key, **fields})
            w.run("MATCH (k:Concept {id: $id}), (x:Evidence {key: $key}) CREATE (k)-[:SUPPORTED_BY {seq: $seq}]->(x)",
                  {"id": concept.id, "key": key, "seq": seq})
        for seq, r in enumerate(d["relations"]):
            w.run("CREATE (:Relation {key: $key, scope: $scope, owner: $owner, seq: $seq, type: $type, target: $target, "
                  "weight: $weight, evidence_ids: $evidence_ids, unit: $unit})",
                  {"key": f"{concept.id}#{seq}", "scope": concept.scope, "owner": concept.id, "seq": seq,
                   "type": r["type"], "target": r["target"], "weight": r["weight"],
                   "evidence_ids": r["evidence_ids"], "unit": r["unit"]})

    def _save_pins(self, w: _Recorder, c: Contribution) -> None:
        """Pinned choices follow their passages: the ones for replaced passages are dropped and re-sent."""
        if c.replaces is None:
            w.run("MATCH (p:Pin) WHERE p.scope = $scope AND p.unit = $unit DELETE p", {"scope": c.scope, "unit": c.unit})
        elif c.replaces:
            w.run("MATCH (p:Pin) WHERE p.scope = $scope AND p.unit = $unit AND p.passage IN $passages DELETE p",
                  {"scope": c.scope, "unit": c.unit, "passages": sorted(set(c.replaces))})
        chosen = {(ch.passage_fingerprint, for_matching(ch.word)): ch for ch in c.choices}      # the last one wins
        for (passage, wordkey), ch in chosen.items():
            key = f"{c.scope}|{c.unit}|{passage}|{wordkey}"
            w.run("MERGE (p:Pin {key: $key}) ON CREATE SET p.scope = $scope, p.unit = $unit, p.passage = $passage, "
                  "p.wordkey = $wordkey, p.metadata_version = $mv, p.word = $word, p.context = $context, "
                  "p.generated_by = $by, p.generated_at = $at ON MATCH SET p.metadata_version = $mv, p.word = $word, "
                  "p.context = $context, p.generated_by = $by, p.generated_at = $at",
                  {"key": key, "scope": c.scope, "unit": c.unit, "passage": passage, "wordkey": wordkey,
                   "mv": ch.metadata_version, "word": ch.word, "context": ch.context,
                   "by": ch.generated.by, "at": ch.generated.at.isoformat()})

    def _save_contexts(self, w: _Recorder, c: Contribution) -> None:
        """A context that exists already is left alone: ids are permanent and an admin may have edited it since."""
        for ctx in c.contexts:
            d = ctx.model_dump(mode="json")
            w.run("MERGE (x:Context {id: $id}) ON CREATE SET " + _set_clause("x", [col for col in CONTEXT_COLUMNS if col != "id"]),
                  {"id": d["id"], "scope": d["scope"], "parent": d["parent"], "label": d["label"],
                   "description": d["description"], "metadata_seen": _json(d["metadata_seen"]),
                   "embedding": d["embedding"], "embedding_model": d["embedding_model"], "status": d["status"],
                   "created_at": d["created_at"]})
