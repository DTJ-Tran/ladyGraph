"""The READ side of a LadyGraph index on LadybugDB, with no database engine imported.

Two stores read an index: `LadybugStore` (a file, through the embedded engine) and `LadybugFlightStore` (a server, over
Arrow Flight). Both use this one copy of what a row means and how it becomes a `Concept`, a `Context` or an `Edge`, so
they cannot drift apart. It lives here, apart from `stores/ladybug.py`, so a client that only talks to a server does not
need the embedded engine installed (no `ladybug` package, only `pyarrow`).

The class that uses `_Reads` supplies one thing: `_read_transaction()`, a context manager that gives a connection with
`execute(query, params)`, whose result has `has_next()` and `get_next()`.
"""
from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from ladygraph.core.model import Concept, Context, ContextChoice, DocVersion
from ladygraph.core.registry import ContextRegistry

SCHEMA_VERSION = "2"      # 1 had no RELATES edges; opening a version 1 database builds them

SCHEMA = [
    "CREATE NODE TABLE IF NOT EXISTS Meta(key STRING PRIMARY KEY, value STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Concept(id STRING PRIMARY KEY, scope STRING, path STRING, type STRING, "
    "context STRING, title STRING, description STRING, resource STRING, body STRING, generated_by STRING, "
    "generated_at STRING, verified STRING, status STRING, merged_into STRING, embedding DOUBLE[], "
    "embedding_model STRING, words STRING, extra STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Evidence(key STRING PRIMARY KEY, scope STRING, id STRING, resource STRING, "
    "passage STRING, start INT64, length INT64, fingerprint STRING, unit STRING, access_labels STRING[], "
    "stale_after STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Relation(key STRING PRIMARY KEY, scope STRING, owner STRING, seq INT64, "
    "type STRING, target STRING, weight DOUBLE, evidence_ids STRING[], unit STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Context(id STRING PRIMARY KEY, scope STRING, parent STRING, label STRING, "
    "description STRING, metadata_seen STRING, embedding DOUBLE[], embedding_model STRING, status STRING, "
    "created_at STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Pin(key STRING PRIMARY KEY, scope STRING, unit STRING, passage STRING, "
    "wordkey STRING, metadata_version STRING, word STRING, context STRING, generated_by STRING, generated_at STRING)",
    "CREATE NODE TABLE IF NOT EXISTS Version(key STRING PRIMARY KEY, scope STRING, unit STRING, file STRING, "
    "metadata STRING, passages STRING)",
    "CREATE REL TABLE IF NOT EXISTS SUPPORTED_BY(FROM Concept TO Evidence, seq INT64)",
    # derived from the Relation rows, never the only copy; `rid` is the key of the row an edge was made from
    "CREATE REL TABLE IF NOT EXISTS RELATES(FROM Concept TO Concept, type STRING, weight DOUBLE, unit STRING, rid STRING)",
]

CONCEPT_COLUMNS = ["id", "scope", "path", "type", "context", "title", "description", "resource", "body",
                   "generated_by", "generated_at", "verified", "status", "merged_into", "embedding",
                   "embedding_model", "words", "extra"]
EVIDENCE_COLUMNS = ["scope", "id", "resource", "passage", "start", "length", "fingerprint", "unit",
                    "access_labels", "stale_after"]
RELATION_COLUMNS = ["scope", "owner", "seq", "type", "target", "weight", "evidence_ids", "unit"]
CONTEXT_COLUMNS = ["id", "scope", "parent", "label", "description", "metadata_seen", "embedding",
                   "embedding_model", "status", "created_at"]


@dataclass(frozen=True)
class Edge:
    """A relation whose two ends both exist, as the store keeps it for graph queries."""
    source: str
    target: str
    type: str
    weight: float
    unit: str


@dataclass(frozen=True)
class SaveRecord:
    """One committed save. A save that failed leaves no record, because it left nothing in the database."""
    kind: str               # "apply" or "drop"
    scope: str
    unit: str
    statements: int         # how many statements ran inside the one transaction
    seconds: float


class StoreError(Exception):
    """The store cannot do what was asked."""


class StoreLockedError(StoreError):
    """Another process has this database open. Only one process can have it open for writing."""


# A driver hazard, found by testing real_ladybug 0.15.3. A text parameter that is itself a well-formed list or map,
# such as '["a"]' or '{"v": [1, 2]}', is parsed instead of stored: '["a"]' comes back as '[a]', '{"v": [1, 2]}' as
# '{v: [1,2]}', and an empty list inside one fails the statement. It applies to plain values, to list elements and to
# values compared in WHERE. Our JSON columns and any title or word that happens to look like a list would be hit.
# Text that merely contains a list, or starts with any other character, is stored exactly. So one rule covers it: a
# string that starts with '[', '{' or the escape character '~' gets a '~' in front on the way in, and loses it on the
# way out. Every string goes through `_enc` and `_dec` by way of `_Connection`, so no query can forget it.
ESCAPE = "~"
_NEEDS_ESCAPE = ("[", "{", ESCAPE)


def _enc(value: Any) -> Any:
    if isinstance(value, str):
        return ESCAPE + value if value.startswith(_NEEDS_ESCAPE) else value
    if isinstance(value, (list, tuple)):
        return [_enc(v) for v in value]
    if isinstance(value, dict):
        return {k: _enc(v) for k, v in value.items()}
    return value


def _dec(value: Any) -> Any:
    if isinstance(value, str):
        return value[1:] if value.startswith(ESCAPE) else value
    if isinstance(value, list):
        return [_dec(v) for v in value]
    return value


def _rows(result) -> Iterator[list]:
    while result.has_next():
        yield [_dec(v) for v in result.get_next()]


class _Reads:
    """Everything that only READS the index. It needs one thing from the class that uses it: `_read_transaction()`, a
    context manager that gives a connection with `execute(query, params)` and rows from `has_next` / `get_next`.

    `LadybugStore` (an embedded database file) and `LadybugFlightStore` (a Ladybug server over Arrow Flight) both use
    this one copy, so what a row means, and how it becomes a `Concept`, cannot differ between them."""

    @staticmethod
    def _evidence_key(scope: str, evidence_id: str) -> str:
        return f"{scope}|{evidence_id}"

    @staticmethod
    def _load_concepts(conn, scope: str, ids: Iterable[str] | None = None) -> dict[str, Concept]:
        """The concepts of a scope, or only `ids`, with their evidence and relations put back in order."""
        wanted = None if ids is None else sorted(set(ids))
        if wanted == []:
            return {}
        where = "c.scope = $scope" + ("" if wanted is None else " AND c.id IN $ids")
        params = {"scope": scope, **({} if wanted is None else {"ids": wanted})}
        concepts: dict[str, dict] = {}
        for row in _rows(conn.execute(f"MATCH (c:Concept) WHERE {where} RETURN "
                                      + ", ".join(f"c.{col}" for col in CONCEPT_COLUMNS) + " ORDER BY c.id", params)):
            d = dict(zip(CONCEPT_COLUMNS, row))
            concepts[d["id"]] = {
                "id": d["id"], "scope": d["scope"], "path": d["path"], "type": d["type"], "context": d["context"],
                "title": d["title"], "description": d["description"], "resource": d["resource"], "body": d["body"],
                "generated": {"by": d["generated_by"], "at": d["generated_at"]}, "verified": json.loads(d["verified"]),
                "status": d["status"], "merged_into": d["merged_into"], "embedding": d["embedding"],
                "embedding_model": d["embedding_model"], "words": json.loads(d["words"]),
                "extra": json.loads(d["extra"]), "evidence": [], "relations": []}
        evidence_rows = conn.execute(
            f"MATCH (c:Concept)-[r:SUPPORTED_BY]->(e:Evidence) WHERE {where} RETURN c.id, r.seq, "
            + ", ".join(f"e.{col}" for col in EVIDENCE_COLUMNS) + " ORDER BY c.id, r.seq", params)
        for row in _rows(evidence_rows):
            e = dict(zip(EVIDENCE_COLUMNS, row[2:]))
            concepts[row[0]]["evidence"].append({
                "id": e["id"], "resource": e["resource"], "passage": e["passage"], "start": e["start"],
                "length": e["length"], "fingerprint": e["fingerprint"], "unit": e["unit"],
                "access_labels": e["access_labels"], "stale_after": e["stale_after"]})
        rel_where = "r.scope = $scope" + ("" if wanted is None else " AND r.owner IN $ids")
        for row in _rows(conn.execute(f"MATCH (r:Relation) WHERE {rel_where} RETURN "
                                      + ", ".join(f"r.{col}" for col in RELATION_COLUMNS) + " ORDER BY r.owner, r.seq", params)):
            r = dict(zip(RELATION_COLUMNS, row))
            if r["owner"] in concepts:
                concepts[r["owner"]]["relations"].append({
                    "type": r["type"], "target": r["target"], "weight": r["weight"],
                    "evidence_ids": r["evidence_ids"], "unit": r["unit"]})
        return {cid: Concept.model_validate(d) for cid, d in concepts.items()}

    def concepts_in(self, scope: str) -> list[Concept]:
        with self._read_transaction() as conn:
            return list(self._load_concepts(conn, scope).values())

    def known_types(self, scope: str) -> dict[str, str]:
        with self._read_transaction() as conn:
            return {cid: t for cid, t in _rows(conn.execute(
                "MATCH (c:Concept) WHERE c.scope = $scope RETURN c.id, c.type", {"scope": scope}))}

    def versions(self, scope: str) -> dict[str, DocVersion]:
        with self._read_transaction() as conn:
            return {unit: DocVersion(file=f, metadata=m, passages=p) for unit, f, m, p in _rows(conn.execute(
                "MATCH (v:Version) WHERE v.scope = $scope RETURN v.unit, v.file, v.metadata, v.passages",
                {"scope": scope}))}

    def pinned(self, scope: str, unit: str) -> list[ContextChoice]:
        with self._read_transaction() as conn:
            rows = _rows(conn.execute(
                "MATCH (p:Pin) WHERE p.scope = $scope AND p.unit = $unit RETURN p.passage, p.metadata_version, "
                "p.word, p.context, p.generated_by, p.generated_at ORDER BY p.key", {"scope": scope, "unit": unit}))
            return [ContextChoice(passage_fingerprint=passage, metadata_version=version, word=word, context=context,
                                  generated={"by": by, "at": at}) for passage, version, word, context, by, at in rows]

    def registry(self, scope: str) -> ContextRegistry:
        """A snapshot of the scope's context tree. `run_update` adds each new context to its own copy after a save."""
        with self._read_transaction() as conn:
            contexts = []
            for row in _rows(conn.execute("MATCH (x:Context) WHERE x.scope = $scope RETURN "
                                          + ", ".join(f"x.{c}" for c in CONTEXT_COLUMNS), {"scope": scope})):
                d = dict(zip(CONTEXT_COLUMNS, row))
                d["metadata_seen"] = json.loads(d["metadata_seen"])
                contexts.append(Context.model_validate(d))
        contexts.sort(key=lambda c: (c.created_at, c.id))            # creation order, so that it never depends on storage
        return ContextRegistry(scope, contexts)

    def check_edges(self, scope: str) -> list[str]:
        """What is wrong with the edges of a scope, as a list of sentences (empty when edges equal the rows)."""
        with self._read_transaction() as conn:
            rows = {key: (owner, target, kind, weight, unit) for key, owner, target, kind, weight, unit in _rows(conn.execute(
                "MATCH (r:Relation) WHERE r.scope = $scope RETURN r.key, r.owner, r.target, r.type, r.weight, r.unit",
                {"scope": scope}))}
            existing = {cid for (cid,) in _rows(conn.execute("MATCH (c:Concept) WHERE c.scope = $scope RETURN c.id", {"scope": scope}))}
            edges = list(_rows(conn.execute(
                "MATCH (a:Concept)-[e:RELATES]->(b:Concept) WHERE a.scope = $scope RETURN e.rid, a.id, b.id, e.type, e.weight, e.unit",
                {"scope": scope})))
        expected = {key: row for key, row in rows.items() if row[0] in existing and row[1] in existing}
        problems, seen = [], set()
        for rid, source, target, kind, weight, unit in edges:
            if rid in seen:
                problems.append(f"relation {rid} has more than one edge")
            seen.add(rid)
            if rid not in rows:
                problems.append(f"edge {source} -> {target} ({kind}) has no relation row")
            elif rid not in expected:
                problems.append(f"edge {source} -> {target} ({kind}) points at a concept that does not exist")
            elif expected[rid] != (source, target, kind, weight, unit):
                problems.append(f"edge of relation {rid} differs from its row")
        problems += [f"relation {rid} ({row[0]} -> {row[1]}, {row[2]}) has both ends but no edge" for rid, row in sorted(expected.items()) if rid not in seen]
        return problems

    def related(self, scope: str, ids: Iterable[str], *, types: Iterable[str] | None = None,
                direction: str = "both") -> list[Edge]:
        """The edges that touch `ids`: leaving them (`out`), arriving at them (`in`), or either. Newest rules of the
        design: only relations whose target exists are here, so every edge returned leads somewhere. Heaviest first."""
        if direction not in ("out", "in", "both"):
            raise ValueError("direction must be 'out', 'in' or 'both'")
        wanted = sorted(set(ids))
        if not wanted:
            return []
        kinds = "" if types is None else " AND e.type IN $types"
        params: dict[str, Any] = {"scope": scope, "ids": wanted, **({} if types is None else {"types": sorted(set(types))})}
        found: set[Edge] = set()
        with self._read_transaction() as conn:
            for side, other in (("out", "a"), ("in", "b")):
                if direction in (side, "both"):
                    result = conn.execute(f"MATCH (a:Concept)-[e:RELATES]->(b:Concept) WHERE a.scope = $scope AND "
                                          f"{other}.id IN $ids{kinds} RETURN a.id, b.id, e.type, e.weight, e.unit", params)
                    found |= {Edge(*row) for row in _rows(result)}
        return sorted(found, key=lambda e: (-e.weight, e.source, e.target, e.type, e.unit))
