"""A GraphStore on LadybugDB, an embedded graph database (docs/DATASTURCTURE.md section 7).

What makes a save safe. Ladybug wraps every statement in its own transaction unless you open one yourself. A save is
many statements, so without a transaction a crash or an error halfway leaves a half-written index, and the document
version marker can end up ahead of the content. The next update then trusts the marker and never repairs it. Here
every save runs inside ONE explicit transaction (`BEGIN TRANSACTION` ... `COMMIT`), the version marker included, and
nothing else in this file is allowed to write. These facts were measured on real_ladybug 0.15.3, not assumed:

  * a failed statement aborts the transaction by itself, and a later ROLLBACK then says "No active transaction";
    so the code never carries on after an error (the next statements would each commit alone);
  * killing the process before COMMIT leaves nothing; after COMMIT everything is there;
  * only one write transaction runs at a time, and a second one is refused at once instead of waiting, so a lock
    in this class makes writers take turns;
  * readers are not blocked and see the state from before an uncommitted write;
  * one process owns a database file (read-write), or many open it read-only, never both.

The rules of what a save does are not written again here. `core.merge.apply_contribution` is the one place that
holds them, and this store runs it on the concepts a contribution touches, so both stores behave alike by
construction. tests/test_store_contract.py checks that.

Layout. Concepts, evidence, contexts, relations, pinned choices and document versions are node tables. A concept
points at its evidence through SUPPORTED_BY edges (with a `seq` that keeps their order), so two concepts that cite the
same quote share one Evidence node. Dates are stored as ISO text so that the time zone survives. Vectors are DOUBLE
lists, so they come back exactly.

Relations, rows first. A relation is a row in `Relation`, and the rows are the source of truth: a relation may name a
concept that does not exist yet, it belongs to the unit that contributed it, and the merge rules remove it when its
evidence goes. A graph edge needs both ends, so `RELATES` edges are a DERIVED copy: one edge for each relation row whose
target concept exists. Measured on real_ladybug 0.15.3 (see docs/DATASTURCTURE.md): creating an edge to a missing node
silently creates nothing, and `DETACH DELETE` of a concept also deletes the edges that point at it. So after any change
to a concept `_refresh_edges` rebuilds the edges around it from the rows, in the same transaction, and a concept that
appears later picks up the relations that were waiting for it. `check_edges` says whether edges equal rows, and
`rebuild_edges` repairs them from the rows at any time, so the edges can never be the only copy of a fact.

-> Note: Already refractor to ladybug later version
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import ladybug as lb

from ladygraph.core.model import Contribution
from ladygraph.core.query import Hit, Query
from ladygraph.stores.plan import Plan, _Plans  # noqa: F401
from ladygraph.stores.reads import (ESCAPE, SCHEMA, SCHEMA_VERSION, Edge, SaveRecord, StoreError, StoreLockedError, _dec, _enc, _rows)  # noqa: F401  (re-exported)


class _Connection:
    """A Ladybug connection that applies the escape rule to every parameter it is given."""

    def __init__(self, conn):
        self._conn = conn

    def execute(self, query: str, params: dict[str, Any] | None = None):
        return self._conn.execute(query, _enc(params) if params else {})

    def close(self) -> None:
        self._conn.close()


class _Writer:
    """The only way to write. It exists inside a transaction and nowhere else, and it counts statements so that a
    test can make statement N fail."""

    def __init__(self, conn, hook: Callable[[int, str], None] | None):
        self.conn, self._hook, self.statements = conn, hook, 0

    def run(self, query: str, params: dict[str, Any] | None = None) -> None:
        self.statements += 1
        if self._hook is not None:
            self._hook(self.statements, query)
        self.conn.execute(query, params or {})

    def read(self, query: str, params: dict[str, Any] | None = None) -> list[list]:
        return list(_rows(self.conn.execute(query, params or {})))


class LadybugStore(_Plans):
    """A GraphStore on LadybugDB. `path=None` keeps everything in memory. Search and export are not part of it yet.

    `read_only=True` opens an existing index file for reading only. Many processes can read the same file at once (a
    search and a benchmark together), the file is never changed, and a save or drop raises `StoreError`. It is the
    way to reuse a prior build. A file that needs upgrading (an older schema) must be opened once without it."""

    def __init__(self, path: str | Path | None = None, *, read_only: bool = False):
        self.path = None if path is None else str(path)
        self.read_only = read_only
        if read_only and path is None:
            raise ValueError("an in-memory store cannot be read-only")
        if read_only and not Path(self.path).is_file():
            raise StoreError(f"no index file at {self.path}")
        try:
            self._db = lb.Database() if path is None else lb.Database(self.path, read_only=read_only)
        except RuntimeError as exc:
            if "lock" in str(exc).lower():
                raise StoreLockedError(f"another process has {self.path} open ({exc})") from exc
            if "different version" in str(exc):
                raise StoreError(f"{self.path} was written by a different Ladybug engine than this one ({exc}). Serve it with "
                                 "ladybug-flight-server and open it by its grpc:// address instead.") from exc
            raise
        self._write_lock = threading.Lock()
        self._closed = False
        self._before_statement: Callable[[int, str], None] | None = None     # a seam for tests: fail at statement N
        self.last_save_statements = 0
        self.saves: list[SaveRecord] = []                            # what was committed since this store was opened
        self._check_schema() if read_only else self._init_schema()

    # ------------------------------------------------------------------------------------------ lifecycle
    def close(self) -> None:
        with self._write_lock:
            if not self._closed:
                self._db.close()
                self._closed = True

    def __enter__(self) -> "LadybugStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _check_schema(self) -> None:
        """A read-only open cannot create or upgrade anything, so it only checks that this is an index of this version."""
        try:
            with self._read_transaction() as conn:
                found = list(_rows(conn.execute("MATCH (m:Meta {key: 'schema_version'}) RETURN m.value")))
        except RuntimeError as exc:
            self._db.close()
            raise StoreError(f"{self.path} is not a LadyGraph index ({exc})") from exc
        if not found or found[0][0] != SCHEMA_VERSION:
            self._db.close()
            raise StoreError(f"{self.path} has schema version {found[0][0] if found else 'none'}, this code reads "
                             f"{SCHEMA_VERSION}. Open it once without read_only to upgrade it.")

    def _init_schema(self) -> None:
        """Create what is missing and upgrade an older database. All of it is one transaction: either the database
        is at the current version, or it is exactly as it was."""
        with self._write_transaction() as w:
            for statement in SCHEMA:
                w.run(statement)
            w.run("MERGE (m:Meta {key: 'schema_version'}) ON CREATE SET m.value = $v", {"v": SCHEMA_VERSION})
            found = w.read("MATCH (m:Meta {key: 'schema_version'}) RETURN m.value")[0][0]
            if found == "1":                                      # no edges yet: build them from the relation rows
                for (scope,) in w.read("MATCH (r:Relation) RETURN DISTINCT r.scope"):
                    self._rebuild_edges(w, scope)
                w.run("MATCH (m:Meta {key: 'schema_version'}) SET m.value = $v", {"v": SCHEMA_VERSION})
            elif found != SCHEMA_VERSION:
                raise StoreError(f"the database has schema version {found}, this code writes {SCHEMA_VERSION}")

    # --------------------------------------------------------------------------------------- transactions
    @contextmanager
    def _write_transaction(self):
        """One write transaction, one writer at a time. Commits on success. On any error it rolls back, closes the
        connection, and re-raises: it never carries on, because after an error the database has already aborted the
        transaction and any further statement would commit by itself."""
        if self._closed:
            raise StoreError("the store is closed")
        if self.read_only:
            raise StoreError(f"{self.path} was opened read-only")
        with self._write_lock:
            conn = _Connection(lb.Connection(self._db))
            writer = _Writer(conn, self._before_statement)
            try:
                conn.execute("BEGIN TRANSACTION")
                yield writer
                conn.execute("COMMIT")
                self.last_save_statements = writer.statements
            except BaseException:
                try:
                    conn.execute("ROLLBACK")
                except Exception:                         # "No active transaction": the database already aborted it
                    pass
                raise
            finally:
                conn.close()

    @contextmanager
    def _read_transaction(self):
        """A read-only transaction, so several queries see one consistent state and never block a writer."""
        if self._closed:
            raise StoreError("the store is closed")
        conn = _Connection(lb.Connection(self._db))
        try:
            conn.execute("BEGIN TRANSACTION READ ONLY")
            yield conn
            conn.execute("COMMIT")
        finally:
            conn.close()

    # ------------------------------------------------------------------------------------------ writing
    def apply(self, contribution: Contribution) -> None:
        c = contribution
        for ctx in c.contexts:                                        # refuse before opening any transaction
            if ctx.scope != c.scope:
                raise ValueError(f"context {ctx.id} is in scope {ctx.scope}, not {c.scope}")
        started = time.perf_counter()
        with self._write_transaction() as w:
            for query, params in self.plan_apply(w.conn, c).steps:      # plan (reads only), then run exactly that list
                w.run(query, params)
        self.saves.append(SaveRecord("apply", c.scope, c.unit, self.last_save_statements, time.perf_counter() - started))

    def drop_unit(self, scope: str, unit: str) -> None:
        started = time.perf_counter()
        with self._write_transaction() as w:
            for query, params in self.plan_drop(w.conn, scope, unit).steps:
                w.run(query, params)
        self.saves.append(SaveRecord("drop", scope, unit, self.last_save_statements, time.perf_counter() - started))

    # --------------------------------------------------------------------------- edges, derived from the rows
    @staticmethod
    def _create_edges(w: _Writer, scope: str, rows: list[list]) -> None:
        """One edge for each relation row whose two ends exist in this scope. A row whose target is missing makes no
        edge (the database would accept the statement and create nothing, silently), so it is skipped here."""
        endpoints = sorted({end for _, owner, target, *_ in rows for end in (owner, target)})
        existing = {cid for (cid,) in w.read("MATCH (c:Concept) WHERE c.scope = $scope AND c.id IN $ids RETURN c.id",
                                             {"scope": scope, "ids": endpoints})} if endpoints else set()
        for key, owner, target, kind, weight, unit in rows:
            if owner in existing and target in existing:
                w.run("MATCH (a:Concept {id: $owner}), (b:Concept {id: $target}) "
                      "CREATE (a)-[:RELATES {type: $type, weight: $weight, unit: $unit, rid: $rid}]->(b)",
                      {"owner": owner, "target": target, "type": kind, "weight": weight, "unit": unit, "rid": key})

    def _rebuild_edges(self, w: _Writer, scope: str) -> None:
        w.run("MATCH (a:Concept)-[e:RELATES]->(b:Concept) WHERE a.scope = $scope DELETE e", {"scope": scope})
        rows = w.read("MATCH (r:Relation) WHERE r.scope = $scope RETURN r.key, r.owner, r.target, r.type, r.weight, "
                      "r.unit ORDER BY r.key", {"scope": scope})
        self._create_edges(w, scope, rows)

    def rebuild_edges(self, scope: str) -> None:
        """Throw the edges of a scope away and make them again from the relation rows. Always safe."""
        with self._write_transaction() as w:
            self._rebuild_edges(w, scope)

    # ------------------------------------------------------------------------------------- not built yet
    def search(self, q: Query) -> list[Hit]:
        raise NotImplementedError("LadybugStore has no search of its own yet; use retrieval.Searcher(store, ...)")

    def export(self, scope: str, path: Path) -> None:
        raise NotImplementedError("LadybugStore has no export yet")
