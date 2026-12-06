"""A store over a Ladybug Flight server: search an index, and (when asked) save into it, from another machine.

    store = LadybugFlightStore("grpc://index-host:50051")                      # read-only, the default
    store = LadybugFlightStore("grpc://index-host:50051", read_only=False,     # may save: update an index remotely
                               headers={"authorization": "Bearer <write token>"})
    Searcher(store, decider, embedder, ...).search(...)           run_update(scope, source, extractor, store, ...)

The server is our build of `ladybug-flight-server` (github.com/LadybugDB/ladybug-adbc-rs plus the `transaction` action in
ladygraph.rs). READING sends plain Cypher text and gets Arrow tables back. This class reads exactly what `LadybugStore`
reads, with the SAME code (`_Reads`), so a row means the same thing in both (tests/test_ladybug_flight.py checks that).

WRITING does not send Cypher one statement at a time. Tests on the stock server showed why that cannot work: a request
gets its own connection (no transaction spans requests), a write ran 2 or 3 times, it cannot bind parameters, and a
failed transaction answered "ok". So a save is PLANNED here (stores/plan.py: only reads, ending in the exact list of
statements and their parameters) and the list is sent as ONE `transaction` action. The server runs it once, atomically,
with bound parameters, and answers with a real error if anything fails. The plan carries the index revision it was made
against, and the server refuses it if another writer has saved since; this store then plans again from the new state
(a few times). `LadybugStore` runs the same plan in its own transaction, so both stores do exactly the same thing.

Reading with parameters, because plain queries cannot bind them. Every `$name` in a read query is replaced by a literal,
in one pass over the query text (so a value that itself contains `$name` is never replaced again). Strings are written
inside single quotes with `\\` and `\\'` escaped: measured on the server, that round-trips quotes, backslashes, newlines,
comment markers, unicode and an injection attempt exactly, and the doubled-quote form `''` does not work. Control
characters are refused. A `$name` with no value is an error here, because the server would run the query and silently
find nothing. Values pass through the same `~` escape rule that `LadybugStore` applies on the way in, so they match the
stored text. Only plain MATCH queries ever leave as plain queries (`assert_read_only`).

Login. Run the server with `--read-token` and `--write-token` and pass the matching token in `headers`; use
`tls_root_certs` for `grpc+tls://` addresses (put a TLS proxy in front of the server). The server refuses to listen
on a non-loopback address with no token at all.
"""
from __future__ import annotations

import json
import math
import random
import re
import time
from contextlib import contextmanager
from typing import Any

import pyarrow as pa
import pyarrow.flight as flight

from ladygraph.core.query import Hit, Query
from ladygraph.stores.plan import REVISION_QUERY, _Plans
from ladygraph.stores.reads import SCHEMA, SCHEMA_VERSION, SaveRecord, StoreError, _enc, _rows

_PARAMETER = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_QUOTED = re.compile(r"'(?:[^'\\]|\\.)*'", re.DOTALL)                 # a single-quoted string, with \\ and \' inside it
_NOT_A_READ = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|ALTER|COPY|LOAD|INSTALL|UNINSTALL|CALL|ATTACH|DETACH|EXPORT|IMPORT|"
    r"BEGIN|COMMIT|ROLLBACK|CHECKPOINT|FOREACH)\b|[;`\"]|//|/\*", re.IGNORECASE)
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")          # every control character except tab, newline, return


def literal(value: Any) -> str:
    """A Cypher literal for a Python value, safe to put inside a query."""
    if value is None:
        return "null"
    if isinstance(value, bool):                                      # before int: True is an int in Python
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise StoreError(f"cannot write {value} into a query")
        return repr(value)
    if isinstance(value, str):
        if _CONTROL.search(value):
            raise StoreError("a control character cannot be written into a query")
        return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(literal(v) for v in value) + "]"
    raise StoreError(f"cannot write a {type(value).__name__} into a query")


def assert_read_only(text: str) -> None:
    """Refuse anything but a plain read. A prefix check is not enough: `MATCH (n) DETACH DELETE n` starts with MATCH.
    So the quoted values are cut out first (a title may well contain the word DELETE), and what is left must start
    with MATCH, hold no write or admin keyword, no `;` that could begin a second statement, and no comment."""
    bare = _QUOTED.sub("''", text)
    if not bare.lstrip().upper().startswith("MATCH") or _NOT_A_READ.search(bare):
        raise StoreError(f"a read-only store sends only plain MATCH ... RETURN queries, not: {bare[:70]!r}")


def fill(query: str, params: dict[str, Any] | None) -> str:
    """The query with every `$name` replaced by its literal. One pass, so inserted text is never scanned again."""
    values = {k: literal(v) for k, v in _enc(params or {}).items()}

    def replace(match: re.Match) -> str:
        name = match.group(1)
        if name not in values:
            raise StoreError(f"parameter ${name} has no value (the server would silently find nothing)")
        return values[name]

    return _PARAMETER.sub(replace, query)


# A server fact, measured on ladybug-flight-server 0.22.3: its Arrow export returns a NULL string as '' (the column has
# no nulls at all, even for `RETURN null`), and a NULL list as []. The data really holds NULL: `IS NULL` matches and
# `= ''` does not. Embedded, our store gets None back. These are the columns our models let be empty, and an empty
# value is never valid for any of them (an address, an id, a date, a vector), so '' and [] are put back to None.
# The columns are matched by the name of the returned property (`c.resource` is `resource`).
_NULLABLE_COLUMNS = {"resource", "merged_into", "stale_after", "parent", "embedding"}


class _FlightResult:
    """Arrow rows with the `has_next` / `get_next` the shared read code expects."""

    def __init__(self, table: pa.Table):
        columns = [column.to_pylist() for column in table.columns]
        for i, name in enumerate(table.column_names):
            if name.rsplit(".", 1)[-1] in _NULLABLE_COLUMNS:
                columns[i] = [None if value == "" or value == [] else value for value in columns[i]]
        self._rows = list(zip(*columns)) if columns else []
        self._next = 0

    def has_next(self) -> bool:
        return self._next < len(self._rows)

    def get_next(self) -> list:
        row = list(self._rows[self._next])
        self._next += 1
        return row


class _FlightConnection:
    def __init__(self, client: flight.FlightClient, options: flight.FlightCallOptions):
        self._client, self._options = client, options

    def execute(self, query: str, params: dict[str, Any] | None = None) -> _FlightResult:
        text = fill(query, params)
        assert_read_only(text)                                        # only reads go out from this class
        try:
            info = self._client.get_flight_info(flight.FlightDescriptor.for_command(text.encode("utf-8")), self._options)
            table = self._client.do_get(info.endpoints[0].ticket, self._options).read_all()
        except (flight.FlightError, pa.ArrowException) as exc:
            raise StoreError(f"the Ladybug server refused or failed a query: {exc}") from exc
        return _FlightResult(table)


class _Conflict(Exception):
    """The server refused a plan because another writer saved since it was made."""


def _typed(name: str, value: Any) -> Any:
    """A parameter as JSON for the `transaction` action. NULL and empty lists carry no type in JSON, so the few columns
    that can be empty are named: `embedding` is DOUBLE[], every other NULL is a STRING."""
    value = _enc(value)                                              # the same escape the embedded store writes with
    if value is None:
        return {"$null": "DOUBLE[]" if name == "embedding" else "STRING"}
    if isinstance(value, float) and not math.isfinite(value):
        raise StoreError(f"cannot save {value} in {name}")
    if isinstance(value, list):
        if not value and name == "embedding":
            return {"$list": "DOUBLE", "values": []}
        if any(isinstance(v, float) and not math.isfinite(v) for v in value):
            raise StoreError(f"cannot save a NaN or infinite number in {name}")
    return value


def transaction_body(steps: list, check: dict | None) -> bytes:
    """The JSON the server's `transaction` action takes: the optional revision check, then every step with its parameters."""
    document: dict[str, Any] = {"statements": [{"query": query, "params": {k: _typed(k, v) for k, v in params.items()}}
                                                for query, params in steps]}
    if check is not None:
        document["check"] = check
    return json.dumps(document, ensure_ascii=False, allow_nan=False).encode("utf-8")


class LadybugFlightStore(_Plans):
    """The `ConceptSource` and a `GraphStore`, on a Ladybug Flight server. Read-only unless `read_only=False`."""

    def __init__(self, uri: str, *, read_only: bool = True, headers: dict[str, str] | None = None,
                 tls_root_certs: bytes | None = None, timeout_s: float = 30.0, write_timeout_s: float = 300.0,
                 attempts: int = 6):
        self.uri = uri
        self.read_only = read_only
        self.attempts = attempts
        self.saves: list[SaveRecord] = []
        extra = {} if tls_root_certs is None else {"tls_root_certs": tls_root_certs}
        self._client = flight.FlightClient(uri, **extra)
        header_list = [(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()]
        self._options = flight.FlightCallOptions(timeout=timeout_s, headers=header_list)
        self._write_options = flight.FlightCallOptions(timeout=max(timeout_s, write_timeout_s), headers=header_list)
        self._closed = False
        self._check_server()

    def _read_version(self) -> list[list]:
        with self._read_transaction() as conn:
            return list(_rows(conn.execute("MATCH (m:Meta {key: 'schema_version'}) RETURN m.value")))

    def _check_server(self) -> None:
        """Fail now, with a clear message, if the server is not reachable or does not hold a LadyGraph index. A store
        that may write creates the schema on a server that has none yet (an empty database)."""
        try:
            try:
                rows = self._read_version()
            except StoreError as exc:
                if self.read_only or "does not exist" not in str(exc):
                    raise
                rows = []                                             # no Meta table at all: an empty database
            if not rows and not self.read_only:
                self._create_schema()
                rows = self._read_version()
        except StoreError as exc:
            raise StoreError(f"cannot read an index at {self.uri}: {exc}") from exc
        except (flight.FlightUnavailableError, flight.FlightTimedOutError) as exc:
            raise StoreError(f"cannot reach the Ladybug server at {self.uri}: {exc}") from exc
        if not rows:
            raise StoreError(f"the server at {self.uri} has no LadyGraph index (no schema version)")
        if rows[0][0] != SCHEMA_VERSION:
            raise StoreError(f"the index at {self.uri} has schema version {rows[0][0]}, this code reads {SCHEMA_VERSION}; "
                             "rebuild or republish it")

    def _create_schema(self) -> None:
        """Create the tables on an empty server. Every statement is IF NOT EXISTS or MERGE, so two stores starting at
        the same time cannot disagree. No revision check: there is nothing to protect yet."""
        steps = [(statement, {}) for statement in SCHEMA]
        steps.append(("MERGE (m:Meta {key: 'schema_version'}) ON CREATE SET m.value = $v", {"v": SCHEMA_VERSION}))
        self._send(steps, check=None)

    @contextmanager
    def _read_transaction(self):
        """No transaction: each request stands alone. That is safe because a published index is never written."""
        if self._closed:
            raise StoreError("the store is closed")
        yield _FlightConnection(self._client, self._options)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._client.close()

    def __enter__(self) -> "LadybugFlightStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------------------------------------ writing
    def _send(self, steps, check: dict | None) -> int:
        """Run `steps` as one atomic transaction on the server. `check` is the revision condition, or None."""
        return self._run_transaction(transaction_body(steps, check))

    def _run_transaction(self, body: bytes) -> int:
        try:
            results = list(self._client.do_action(flight.Action("transaction", body), self._write_options))
        except flight.FlightUnavailableError as exc:
            raise StoreError(f"cannot reach the Ladybug server at {self.uri}; the save may or may not have happened: {exc}") from exc
        except flight.FlightTimedOutError as exc:
            raise StoreError(f"the save timed out; it may or may not have happened. Read the index before trying again: {exc}") from exc
        except flight.FlightUnauthenticatedError as exc:
            raise StoreError(f"the server did not accept the login (check the token in `headers`): {exc}") from exc
        except flight.FlightUnauthorizedError as exc:
            raise StoreError(f"this token may not write to the server: {exc}") from exc
        except (flight.FlightError, pa.ArrowException) as exc:       # pyarrow reports some gRPC codes (invalid argument,
            if "check failed" in str(exc):                           # failed precondition) as ArrowInvalid, not a FlightError
                raise _Conflict(str(exc)) from exc
            raise StoreError(f"the server did not save, and changed nothing: {exc}") from exc
        return int(json.loads(results[0].body.to_pybytes())["statements"]) if results else 0

    def _require_writable(self) -> None:
        if self._closed:
            raise StoreError("the store is closed")
        if self.read_only:
            raise StoreError("this store was opened read-only. Open it with read_only=False (and a write token) to save, "
                             "or build the index with LadybugStore and publish the file.")

    def _save(self, plan_it, kind: str, scope: str, unit: str) -> None:
        """Plan against what the server holds now, send, and plan again if another writer got in first."""
        started = time.perf_counter()
        for attempt in range(self.attempts):
            with self._read_transaction() as conn:
                plan = plan_it(conn)
            try:
                self._send(plan.steps, {"query": REVISION_QUERY, "params": {}, "equals": plan.revision})
            except _Conflict:
                time.sleep(random.uniform(0.02, 0.05 * 2 ** attempt))   # another writer saved first: back off, then re-plan
                continue
            self.saves.append(SaveRecord(kind, scope, unit, len(plan.steps), time.perf_counter() - started))
            return
        raise StoreError(f"the index at {self.uri} kept changing under this save ({self.attempts} attempts); nothing was written")

    def apply(self, contribution) -> None:
        self._require_writable()
        for ctx in contribution.contexts:                            # the same refusal as the embedded store, before any request
            if ctx.scope != contribution.scope:
                raise ValueError(f"context {ctx.id} is in scope {ctx.scope}, not {contribution.scope}")
        self._save(lambda conn: self.plan_apply(conn, contribution), "apply", contribution.scope, contribution.unit)

    def drop_unit(self, scope: str, unit: str) -> None:
        self._require_writable()
        self._save(lambda conn: self.plan_drop(conn, scope, unit), "drop", scope, unit)

    def search(self, q: Query) -> list[Hit]:
        raise NotImplementedError("use retrieval.Searcher(store, ...)")

    def export(self, scope: str, path) -> None:
        raise NotImplementedError("LadybugFlightStore has no export")
