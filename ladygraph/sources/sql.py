"""SQL source: builds Documents from database rows (INTERFACE §7).

`SqlSourceConfig` is one `kind: sql` entry of ladygraph.yaml. `SqlSource`
implements the `Source` protocol (core/pipeline.py) from it. The database is
reached through an `Executor`, so tests can swap in an in-memory one.
"""
import json
import os
from datetime import date, datetime
from typing import Any, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from sqlalchemy import create_engine, text

from ladygraph.core.model import DocVersion, Document, Passage, Shape
from ladygraph.core.normalize import fingerprint, passage_fingerprint
from ladygraph.core.validity import DEFAULT_TZ, Period, local_midnight, validity_period
from ladygraph.core.validity import next_boundary as _next_boundary

PUBLISHED_UNKNOWN = datetime(1970, 1, 1, tzinfo=DEFAULT_TZ)   # no publish date is read yet


# ---------- config ----------

class ConnectionConfig(BaseModel):
    dsn: str                              # a URL, or `env:VAR_NAME`


class TableConfig(BaseModel):
    connection: str
    key: str | list[str] | None = None
    columns: list[str]


class Relationship(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    from_: str = Field(alias="from")      # "documents.document_id"
    to: str                               # "rag_chunks.document_id"
    cardinality: Literal["1:1", "1:N", "N:M"]
    pick: Literal["latest"] | None = None
    order_by: str | None = None


class QueryConfig(BaseModel):
    sql: str
    connection: str | None = None         # default: the first declared connection


class Queries(BaseModel):
    manifest: QueryConfig                 # :scope -> unit, version, metadata and date columns
    document: QueryConfig                 # :unit  -> the same columns, for one unit
    passages: QueryConfig | None = None   # :unit  -> chunk rows; absent = the whole document is one passage
    passages_digest: QueryConfig | None = None   # :scope -> unit, digest; keeps `manifest` from reading chunk text
    replacements: QueryConfig | None = None      # :scope -> unit, effective_date of replacing documents
    get_scope : QueryConfig | None = None
    @field_validator("*", mode="before")
    @classmethod
    def _plain_string(cls, value: Any) -> Any:
        return {"sql": value} if isinstance(value, str) else value


class PassageMap(BaseModel):
    text: str
    anchor: str | None = None
    section: str | None = None


class VersionMap(BaseModel):
    file: list[str]                       # columns -> DocVersion.file
    metadata: list[str] = []              # columns hashed into DocVersion.metadata


class DocumentMap(BaseModel):
    title: str
    metadata: dict[str, str] = {}         # free keys: {topics: tags, ...}
    access_labels: list[str] = []
    valid_from: str | None = None
    valid_until: str | None = None
    version: VersionMap
    passage: PassageMap


class SqlSourceConfig(BaseModel):
    kind: Literal["sql"] = "sql"
    name: str
    scheme: str                           # passage addresses: <scheme>://<scope>/<unit>#<anchor>
    document_scheme: str | None = None    # document address; default: `scheme`
    shape: Shape
    connections: dict[str, ConnectionConfig]
    tables: dict[str, TableConfig]
    relationships: list[Relationship] = []
    queries: Queries
    map: DocumentMap
    serves_from: str | None = None        # skills only

    @model_validator(mode="after")
    def _connections_exist(self) -> "SqlSourceConfig":
        used = {t.connection for t in self.tables.values()}
        for q in self.queries.model_dump(exclude_none=True).values():
            if q.get("connection"):
                used.add(q["connection"])
        unknown = used - self.connections.keys()
        if unknown:
            raise ValueError(f"unknown connection(s): {sorted(unknown)}")
        return self


# ---------- executor (the strategy for reaching a database) ----------

class Executor(Protocol):
    def run(self, connection: str, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]: ...


class SqlAlchemyExecutor:
    def __init__(self, connections: dict[str, ConnectionConfig]):
        self._connections = connections
        self._engines: dict[str, Any] = {}

    def _engine(self, name: str):
        if name not in self._engines:
            dsn = self._connections[name].dsn
            if dsn.startswith("env:"):
                dsn = os.environ.get(dsn[4:], "")
                if not dsn:
                    raise RuntimeError(f"environment variable {self._connections[name].dsn[4:]} is not set")
            self._engines[name] = create_engine(dsn)
        return self._engines[name]

    def run(self, connection: str, sql: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        with self._engine(connection).connect() as conn:
            return [dict(row._mapping) for row in conn.execute(text(sql), params)]


# ---------- helpers ----------

def _as_date(value: Any) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    items = value if isinstance(value, (list, tuple)) else [value]
    return [str(v) for v in items if v is not None]


# ---------- the source ----------

class SqlSource:
    def __init__(self, config: SqlSourceConfig, executor: Executor | None = None):
        self.config = config
        self.scheme = config.scheme       # a different scheme per database
        self.shape = config.shape
        self._executor = executor or SqlAlchemyExecutor(config.connections)

    # --- Source protocol ---

    def manifest(self, scope: str, now: datetime) -> dict[str, DocVersion]:
        """Valid units and their versions. Reads no chunk text when `passages_digest` is configured."""
        replacements = self._replacements(scope)
        digests = self._digests(scope)
        versions = {}
        for row in self._run("manifest", scope=scope):
            unit = str(row["unit"])
            if self._period(row, replacements.get(unit, [])).contains(now):
                versions[unit] = self._version(row, self._passages_part(scope, unit, row, digests))
        return versions

    def read(self, scope: str, unit: str) -> Document:
        rows = self._run("document", scope=scope, unit=unit)
        if not rows:
            raise KeyError(f"{self.config.name}: no document {unit!r} in scope {scope!r}")
        row = rows[0]
        passages = self._passages(scope, unit, row)
        digests = self._digests(scope)
        period = self._period(row, self._replacements(scope).get(unit, []))
        m = self.config.map
        labels = [label for col in m.access_labels for label in _as_list(row.get(col))]
        effective = _as_date(row.get(m.valid_from)) if m.valid_from else None
        return Document(
            address=f"{self.config.document_scheme or self.scheme}://{scope}/{unit}",
            scope=scope,
            unit=unit,
            shape=self.shape,
            version=self._version(row, self._passages_part(scope, unit, row, digests, passages)),
            title=str(row[m.title]),
            passages=passages,
            metadata={key: row.get(col) for key, col in m.metadata.items()},
            access_labels=labels,
            valid_from=local_midnight(effective) if effective else None,
            valid_until=period.end,
        )

    def next_boundary(self, scope: str, now: datetime) -> datetime | None:
        replacements = self._replacements(scope)
        rows = self._run("manifest", scope=scope)
        return _next_boundary([self._period(r, replacements.get(str(r["unit"]), [])) for r in rows], now)

    # --- queries ---

    def _run(self, name: str, **params: Any) -> list[dict[str, Any]]:
        query: QueryConfig = getattr(self.config.queries, name)
        connection = query.connection or next(iter(self.config.connections))
        return self._executor.run(connection, query.sql, params)

    def _replacements(self, scope: str) -> dict[str, list[date]]:
        if self.config.queries.replacements is None:
            return {}
        found: dict[str, list[date]] = {}
        for row in self._run("replacements", scope=scope):
            effective = _as_date(row["effective_date"])
            if effective:
                found.setdefault(str(row["unit"]), []).append(effective)
        return found

    def _digests(self, scope: str) -> dict[str, str] | None:
        if self.config.queries.passages_digest is None:
            return None
        return {str(r["unit"]): str(r["digest"]) for r in self._run("passages_digest", scope=scope)}

    def _passages(self, scope: str, unit: str, document_row: dict[str, Any]) -> list[Passage]:
        pm = self.config.map.passage
        if self.config.queries.passages is None:          # the whole document is one passage
            rows = [document_row]
        else:
            rows = self._run("passages", scope=scope, unit=unit)
        passages = []
        for row in rows:
            raw = str(row[pm.text])
            anchor = row.get(pm.anchor) if pm.anchor else None
            passages.append(Passage(
                address=f"{self.scheme}://{scope}/{unit}" + (f"#{anchor}" if anchor else ""),
                text=raw,
                fingerprint=passage_fingerprint(raw),
                section=str(row.get(pm.section) or "") if pm.section else "",
            ))
        return passages

    # --- version and validity ---

    def _period(self, row: dict[str, Any], replaced_on: list[date]) -> Period:
        m = self.config.map
        return validity_period(
            published_at=PUBLISHED_UNKNOWN,
            effective=_as_date(row.get(m.valid_from)) if m.valid_from else None,
            expiry=_as_date(row.get(m.valid_until)) if m.valid_until else None,
            replacement_effective=replaced_on,
        )

    def _file_part(self, row: dict[str, Any]) -> str:
        return "|".join(str(row[c]) for c in self.config.map.version.file)

    def _passages_part(self, scope: str, unit: str, row: dict[str, Any],
                       digests: dict[str, str] | None, passages: list[Passage] | None = None) -> str:
        """The same value from `manifest` and `read`, or every update would see a change."""
        if digests is not None:
            return fingerprint(digests.get(unit, ""))
        if self.config.queries.passages is not None:
            passages = passages if passages is not None else self._passages(scope, unit, row)
            return DocVersion.of_passages([p.fingerprint for p in passages])
        return fingerprint(self._file_part(row))          # one passage: it changes with the file

    def _version(self, row: dict[str, Any], passages_part: str) -> DocVersion:
        columns = self.config.map.version.metadata
        metadata = json.dumps({c: row.get(c) for c in columns}, sort_keys=True,
                              default=str, ensure_ascii=False)
        return DocVersion(file=self._file_part(row), metadata=fingerprint(metadata), passages=passages_part)
