"""The read-only store over a Ladybug Flight server.

Part 1 needs no server: how values are written into a query (the server cannot bind parameters), how NULL is put back,
and that nothing but a read can go out. Part 2 starts the real `ladybug-flight-server` and checks the one thing that
matters: for the same index, `LadybugFlightStore` gives exactly the answers `LadybugStore` gives. It is skipped when the
server binary is not found. Point `LADYBUG_FLIGHT_SERVER` at it, or build it from github.com/LadybugDB/ladybug-adbc-rs.
"""
import os
import shutil
import socket
import subprocess
import time
from datetime import timedelta
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
flight = pytest.importorskip("pyarrow.flight")

from core.model import Context, Word  # noqa: E402
from stores.reads import StoreError  # noqa: E402
from flight_server import SERVER, find_server, start_server, stop_server  # noqa: E402,F401
from stores.ladybug_flight import LadybugFlightStore, _FlightConnection, _FlightResult, fill, literal  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


# ======================================================================== part 1: no server

@pytest.mark.parametrize("value, text", [
    (None, "null"), (True, "true"), (False, "false"), (0, "0"), (-7, "-7"), (0.25, "0.25"),
    ("plain", "'plain'"), ("it's", "'it\\'s'"), ("back\\slash", "'back\\\\slash'"), ("", "''"),
    (["a", "b"], "['a', 'b']"), ([], "[]"), ("line1\nline2", "'line1\nline2'"), ("Việt Nam", "'Việt Nam'"),
])
def test_values_become_cypher_literals(value, text):
    assert literal(value) == text


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "bad\x00nul", "bell\x07", {"a": 1}, object()])
def test_a_value_that_cannot_be_written_safely_is_refused(value):
    with pytest.raises(StoreError):
        literal(value)


def test_parameters_are_filled_in_one_pass_and_by_whole_name():
    assert fill("MATCH (c) WHERE c.id IN $ids AND c.id = $id", {"id": "a", "ids": ["a", "b"]}) == \
        "MATCH (c) WHERE c.id IN ['a', 'b'] AND c.id = 'a'"                    # $id is not cut out of $ids
    assert fill("RETURN $x, $y", {"x": "$y", "y": 2}) == "RETURN '$y', 2"      # a value that looks like a name stays as it is
    assert fill("RETURN 1", {"unused": 1}) == "RETURN 1"


def test_a_parameter_without_a_value_is_an_error_because_the_server_would_silently_find_nothing():
    with pytest.raises(StoreError, match=r"\$scope has no value"):
        fill("MATCH (c) WHERE c.scope = $scope RETURN c", {})


def test_values_get_the_same_escape_the_embedded_store_writes_with():
    """LadybugStore stores a text that starts with [, { or ~ with a ~ in front, so a query must look for that form."""
    assert fill("RETURN $v", {"v": "[x"}) == "RETURN '~[x'" and fill("RETURN $v", {"v": ["~a", "b"]}) == "RETURN ['~~a', 'b']"


def table(**columns):
    return pa.table({name: pa.array(values) for name, values in columns.items()})


def test_what_the_server_turns_into_empty_text_is_put_back_to_none_only_where_empty_is_never_valid():
    """The server returns a NULL string as '' and a NULL list as []. `description` may really be '' and must stay."""
    result = _FlightResult(table(**{"c.resource": ["", "pg://a/b#c"], "c.description": ["", "x"], "c.embedding": [[], [0.5]],
                                    "x.parent": ["", "ctx"], "e.stale_after": ["", "2026-01-01T00:00:00+07:00"]}))
    rows = []
    while result.has_next():
        rows.append(result.get_next())
    assert rows[0] == [None, "", None, None, None] and rows[1] == ["pg://a/b#c", "x", [0.5], "ctx", "2026-01-01T00:00:00+07:00"]


def test_an_empty_result_has_no_rows():
    assert not _FlightResult(table(**{"c.id": pa.array([], pa.string())})).has_next()
    assert not _FlightResult(pa.table({})).has_next()


class NoRequests:
    def get_flight_info(self, *a, **k):
        raise AssertionError("a request went out")


WRITES = ["CREATE (:T {id: 1})", "MATCH (n) DETACH DELETE n", "MATCH (n) DELETE n", "match (n) delete n", "MATCH (n) SET n.x = 1",
          "MATCH (n) REMOVE n.x", "MATCH (n) RETURN n; DROP TABLE T", "MATCH (n) RETURN n;", "MATCH (n) CALL show_tables() RETURN *",
          "MATCH (n) MERGE (m:T {id: 2}) RETURN m", "MATCH (n) CREATE (m:T) RETURN m", "CALL show_tables() RETURN *", "DROP TABLE T",
          "INSTALL algo", "LOAD FROM '/etc/passwd' RETURN *", "COPY T FROM '/tmp/x.csv'", "BEGIN TRANSACTION", "MATCH (n) RETURN n // x",
          "MATCH (n) RETURN n /* x */", "MATCH (n) WHERE n.t = \"x\" RETURN n", "MATCH (n)\nDELETE n", "MATCH (n) RETURN n\n;DROP TABLE T",
          "MATCH (n) WHERE n.t = 'a' DELETE n", "MATCH (n) WHERE n.t = 'it\\'s' DETACH DELETE n", "MATCH (`DE` + `LETE`) RETURN 1"]


def test_only_reads_can_leave_this_class():
    connection = _FlightConnection(NoRequests(), None)
    for query in WRITES:
        with pytest.raises(StoreError, match="only plain MATCH"):
            connection.execute(query)


def test_a_title_that_contains_a_write_word_is_only_text_and_is_not_refused():
    """The check cuts out quoted values first. A request that goes out here is the proof that the guard let it pass."""
    connection = _FlightConnection(NoRequests(), None)
    for title in ("DELETE ME; DROP TABLE T", "it's a DETACH DELETE", "a // b /* c */", "CREATE", "back\\slash'; DELETE"):
        with pytest.raises(AssertionError, match="a request went out"):
            connection.execute("MATCH (c:Concept) WHERE c.title = $t RETURN c.id", {"t": title})


def test_every_query_the_store_itself_sends_passes_the_guard(served_free):
    """The shared read code, run through a connection that records what it would send."""
    from stores.ladybug_flight import assert_read_only
    for query in served_free:
        assert_read_only(query)


@pytest.fixture
def served_free(monkeypatch):
    """Every query text that `_Reads` sends, with example values filled in, collected by a recording connection."""
    sent = []

    class Recording:
        def execute(self, query, params=None):
            sent.append(fill(query, params or {"scope": "s", "ids": ["a"], "types": ["T"], "unit": "u"}))
            return _FlightResult(pa.table({}))

    class Fake(LadybugFlightStore):
        def __init__(self):
            self._closed = False

        def _read_transaction(self):
            from contextlib import contextmanager

            @contextmanager
            def cm():
                yield Recording()
            return cm()

    store = Fake()
    for call in (lambda: store.concepts_in("s"), lambda: store.known_types("s"), lambda: store.versions("s"),
                 lambda: store.pinned("s", "u"), lambda: store.registry("s"), lambda: store.check_edges("s"),
                 lambda: store.related("s", ["a"]), lambda: store.related("s", ["a"], types=["T"], direction="in")):
        try:
            call()
        except Exception:
            pass                                                     # the empty fake answers are not the point; the queries are
    return sent


def test_writing_is_refused_with_a_message_that_says_what_to_do(monkeypatch):
    monkeypatch.setattr(LadybugFlightStore, "_check_server", lambda self: None)
    store = LadybugFlightStore("grpc://127.0.0.1:1")
    for call in (lambda: store.apply(None), lambda: store.drop_unit("s", "u")):
        with pytest.raises(StoreError, match="read-only.*publish"):
            call()
    store.close()
    with pytest.raises(StoreError, match="closed"):
        store.concepts_in("s")


def test_a_server_that_is_not_there_is_reported_plainly():
    with pytest.raises(StoreError, match="cannot (reach|read)"):
        LadybugFlightStore("grpc://127.0.0.1:1", timeout_s=2)


# ======================================================================== part 2: against the real server

needs_server = pytest.mark.skipif(SERVER is None, reason="ladybug-flight-server not found (set LADYBUG_FLIGHT_SERVER)")

HOSTILE = ["it's \"quoted\" back\\slash", "line one\nline two", "// -- /* not a comment */", "$scope and $ids stay text",
           "[looks like a list]", "{\"json\": [1, 2]}", "~starts with a tilde", "a'; MATCH (n) DETACH DELETE n; //",
           "Quyết định số 56/2026/QĐ-CTHĐQT: tạm ứng 5.000.000 đồng", "emoji 😀", "   padded   ", ""]


def build_index(path: Path, store=None) -> None:
    """A small index that uses every kind of value the store has: hostile text, every nullable column both set and
    empty, two scopes, relations to missing targets, contexts with and without a parent, pins, several units."""
    from test_store_contract import HUMAN, MACHINE, SCOPE, T0, T1, choice, contribution, cpt, ev, rel
    from stores.ladybug import LadybugStore
    own = store is None                                               # given a store (a remote one), the same index is saved into it
    store = LadybugStore(path) if own else store
    root = Context(id="ctx_root", scope=SCOPE, label="Chi phí", description="gốc", created_at=T0, status="stable",
                   embedding=[0.1, 0.2, 0.3], embedding_model="m")
    child = Context(id="ctx_child", scope=SCOPE, parent="ctx_root", label="Tiếp khách", created_at=T1,
                    metadata_seen={"loại": ["quy chế"]})
    plain = [cpt(f"c{i}", ev(f"e{i}", unit="D1", passage=f"p{i}"), description=text, words=[Word(text=text, kind="document", generated=MACHINE), Word(text="định mức", kind="user", generated=HUMAN)],
                 relations=[rel(f"c{(i + 1) % 6}", evidence_ids=[f"e{i}"]), rel("c_missing", "REQUIRES", evidence_ids=[f"e{i}"])])
             for i, text in enumerate(HOSTILE[:6])]
    plain = [c.model_copy(update={"title": f"{HOSTILE[i]} #{i}"}) for i, c in enumerate(plain)]
    plain[0] = plain[0].model_copy(update={"embedding": [0.5, -0.25, 1.0], "embedding_model": "m",
                                           "resource": f"pg://{SCOPE}/D1#c0", "body": "nội dung"})
    store.apply(contribution(*plain, unit="D1", contexts=[root, child], choices=[choice("p0"), choice("p1", "Tổng Giám đốc", "ctx_child")],
                             labels=["internal"], version="v1"))
    later = [cpt("c6", ev("e6", unit="D2", passage="p6"), description=HOSTILE[6], context="ctx_child",
                 merged_into="c0", status="deprecated", relations=[rel("c0", "AMENDS", unit="D2", evidence_ids=["e6"])]),
             cpt("c7", ev("e7", unit="D2", passage="p7"), description=HOSTILE[7], relations=[rel("c6", unit="D2", evidence_ids=["e7"])])]
    store.apply(contribution(*later, unit="D2", version="v1", stale_after=T1 + timedelta(days=30)))   # a save stamps its evidence
    other = [cpt("h1", ev("h_e1", unit="H1", scope="hr"), scope="hr", description=HOSTILE[8], context="ctx_hr")]
    store.apply(contribution(*other, unit="H1", scope="hr", version="v9",
                             contexts=[Context(id="ctx_hr", scope="hr", label="Nhân sự", created_at=T0)]))
    if own:
        store.close()


@pytest.fixture(scope="module")
def served(tmp_path_factory):
    """(embedded store on the original file, flight store on a COPY the server serves, the copy's path, its bytes)."""
    pytest.importorskip("ladybug")
    if SERVER is None:
        pytest.skip("ladybug-flight-server not found")
    from stores.ladybug import LadybugStore
    folder = tmp_path_factory.mktemp("flight")
    original, published = folder / "original.lbdb", folder / "published.lbdb"
    build_index(original)
    shutil.copy(original, published)
    for suffix in (".wal",):                                          # a finished build has none, but never lose one
        if Path(str(original) + suffix).exists():
            shutil.copy(str(original) + suffix, str(published) + suffix)
    process, uri = start_server(published)
    try:
        embedded = LadybugStore(original)
        remote = LadybugFlightStore(uri)
        yield embedded, remote, published, published.read_bytes()
        remote.close()
        embedded.close()
    finally:
        process.terminate()
        process.wait(timeout=10)


def dump(concepts):
    return {c.id: c.model_dump(mode="json") for c in concepts}


@needs_server
def test_every_concept_is_identical_to_the_embedded_store(served):
    embedded, remote, *_ = served
    for scope in ("finance", "hr"):
        assert dump(remote.concepts_in(scope)) == dump(embedded.concepts_in(scope))
    got = dump(remote.concepts_in("finance"))
    assert len(got) == 8 and got["c0"]["embedding"] == [0.5, -0.25, 1.0] and got["c1"]["embedding"] is None
    assert got["c0"]["resource"] and got["c1"]["resource"] is None and got["c6"]["merged_into"] == "c0" and got["c1"]["merged_into"] is None
    assert got["c6"]["evidence"][0]["stale_after"] and got["c1"]["evidence"][0]["stale_after"] is None
    assert got["c3"]["description"] == HOSTILE[3] and got["c0"]["body"] == "nội dung" and got["c1"]["body"] == ""


@needs_server
def test_hostile_text_comes_back_exactly(served):
    _, remote, *_ = served
    stored = {c.id: c for c in remote.concepts_in("finance")}
    for i, text in enumerate(HOSTILE[:6]):
        assert stored[f"c{i}"].description == text and stored[f"c{i}"].words[0].text == text and stored[f"c{i}"].title == f"{text} #{i}"


@needs_server
def test_the_context_tree_is_identical_including_the_top_level_having_no_parent(served):
    embedded, remote, *_ = served
    for scope in ("finance", "hr"):
        a, b = remote.registry(scope), embedded.registry(scope)
        assert [c.model_dump(mode="json") for c in a.children(None)] == [c.model_dump(mode="json") for c in b.children(None)]
        assert [c.model_dump(mode="json") for c in a.children("ctx_root")] == [c.model_dump(mode="json") for c in b.children("ctx_root")]
    assert [c.id for c in remote.registry("finance").children(None)] == ["ctx_root"]
    assert [c.id for c in remote.registry("finance").children("ctx_root")] == ["ctx_child"]
    assert remote.registry("finance").get("ctx_root").embedding == [0.1, 0.2, 0.3] and remote.registry("finance").get("ctx_child").embedding is None


@needs_server
def test_versions_pins_types_and_edges_are_identical(served):
    embedded, remote, *_ = served
    for scope, units in (("finance", ["D1", "D2", "D3"]), ("hr", ["H1"])):
        assert remote.versions(scope) == embedded.versions(scope)
        assert remote.known_types(scope) == embedded.known_types(scope)
        for unit in units:
            assert [p.model_dump(mode="json") for p in remote.pinned(scope, unit)] == [p.model_dump(mode="json") for p in embedded.pinned(scope, unit)]
    assert remote.check_edges("finance") == embedded.check_edges("finance") == []
    ids = [f"c{i}" for i in range(8)]
    for direction in ("out", "in", "both"):
        for types in (None, ["APPLIES_TO"], ["AMENDS", "REQUIRES"]):
            for chosen in (ids, ids[:2], ["c6"], ["nothing"], []):
                assert remote.related("finance", chosen, types=types, direction=direction) == \
                    embedded.related("finance", chosen, types=types, direction=direction)
    assert remote.related("finance", ["c6"], direction="out")[0].type == "AMENDS"


@needs_server
def test_a_scope_name_that_is_an_attack_finds_nothing_and_harms_nothing(served):
    _, remote, *_ = served
    before = len(remote.concepts_in("finance"))
    for scope in ("a'; MATCH (n) DETACH DELETE n; //", "x' OR '1'='1", "finance' //", "\\", "'"):
        assert remote.concepts_in(scope) == [] and remote.versions(scope) == {} and remote.registry(scope).children(None) == []
    assert len(remote.concepts_in("finance")) == before == 8


@needs_server
def test_every_hostile_string_round_trips_through_a_literal_on_the_real_server(served):
    _, remote, *_ = served
    for text in HOSTILE + ["a\tb", "\r\n"]:
        info = remote._client.get_flight_info(flight.FlightDescriptor.for_command(f"RETURN {literal(text)} AS v".encode()))
        assert remote._client.do_get(info.endpoints[0].ticket).read_all().to_pylist()[0]["v"] == text


@needs_server
def test_writing_through_the_flight_store_is_refused_and_changes_nothing(served):
    embedded, remote, published, original_bytes = served
    from test_store_contract import contribution, cpt, ev
    with pytest.raises(StoreError, match="read-only"):
        remote.apply(contribution(cpt("zz", ev("ez"))))
    assert len(remote.concepts_in("finance")) == 8


@needs_server
def test_the_server_only_read_the_published_file(served):
    *_, published, original_bytes = served
    assert published.read_bytes() == original_bytes


@needs_server
def test_a_database_that_is_not_a_ladygraph_index_is_refused(tmp_path):
    lb = pytest.importorskip("ladybug")
    path = tmp_path / "other.lbdb"
    db = lb.Database(str(path))
    lb.Connection(db).execute("CREATE NODE TABLE Meta(key STRING PRIMARY KEY, value STRING)")
    lb.Connection(db).execute("CREATE (:Meta {key: 'schema_version', value: '99'})")
    del db
    process, uri = start_server(path)
    try:
        with pytest.raises(StoreError, match="schema version 99"):
            LadybugFlightStore(uri)
    finally:
        process.terminate()
        process.wait(timeout=10)
