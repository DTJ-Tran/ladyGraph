"""The `transaction` action of our `ladybug-flight-server` build (ladybug-adbc-rs/src/ladygraph.rs), tested on the wire.

The stock server has four faults for writers, each measured earlier: a write ran 2 or 3 times, a transaction cannot span
requests, nothing can be bound as a parameter, and a failed transaction answered "ok". These tests pin down that the
action fixes them, and that the other things a server that holds writes needs are there: a login, a size limit that fits
a save, and refusal of writes sent as plain queries. Skipped when the binary is the stock build or is not found.
"""
import json
import threading

import pytest

pytest.importorskip("pyarrow")
import pyarrow as pa  # noqa: E402
import pyarrow.flight as flight  # noqa: E402

from flight_server import SERVER, start_server, stop_server  # noqa: E402

pytestmark = pytest.mark.skipif(SERVER is None, reason="ladybug-flight-server not found (set LADYBUG_FLIGHT_SERVER)")

# pyarrow raises some gRPC codes (invalid argument, failed precondition) as ArrowInvalid, and others as FlightError.
REFUSED = (flight.FlightError, pa.ArrowException)


def call_options(token: str | None = None):
    return flight.FlightCallOptions(headers=[(b"authorization", f"Bearer {token}".encode())] if token else [])


class Server:
    """A running server and the three things a test does with it."""

    def __init__(self, uri: str, token: str | None = None):
        self.uri, self.token = uri, token
        self.client = flight.FlightClient(uri, generic_options=[("grpc.max_send_message_length", 64 * 1024 * 1024),
                                                                 ("grpc.max_receive_message_length", 64 * 1024 * 1024)])

    def transact(self, statements, check=None, token="default"):
        body = {"statements": statements, **({} if check is None else {"check": check})}
        results = list(self.client.do_action(flight.Action("transaction", json.dumps(body).encode()),
                                             call_options(self.token if token == "default" else token)))
        return json.loads(results[0].body.to_pybytes())

    def read(self, query: str, token="default"):
        options = call_options(self.token if token == "default" else token)
        info = self.client.get_flight_info(flight.FlightDescriptor.for_command(query.encode()), options)
        return self.client.do_get(info.endpoints[0].ticket, options).read_all().to_pylist()

    def count(self, table: str = "W") -> int:
        return self.read(f"MATCH (w:{table}) RETURN count(*) AS n")[0]["n"]


SCHEMA = [{"query": "CREATE NODE TABLE W(id SERIAL, n INT64, note STRING, tags STRING[], PRIMARY KEY(id))"},
          {"query": "CREATE NODE TABLE V(id INT64, vec DOUBLE[], tags STRING[], PRIMARY KEY(id))"}]


@pytest.fixture
def server(tmp_path):
    process, uri = start_server(tmp_path / "t.lbdb", needs_transaction=True)
    try:
        s = Server(uri)
        s.transact(SCHEMA)
        yield s
    finally:
        stop_server(process)


def test_a_write_runs_exactly_once(server):
    """The stock server ran a CREATE without RETURN 3 times through ADBC and 2 times through plain Flight."""
    assert server.transact([{"query": "CREATE (:W {n: 1})"}])["statements"] == 1
    assert server.count() == 1
    server.transact([{"query": "CREATE (:W {n: $n})", "params": {"n": i}} for i in range(2, 7)])
    assert server.count() == 6


def test_parameters_are_bound_so_no_text_needs_escaping(server):
    nasty = "it's \"quoted\" back\\slash\nline two // -- $n [1, 2] {a: 1} ~tilde a'; MATCH (x) DETACH DELETE x; //"
    server.transact([{"query": "CREATE (:W {n: $n, note: $note, tags: $tags})", "params": {"n": 7, "note": nasty, "tags": [nasty, "b"]}}])
    row = server.read("MATCH (w:W {n: 7}) RETURN w.note AS note, w.tags AS tags")[0]
    assert row["note"] == nasty and row["tags"] == [nasty, "b"] and server.count() == 1


def test_every_kind_of_value_can_be_bound_including_typed_nulls_and_empty_lists(server):
    server.transact([
        {"query": "CREATE (:V {id: $id, vec: $vec, tags: $tags})", "params": {"id": 1, "vec": [0.5, -1.0, 2.0], "tags": ["a"]}},
        {"query": "CREATE (:V {id: $id, vec: $vec, tags: $tags})", "params": {"id": 2, "vec": {"$list": "DOUBLE", "values": []}, "tags": []}},
        {"query": "CREATE (:V {id: $id, vec: $vec, tags: $tags})", "params": {"id": 3, "vec": {"$null": "DOUBLE[]"}, "tags": {"$null": "STRING[]"}}},
        {"query": "CREATE (:W {n: $n, note: $note})", "params": {"n": 9, "note": {"$null": "STRING"}}},
        {"query": "CREATE (:W {n: $n, note: $note})", "params": {"n": 10, "note": None}},        # an untyped null binds too
    ])
    rows = {r["v.id"]: r for r in server.read("MATCH (v:V) RETURN v.id, v.vec, v.tags")}
    assert rows[1]["v.vec"] == [0.5, -1.0, 2.0] and rows[1]["v.tags"] == ["a"]
    assert rows[2]["v.vec"] in ([], None) and rows[2]["v.tags"] in ([], None)
    assert server.read("MATCH (v:V {id: 3}) WHERE v.vec IS NULL RETURN count(*) AS n")[0]["n"] == 1     # a real NULL, not []
    assert server.read("MATCH (w:W) WHERE w.n >= 9 AND w.note IS NULL RETURN count(*) AS n")[0]["n"] == 2


def test_a_failing_statement_rolls_everything_back_and_the_caller_is_told(server):
    """The stock server answered "ok" here and stored nothing."""
    server.transact([{"query": "CREATE (:V {id: 1})"}])
    with pytest.raises(flight.FlightError, match=r"statement 2 failed, nothing was written"):
        server.transact([{"query": "CREATE (:W {n: 1})"}, {"query": "CREATE (:V {id: 2})"}, {"query": "CREATE (:V {id: 1})"}])
    assert server.count() == 0 and server.count("V") == 1


def test_a_bad_request_is_refused_before_anything_runs(server):
    for statements in ([{"query": ""}], [{"query": "CREATE (:W {n: $n})", "params": {"n": {"bad": 1}}}],
                       [{"query": "CREATE (:W {n: 1})", "params": [1]}], [{"query": "CREATE (:W {n: $n})", "params": {"n": ["a", 1]}}]):
        with pytest.raises(REFUSED, match="(?i)invalid|must|empty|only"):
            server.transact([{"query": "CREATE (:W {n: 5})"}] + statements)
    with pytest.raises(REFUSED):
        list(server.client.do_action(flight.Action("transaction", b"not json")))
    assert server.count() == 0


def test_the_revision_check_lets_the_first_writer_in_and_turns_the_second_away(server):
    revision = {"query": "MATCH (m:Meta {key: 'revision'}) RETURN m.value", "equals": None}
    server.transact([{"query": "CREATE NODE TABLE Meta(key STRING PRIMARY KEY, value STRING)"}])

    def bump(value):
        return {"query": "MERGE (m:Meta {key: 'revision'}) ON CREATE SET m.value = $v ON MATCH SET m.value = $v", "params": {"v": value}}
    server.transact([{"query": "CREATE (:W {n: 1})"}, bump("1")], check=revision)                    # nobody had written: null == null
    with pytest.raises(REFUSED, match="check failed, nothing was written"):
        server.transact([{"query": "CREATE (:W {n: 2})"}, bump("1")], check=revision)                # the same view of the world, now stale
    assert server.count() == 1
    server.transact([{"query": "CREATE (:W {n: 3})"}, bump("2")], check={**revision, "equals": "1"})  # the writer that looked again
    assert server.count() == 2 and server.read("MATCH (m:Meta) RETURN m.value AS v")[0]["v"] == "2"


def test_writes_sent_as_plain_queries_are_refused_but_reads_still_work(server):
    """The plain query path is where the stock server ran a write 2 or 3 times; it is now read-only."""
    server.transact([{"query": "CREATE (:W {n: 1})"}])
    for write in ("CREATE (:W {n: 99})", "MATCH (w:W) DELETE w", "MATCH (w:W) SET w.n = 5", "CREATE NODE TABLE Z(id INT64, PRIMARY KEY(id))"):
        with pytest.raises(flight.FlightError, match="(?i)only reads|permission|transaction|not allowed"):
            server.read(write)
    assert server.count() == 1 and server.read("MATCH (w:W) RETURN w.n AS n") == [{"n": 1}]
    assert server.read("CALL show_tables() RETURN *")                                    # introspection is a read


def test_a_plain_query_cannot_read_or_write_files_on_the_server(server, tmp_path):
    """The engine counts `LOAD FROM '<file>'` and `COPY (...) TO '<file>'` as reads, so asking whether a query is
    read-only is not enough: with only that check, anyone who could read could read any file the server can, and
    create files. Found by trying it. The plain path now allows plain reads, and `CALL` only for introspection."""
    secret = tmp_path / "secret.csv"
    secret.write_text("name,value\nhello,42\n")
    written = tmp_path / "written.csv"
    for attack in (f"LOAD FROM '{secret}' (header=true) RETURN *", f"load from \"{secret}\" return *",
                   f"COPY (MATCH (w:W) RETURN w.n) TO '{written}'", f"EXPORT DATABASE '{tmp_path}/dump'",
                   f"ATTACH '{secret}' AS stolen", "INSTALL algo", "CALL db_version() RETURN * ; MATCH (w:W) RETURN w",
                   "CALL some_other_function() RETURN *"):
        with pytest.raises(REFUSED, match="(?i)only reads|permission|not allowed|plain query"):
            server.read(attack)
    assert not written.exists() and not (tmp_path / "dump").exists()
    title = "LOAD FROM COPY TO DELETE; DROP // text, not a command"            # the same words inside a value are only text
    server.transact([{"query": "CREATE (:W {n: 1, note: $t})", "params": {"t": title}}])
    assert server.read(f"MATCH (w:W) WHERE w.note = '{title}' RETURN w.n AS n") == [{"n": 1}]
    assert server.read("CALL show_tables() RETURN *")


def test_a_save_of_a_size_the_default_limit_would_refuse_goes_through(server):
    """The default gRPC limit is 4 MB and one concept's vector is 15 KB as text; a big document is several MB."""
    big = "x" * (20 * 1024 * 1024)
    server.transact([{"query": "CREATE (:W {n: 1, note: $note})", "params": {"note": big}}])
    assert server.read("MATCH (w:W) RETURN size(w.note) AS n")[0]["n"] == len(big)


def test_writers_at_the_same_time_take_turns_and_none_is_refused(server):
    """Ladybug itself refuses a second write transaction at once. The server serializes them instead."""
    errors, per_thread = [], 15

    def writer(offset: int):
        own = Server(server.uri)
        try:
            for i in range(per_thread):
                own.transact([{"query": "CREATE (:W {n: $n})", "params": {"n": offset * 1000 + i}},
                              {"query": "CREATE (:W {n: $n})", "params": {"n": offset * 1000 + i + 500}}])
        except Exception as exc:                          # any refusal is the failure this test is about
            errors.append(repr(exc))

    threads = [threading.Thread(target=writer, args=(t,)) for t in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == [] and server.count() == 6 * per_thread * 2


# ------------------------------------------------------------------------------------------------------- login

@pytest.fixture
def guarded(tmp_path):
    login = {"authorization": "Bearer write-secret"}
    process, uri = start_server(tmp_path / "g.lbdb", "--read-token", "read-secret", "--write-token", "write-secret",
                                needs_transaction=True, headers=login)
    try:
        s = Server(uri, token="write-secret")
        s.transact(SCHEMA)
        s.transact([{"query": "CREATE (:W {n: 1})"}])
        yield s
    finally:
        stop_server(process)


def test_without_the_right_token_nothing_is_allowed(guarded):
    with pytest.raises(flight.FlightUnauthenticatedError):
        guarded.read("MATCH (w:W) RETURN count(*)", token=None)
    with pytest.raises(flight.FlightUnauthenticatedError):
        guarded.read("MATCH (w:W) RETURN count(*)", token="wrong")
    with pytest.raises(flight.FlightUnauthenticatedError):
        guarded.transact([{"query": "CREATE (:W {n: 2})"}], token=None)
    assert guarded.count() == 1


def test_a_read_token_reads_but_cannot_write_and_the_write_token_does_both(guarded):
    assert guarded.read("MATCH (w:W) RETURN count(*) AS n", token="read-secret")[0]["n"] == 1
    with pytest.raises(flight.FlightUnauthorizedError):
        guarded.transact([{"query": "CREATE (:W {n: 2})"}], token="read-secret")
    assert guarded.count() == 1
    guarded.transact([{"query": "CREATE (:W {n: 2})"}], token="write-secret")
    assert guarded.count() == 2


def test_the_server_will_not_listen_on_the_network_without_a_login(tmp_path):
    """Anyone who can reach an open server can read and change everything, so it refuses to start that way."""
    import subprocess
    import time

    from flight_server import free_port
    refused = subprocess.run([SERVER, "--db", str(tmp_path / "x.lbdb"), "--port", str(free_port()), "--host", "0.0.0.0", "--no-demo"],
                             capture_output=True, text=True, timeout=60)
    if "unexpected argument" in refused.stderr:
        pytest.skip("stock server build")
    assert refused.returncode != 0 and "refusing to listen" in refused.stderr
    allowed = subprocess.Popen([SERVER, "--db", str(tmp_path / "y.lbdb"), "--port", str(free_port()), "--host", "0.0.0.0",
                                "--no-demo", "--insecure-no-auth"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        time.sleep(2)
        assert allowed.poll() is None                      # the explicit opt-out starts it
    finally:
        stop_server(allowed)
