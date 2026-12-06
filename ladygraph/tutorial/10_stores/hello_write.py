"""Hello world: WRITE to a Ladybug Flight server, safely.

    1. start a SCRATCH server, not your real index (it needs our build, which has the `transaction` action):
         bash tutorial/10_stores/run_db.sh      (runs utils/ladybug-adbc-rs/target/release/ladybug-flight-server, or the
                                                binary named by LADYBUG_FLIGHT_SERVER)
         (or: ladybug-flight-server --db /tmp/hello.lbdb --port 50061 --write-token secret --no-demo)
    2. python tutorial/10_stores/hello_write.py            (needs: pip install pyarrow)
       Part 6 also needs LadyGraph on the path:  PYTHONPATH=. python tutorial/10_stores/hello_write.py

Plain queries are READ-ONLY on this server. A write is a `transaction`: a list of statements that the server runs once, in order,
in one transaction, with bound parameters (so no escaping), and rolls back entirely if any fails.
"""
import json

import pyarrow as pa
import pyarrow.flight as flight

URI, TOKEN = "grpc://localhost:50061", "secret"
client = flight.FlightClient(URI)
options = flight.FlightCallOptions(headers=[(b"authorization", f"Bearer {TOKEN}".encode())])    # the write token


def transact(statements, check=None):
    """Send a transaction. `check` = "only if this query's first value is still X" (see step 5)."""
    body = {"statements": statements, **({"check": check} if check else {})}
    result = list(client.do_action(flight.Action("transaction", json.dumps(body).encode()), options))
    return json.loads(result[0].body.to_pybytes())


def read(cypher):
    """A plain query: reads only. Returns a list of dicts."""
    info = client.get_flight_info(flight.FlightDescriptor.for_command(cypher.encode()), options)
    return client.do_get(info.endpoints[0].ticket, options).read_all().to_pylist()


def attempt(what, call):
    try:
        call()
        print(f"   {what}: done")
    except (flight.FlightError, pa.ArrowException) as error:           # pyarrow raises some codes as ArrowInvalid
        print(f"   {what}: REFUSED -> {str(error).split('message:')[-1].strip()[:95]}")


print("1. create a table, and save two rows. Values are bound, so the apostrophe needs no escaping:")
attempt("create", lambda: transact([{"query": "CREATE NODE TABLE IF NOT EXISTS City(id INT64, name STRING, PRIMARY KEY(id))"}]))
attempt("insert", lambda: transact([{"query": "CREATE (:City {id: $id, name: $name})", "params": {"id": i, "name": n}}
                                    for i, n in ((1, "Hà Nội"), (2, "Cote d'Ivoire"))]))
print("   rows:", read("MATCH (c:City) RETURN c.id, c.name ORDER BY c.id"))

print("2. a failing statement rolls back EVERYTHING in that transaction, and you are told:")
attempt("2 inserts, then a duplicate id", lambda: transact([{"query": "CREATE (:City {id: 3, name: 'A'})"},
                                                            {"query": "CREATE (:City {id: 4, name: 'B'})"},
                                                            {"query": "CREATE (:City {id: 1, name: 'again'})"}]))
print("   rows still:", read("MATCH (c:City) RETURN count(*) AS n")[0]["n"], "(ids 3 and 4 were not kept)")

print("3. plain queries cannot write:")
attempt("CREATE as a plain query", lambda: read("CREATE (:City {id: 9, name: 'no'})"))
attempt("read a file off the server", lambda: read("LOAD FROM '/etc/hosts' RETURN *"))

print("4. no token, no access (with --read-token as well, a read token could read but not write):")
anonymous = flight.FlightCallOptions()
attempt("read without a token", lambda: client.get_flight_info(flight.FlightDescriptor.for_command(b"MATCH (c:City) RETURN c"), anonymous))

print("5. 'only if nobody changed it since I looked' (this is how two writers never overwrite each other):")
count_is = lambda n: {"query": "MATCH (c:City) RETURN count(*)", "equals": n}
attempt("add a city if there are 2", lambda: transact([{"query": "CREATE (:City {id: 5, name: 'Huế'})"}], check=count_is(2)))
attempt("add another if there are STILL 2", lambda: transact([{"query": "CREATE (:City {id: 6, name: 'Đà Nẵng'})"}], check=count_is(2)))
print("   rows:", [r["c.name"] for r in read("MATCH (c:City) RETURN c.name ORDER BY c.id")])

print("\n6. the LadyGraph way: save a concept with its evidence, then read it back (the store does 1 to 5 for you)")
try:
    from datetime import datetime, timezone
    from core.model import Actorstamp, Concept, Contribution, DocVersion, Evidence
    from stores.ladybug_flight import LadybugFlightStore
except ImportError:
    raise SystemExit("   (set PYTHONPATH to the LadyGraph folder to run this part)")
with LadybugFlightStore(URI, read_only=False, headers={"authorization": f"Bearer {TOKEN}"}) as store:   # makes the schema if empty
    quote = Evidence(id="e1", resource="pg://finance/D1#e1", passage="p1", start=0, length=12, fingerprint="fp1", unit="D1")
    concept = Concept(id="cpt_1", scope="finance", path="/finance/hello", type="limit", context="ctx", title="hạn mức",
                      evidence=[quote], generated=Actorstamp(by="hello-world", at=datetime.now(timezone.utc)))
    store.apply(Contribution(scope="finance", unit="D1", version=DocVersion(file="v1", metadata="m", passages="p"), concepts=[concept]))
    print("   saved; reading back:", [(c.title, c.evidence[0].resource) for c in store.concepts_in("finance")])
    print("   the save was", store.saves[-1].statements, "statements in one transaction")
