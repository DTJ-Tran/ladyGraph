"""What is specific to the LadybugDB store: a save is all or nothing, it survives a crash, writers take turns, and one
process owns the database. The behaviour every store shares is in test_store_contract.py, which also runs on this one.

The point of a transaction is that a save which stops halfway leaves no trace, in particular that the document version
marker never gets ahead of the content (the next update trusts the marker and would never repair the index). These
tests stop a save at every one of its statements, both by an error and by killing the process, and check that the
store is exactly as it was.
"""
import ast
import subprocess
import sys
import threading
from pathlib import Path

import pytest

pytest.importorskip("ladybug", reason="ladybug is not installed in this environment")

from core.model import Context, Relation  # noqa: E402
from stores.ladybug import ESCAPE, SCHEMA_VERSION, Edge, LadybugStore, StoreError, StoreLockedError, _dec, _enc  # noqa: E402
from test_store_contract import (SCOPE, T0, T1, choice, contribution, cpt, ev, rel, stored)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


class InjectedFailure(Exception):
    pass


# ------------------------------------------------------------------------------------------- two saves to compare

def first_save():
    return contribution(
        cpt("c1", ev("e1", passage="p1"), ev("e2", passage="p2"), relations=[rel("c2", evidence_ids=["e1"])]),
        cpt("c2", ev("e3", passage="p2")),
        contexts=[Context(id="ctx_a", scope=SCOPE, label="Chi phí", created_at=T0)],
        choices=[choice("p1"), choice("p2", context="ctx_b")], labels=["internal"], version="v1")


def second_save():
    """Touches every table: replaces a passage, adds a concept, restamps, adds a context and a choice, moves the version."""
    return contribution(
        cpt("c1", ev("e4", passage="p1"), relations=[rel("c3", evidence_ids=["e4"])]),
        cpt("c3", ev("e5", passage="p1")),
        replaces=["p1"], labels=["secret"], stale_after=T1,
        contexts=[Context(id="ctx_b", scope=SCOPE, parent="ctx_a", label="Tiếp khách", created_at=T1)],
        choices=[choice("p1", context="ctx_b")], version="v2")


def edges_of(store, scope: str = SCOPE) -> list[tuple]:
    """Every edge of a scope as (source, target, type, unit), read through the store's own query."""
    ids = [c.id for c in store.concepts_in(scope)]
    return sorted((e.source, e.target, e.type, e.unit) for e in store.related(scope, ids, direction="out"))


def snapshot(store) -> dict:
    contexts, stack = {}, [None]
    registry = store.registry(SCOPE)
    while stack:
        for context in registry.children(stack.pop()):
            contexts[context.id] = context.model_dump(mode="json")
            stack.append(context.id)
    return {"concepts": {c.id: c.model_dump(mode="json") for c in store.concepts_in(SCOPE)},
            "edges": edges_of(store),
            "versions": {u: v.model_dump() for u, v in store.versions(SCOPE).items()},
            "pins": sorted((p.passage_fingerprint, p.word, p.context) for p in store.pinned(SCOPE, "D1")),
            "contexts": contexts}


def statements_in_second_save() -> int:
    scratch = LadybugStore()                                       # in memory
    scratch.apply(first_save())
    scratch.apply(second_save())
    count = scratch.last_save_statements
    scratch.close()
    return count


@pytest.fixture
def store(tmp_path):
    database = LadybugStore(tmp_path / "db")
    yield database
    database.close()


# ----------------------------------------------------------------------------------------------------- persistence

def test_what_was_saved_is_there_after_closing_and_reopening(tmp_path):
    database = LadybugStore(tmp_path / "db")
    database.apply(first_save())
    database.apply(second_save())
    expected = snapshot(database)
    database.close()
    reopened = LadybugStore(tmp_path / "db")
    assert snapshot(reopened) == expected and expected["versions"]["D1"]["file"] == "v2"
    reopened.close()


def test_the_in_memory_mode_works_and_keeps_nothing_afterwards():
    database = LadybugStore()
    database.apply(first_save())
    assert set(stored(database)) == {"c1", "c2"}
    database.close()


# ---------------------------------------------------------------------------------- all or nothing, by an error

def test_a_save_that_fails_at_any_statement_leaves_the_store_exactly_as_it_was(store):
    store.apply(first_save())
    before = snapshot(store)
    total = statements_in_second_save()
    assert total > 10                                              # a real save is many statements, so there is a middle to stop in
    for target in range(1, total + 1):
        def stop_here(n, query, target=target):
            if n == target:
                raise InjectedFailure(f"stopped at statement {n}: {query[:50]}")
        store._before_statement = stop_here
        with pytest.raises(InjectedFailure):
            store.apply(second_save())
        store._before_statement = None
        assert snapshot(store) == before, f"the store changed when the save stopped at statement {target} of {total}"
    store.apply(second_save())                                     # and the store still works: no lock or transaction left behind
    assert snapshot(store) != before and snapshot(store)["versions"]["D1"]["file"] == "v2"


def test_a_failing_database_statement_aborts_the_whole_save_too(store, monkeypatch):
    """The database's own errors, not only ours: a duplicate primary key halfway through must leave nothing behind."""
    import stores.ladybug as module
    store.apply(first_save())
    before = snapshot(store)
    original = module._Writer.run

    def run(self, query, params=None):
        if self.statements == 4:                                    # before the fifth statement of the save
            self.conn.execute("CREATE (:Context {id: 'ctx_a'})")    # ctx_a exists already: the database refuses it
        return original(self, query, params)

    monkeypatch.setattr(module._Writer, "run", run)
    with pytest.raises(RuntimeError, match="duplicated primary key"):
        store.apply(second_save())
    assert snapshot(store) == before


def test_after_a_failed_save_readers_and_the_next_writer_are_not_blocked(store):
    store.apply(first_save())
    store._before_statement = lambda n, q: (_ for _ in ()).throw(InjectedFailure()) if n == 3 else None
    with pytest.raises(InjectedFailure):
        store.apply(second_save())
    store._before_statement = None
    assert set(stored(store)) == {"c1", "c2"} and store.versions(SCOPE)["D1"].file == "v1"
    store.apply(second_save())
    assert store.versions(SCOPE)["D1"].file == "v2"


# ---------------------------------------------------------------------------------- all or nothing, by a crash

CRASH_CHILD = """
import os, signal, sys
sys.path.insert(0, "tests"); sys.path.insert(0, ".")
from stores.ladybug import LadybugStore
from test_ladybug_store import second_save
path, target = sys.argv[1], int(sys.argv[2])
store = LadybugStore(path)
def die(n, query):
    if n == target:
        os.kill(os.getpid(), signal.SIGKILL)
if target > 0:
    store._before_statement = die
store.apply(second_save())
os.kill(os.getpid(), signal.SIGKILL)             # committed, then killed before any clean shutdown
"""


@pytest.mark.parametrize("where", ["first", "middle", "last", "after_commit"])
def test_killing_the_process_during_a_save_leaves_all_of_it_or_none_of_it(tmp_path, where):
    path = tmp_path / "db"
    database = LadybugStore(path)
    database.apply(first_save())
    before = snapshot(database)
    database.close()
    total = statements_in_second_save()
    target = {"first": 1, "middle": total // 2, "last": total, "after_commit": 0}[where]

    child = subprocess.run([sys.executable, "-c", CRASH_CHILD, str(path), str(target)], cwd=ROOT, timeout=120,
                           capture_output=True, text=True)
    assert child.returncode == -9, child.stderr[-400:]              # it really was killed

    after = LadybugStore(path)
    state = snapshot(after)
    after.close()
    if where == "after_commit":
        assert state["versions"]["D1"]["file"] == "v2" and set(state["concepts"]) == {"c1", "c2", "c3"}   # committed: all of it
    else:
        assert state == before, f"the store changed when the process died at statement {target} of {total}"


def test_the_version_marker_is_never_ahead_of_the_content(store):
    """The one state that does lasting harm: the marker says 'done' while the content is old. Stop at every statement."""
    store.apply(first_save())
    for target in range(1, statements_in_second_save() + 1):
        def stop_here(n, query, target=target):
            if n == target:
                raise InjectedFailure()
        store._before_statement = stop_here
        with pytest.raises(InjectedFailure):
            store.apply(second_save())
        store._before_statement = None
        version = store.versions(SCOPE)["D1"].file
        content_is_new = "c3" in stored(store)
        assert (version == "v2") == content_is_new, f"marker {version} but new content present: {content_is_new}"


# -------------------------------------------------------------------------------------------- writers take turns

def test_two_threads_saving_different_documents_that_share_a_concept_lose_nothing(store):
    errors = []

    def save(unit: str):
        try:
            store.apply(contribution(cpt("shared", ev(f"e_{unit}", unit=unit, passage=f"p_{unit}")), unit=unit))
        except Exception as exc:                                    # pragma: no cover - the assertion below reports it
            errors.append(exc)

    threads = [threading.Thread(target=save, args=(f"D{i}",)) for i in range(8)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert errors == []
    assert {e.id for e in stored(store)["shared"].evidence} == {f"e_D{i}" for i in range(8)}
    assert set(store.versions(SCOPE)) == {f"D{i}" for i in range(8)}


def test_a_reader_during_a_save_sees_the_old_state_and_is_not_blocked(store):
    store.apply(first_save())
    before = snapshot(store)
    inside, release, seen = threading.Event(), threading.Event(), {}

    def pause(n, query):
        if n == 6:
            inside.set()
            release.wait(30)
    store._before_statement = pause
    writer = threading.Thread(target=lambda: store.apply(second_save()))
    writer.start()
    assert inside.wait(30)                                          # the save is open, with statements already run
    seen["state"] = snapshot(store)                                 # a read now must not wait for it
    release.set()
    writer.join(30)
    store._before_statement = None
    assert seen["state"] == before                                  # and it saw nothing of the unfinished save
    assert snapshot(store)["versions"]["D1"]["file"] == "v2"


# ------------------------------------------------------------------------------------------ one process owns it

def test_a_second_process_gets_a_clear_error_and_can_open_it_once_the_first_closes(tmp_path):
    path = tmp_path / "db"
    first = LadybugStore(path)
    code = ("import sys; sys.path.insert(0, '.')\n"
            "from stores.ladybug import LadybugStore, StoreLockedError\n"
            "try:\n    LadybugStore(sys.argv[1]); print('OPENED')\n"
            "except StoreLockedError as e:\n    print('LOCKED')\n")
    refused = subprocess.run([sys.executable, "-c", code, str(path)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert refused.stdout.strip().endswith("LOCKED"), refused.stdout + refused.stderr[-300:]
    first.close()
    opened = subprocess.run([sys.executable, "-c", code, str(path)], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert opened.stdout.strip().endswith("OPENED")


def test_a_closed_store_refuses_work(tmp_path):
    database = LadybugStore(tmp_path / "db")
    database.close()
    with pytest.raises(StoreError, match="closed"):
        database.apply(first_save())
    database.close()                                                # closing twice is harmless


def test_a_database_written_by_another_schema_version_is_refused(tmp_path):
    path = tmp_path / "db"
    LadybugStore(path).close()
    import ladybug as lb
    database = lb.Database(str(path))
    lb.Connection(database).execute("MATCH (m:Meta {key: 'schema_version'}) SET m.value = '0'")
    database.close()
    with pytest.raises(StoreError, match="schema version"):
        LadybugStore(path)


# --------------------------------------------------------------------------------------------- how it is built

def leading_text(node: ast.AST) -> str | None:
    """The text a query starts with, even when it is built from an f-string and joined pieces; None if it is a variable."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        text = ""
        for part in node.values:
            if not (isinstance(part, ast.Constant) and isinstance(part.value, str)):
                break
            text += part.value
        return text or None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return leading_text(node.left)
    return None


def test_every_statement_that_writes_goes_through_the_transaction_helper():
    """No write may run outside `_Writer.run`, because a statement sent alone commits alone and a failure after it
    leaves a half-written index. This reads the source and lists every `.execute(` call that could write. The read side
    moved to stores/reads.py (shared with the Flight store), where every query must be a plain MATCH."""
    offenders, checked = [], 0
    for file, allowed_starts, helpers in (("ladybug.py", ("MATCH", "BEGIN", "COMMIT", "ROLLBACK"), {"_Writer", "_Connection"}),
                                          ("reads.py", ("MATCH",), set()),
                                          ("plan.py", ("MATCH",), set())):     # planning only reads; its writes are recorded, not run
        tree = ast.parse((ROOT / "stores" / file).read_text())
        constants = {t.id: n.value.value for n in ast.walk(tree) if isinstance(n, ast.Assign) and isinstance(n.value, ast.Constant)
                     and isinstance(n.value.value, str) for t in n.targets if isinstance(t, ast.Name)}    # NAME = "MATCH ..." at module level
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for call in [n for n in ast.walk(cls) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                         and n.func.attr == "execute"]:
                checked += 1
                literal = constants.get(call.args[0].id) if isinstance(call.args[0], ast.Name) else leading_text(call.args[0])
                if literal is None:
                    if cls.name not in helpers:                          # a variable query is allowed only in the two helpers
                        offenders.append((file, cls.name, call.lineno, "a variable query"))
                elif not literal.startswith(allowed_starts):
                    offenders.append((file, cls.name, call.lineno, literal[:40]))
    assert checked >= 20 and offenders == [], offenders


def test_the_source_check_would_catch_a_stray_write():
    """The check above must be able to fail: a write outside the helper is reported."""
    bad = ast.parse("class Store:\n    def f(self, conn):\n        conn.execute('CREATE (:X {id: 1})')\n")
    call = next(n for n in ast.walk(bad) if isinstance(n, ast.Call))
    assert not leading_text(call.args[0]).startswith(("MATCH", "BEGIN", "COMMIT", "ROLLBACK"))
    assert leading_text(ast.parse("f'MATCH {x}' + ', '.join(y)", mode="eval").body) == "MATCH "
    assert leading_text(ast.parse("query", mode="eval").body) is None


def test_the_escape_rule_for_text_that_the_driver_would_parse():
    assert _enc("plain") == "plain" and _enc("") == "" and _enc(None) is None and _enc(5) == 5
    assert _enc('["a"]') == ESCAPE + '["a"]' and _enc("{}") == ESCAPE + "{}" and _enc("~x") == ESCAPE + "~x"
    assert _enc(["[]", "ok", 1.5]) == [ESCAPE + "[]", "ok", 1.5] and _enc({"k": "[]"}) == {"k": ESCAPE + "[]"}
    for text in ['["a"]', "{}", "~x", "~~x", "[", "plain", ""]:
        assert _dec(_enc(text)) == text
    assert _dec([_enc("[]"), 3, None]) == ["[]", 3, None]


def test_search_and_export_are_not_built_yet(store):
    with pytest.raises(NotImplementedError):
        store.search(None)
    with pytest.raises(NotImplementedError):
        store.export(SCOPE, Path("x"))


def test_a_large_save_is_fast_because_it_is_one_transaction(store):
    import time
    concepts = [cpt(f"c{i}", ev(f"e{i}", passage=f"p{i}"), relations=[rel(f"c{i + 1}", evidence_ids=[f"e{i}"])]) for i in range(150)]
    started = time.perf_counter()
    store.apply(contribution(*concepts))
    seconds = time.perf_counter() - started
    assert len(stored(store)) == 150 and seconds < 20, f"{seconds:.1f}s for {store.last_save_statements} statements"


# ------------------------------------------------------------------------- edges, derived from the relation rows
#
# The relation rows are the truth. A graph edge needs both ends, so an edge exists for each row whose target exists, and
# the store keeps them equal: `check_edges` says whether they are, `rebuild_edges` makes them so. (Every test in
# test_store_contract.py also ends by checking this on the database store.)

def test_an_edge_exists_for_each_relation_whose_target_exists_and_the_row_stays_for_the_others(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", "APPLIES_TO", evidence_ids=["e1"]),
                                                              rel("c9", "REQUIRES", evidence_ids=["e1"])]), cpt("c2", ev("e2"))))
    assert edges_of(store) == [("c1", "c2", "APPLIES_TO", "D1")]
    assert {(r.target, r.type) for r in stored(store)["c1"].relations} == {("c2", "APPLIES_TO"), ("c9", "REQUIRES")}
    assert store.check_edges(SCOPE) == []


def test_a_relation_that_was_waiting_gets_its_edge_when_its_target_arrives_and_loses_it_when_the_target_goes(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])]), unit="D1"))
    assert edges_of(store) == []                                                       # c2 does not exist yet
    store.apply(contribution(cpt("c2", ev("e2", unit="D2")), unit="D2"))
    assert edges_of(store) == [("c1", "c2", "APPLIES_TO", "D1")]                       # it appeared with its target
    store.drop_unit(SCOPE, "D2")
    assert edges_of(store) == [] and len(stored(store)["c1"].relations) == 1           # the edge went, the relation stayed
    store.apply(contribution(cpt("c2", ev("e3", unit="D3")), unit="D3"))
    assert edges_of(store) == [("c1", "c2", "APPLIES_TO", "D1")] and store.check_edges(SCOPE) == []


def test_rewriting_a_concept_keeps_the_edges_that_point_at_it(store):
    """DETACH DELETE removes every edge of a node, including the ones other concepts own. They must come back."""
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])]), unit="D1"))
    store.apply(contribution(cpt("c2", ev("e2", unit="D2")), unit="D2"))
    for unit, evidence in (("D3", "e3"), ("D4", "e4")):                                 # c2 is rewritten twice
        store.apply(contribution(cpt("c2", ev(evidence, unit=unit)), unit=unit))
        assert edges_of(store) == [("c1", "c2", "APPLIES_TO", "D1")], f"the edge was lost when {unit} rewrote c2"


def test_rewriting_the_owner_replaces_its_edges(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])]), cpt("c2", ev("e2")), cpt("c3", ev("e3"))))
    store.apply(contribution(cpt("c1", ev("e4"), relations=[rel("c3", evidence_ids=["e4"])]), cpt("c2", ev("e2")), cpt("c3", ev("e3"))))
    assert edges_of(store) == [("c1", "c3", "APPLIES_TO", "D1")]


def test_a_relation_removed_with_its_evidence_takes_its_edge_with_it(store):
    store.apply(contribution(cpt("c1", ev("e1", passage="p1"), ev("e2", passage="p2"),
                                 relations=[rel("c2", "APPLIES_TO", evidence_ids=["e1"]), rel("c2", "REQUIRES", evidence_ids=["e2"])]),
                             cpt("c2", ev("e3", passage="p2"))))
    assert len(edges_of(store)) == 2
    store.apply(contribution(replaces=["p1"]))
    assert edges_of(store) == [("c1", "c2", "REQUIRES", "D1")] and store.check_edges(SCOPE) == []


def test_two_relations_between_the_same_concepts_are_two_edges_and_the_weight_is_kept(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[Relation(type="APPLIES_TO", target="c2", unit="D1", weight=0.5, evidence_ids=["e1"]),
                                                              Relation(type="REQUIRES", target="c2", unit="D1", evidence_ids=["e1"]),
                                                              Relation(type="SELF", target="c1", unit="D1", evidence_ids=["e1"])]),
                             cpt("c2", ev("e2"))))
    assert [(e.target, e.type, e.weight) for e in store.related(SCOPE, ["c1"], direction="out")] == [
        ("c1", "SELF", 1.0), ("c2", "REQUIRES", 1.0), ("c2", "APPLIES_TO", 0.5)]         # heaviest first, a concept may point at itself
    assert store.check_edges(SCOPE) == []


def test_the_relation_rows_are_the_truth_so_lost_or_false_edges_are_found_and_repaired(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])]), cpt("c2", ev("e2"))))
    rows_before = stored(store)
    with store._write_transaction() as w:
        w.run("MATCH ()-[e:RELATES]->() DELETE e")                                         # an edge is lost
    assert any("has both ends but no edge" in p for p in store.check_edges(SCOPE))
    with store._write_transaction() as w:
        w.run("MATCH (a:Concept {id: 'c2'}), (b:Concept {id: 'c1'}) CREATE (a)-[:RELATES {type: 'X', weight: 1.0, unit: 'D1', rid: 'ghost'}]->(b)")
    problems = store.check_edges(SCOPE)
    assert any("has no relation row" in p for p in problems) and any("has both ends but no edge" in p for p in problems)
    assert stored(store) == rows_before                                                    # reading concepts never depended on edges
    store.rebuild_edges(SCOPE)
    assert store.check_edges(SCOPE) == [] and edges_of(store) == [("c1", "c2", "APPLIES_TO", "D1")]


def test_a_version_1_database_is_upgraded_and_gets_its_edges(tmp_path):
    path = tmp_path / "db"
    database = LadybugStore(path)
    database.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])]), cpt("c2", ev("e2"))))
    database.close()
    import ladybug as lb                                                              # turn it back into a version 1 database
    raw = lb.Database(str(path))
    conn = lb.Connection(raw)
    conn.execute("MATCH ()-[e:RELATES]->() DELETE e")
    conn.execute("DROP TABLE RELATES")
    conn.execute("MATCH (m:Meta {key: 'schema_version'}) SET m.value = '1'")
    conn.close()
    raw.close()
    upgraded = LadybugStore(path)
    with upgraded._read_transaction() as c:
        version = c.execute("MATCH (m:Meta {key: 'schema_version'}) RETURN m.value").get_next()[0]
    assert version == SCHEMA_VERSION == "2"
    assert upgraded.check_edges(SCOPE) == [] and edges_of(upgraded) == [("c1", "c2", "APPLIES_TO", "D1")]
    upgraded.close()


def test_a_database_from_a_newer_version_is_refused_and_left_untouched(tmp_path):
    path = tmp_path / "db"
    LadybugStore(path).close()
    import ladybug as lb
    raw = lb.Database(str(path))
    lb.Connection(raw).execute("MATCH (m:Meta {key: 'schema_version'}) SET m.value = '3'")
    raw.close()
    with pytest.raises(StoreError, match="schema version 3"):
        LadybugStore(path)


def test_related_by_direction_type_and_scope(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", "APPLIES_TO", evidence_ids=["e1"]),
                                                              Relation(type="REQUIRES", target="c3", unit="D1", weight=0.5, evidence_ids=["e1"])]),
                             cpt("c2", ev("e2")), cpt("c3", ev("e3")), cpt("c4", ev("e4"), relations=[rel("c1", "APPLIES_TO", evidence_ids=["e4"])])))
    out = store.related(SCOPE, ["c1"], direction="out")
    into = store.related(SCOPE, ["c1"], direction="in")
    assert out == [Edge("c1", "c2", "APPLIES_TO", 1.0, "D1"), Edge("c1", "c3", "REQUIRES", 0.5, "D1")]
    assert into == [Edge("c4", "c1", "APPLIES_TO", 1.0, "D1")]
    assert store.related(SCOPE, ["c1"]) == [out[0], into[0], out[1]]                       # both, heaviest first
    assert store.related(SCOPE, ["c1"], types=["REQUIRES"]) == [out[1]]
    assert store.related(SCOPE, []) == [] and store.related("other", ["c1"]) == []
    with pytest.raises(ValueError):
        store.related(SCOPE, ["c1"], direction="sideways")


def test_edges_give_the_same_neighbours_as_the_rows_on_a_random_graph(store):
    """What a search needs from the graph, computed two ways: from the concepts' relation lists (what the searcher
    does today) and from the edges (what a search inside the database would do). They must agree."""
    import random
    rng = random.Random(1)
    ids = [f"c{i}" for i in range(40)]
    present = ids[:34]                                                                     # the other six are named but never exist
    types = ["APPLIES_TO", "REQUIRES", "APPROVED_BY"]
    for unit in (f"D{i}" for i in range(5)):
        pieces = [cpt(cid, ev(f"e_{cid}_{unit}", unit=unit, passage=f"p_{cid}_{unit}"),
                      relations=[Relation(type=rng.choice(types), target=rng.choice(ids), unit=unit, evidence_ids=[f"e_{cid}_{unit}"])
                                 for _ in range(rng.randint(0, 2))]) for cid in rng.sample(present, 12)]
        store.apply(contribution(*pieces, unit=unit))
    concepts = stored(store)
    assert store.check_edges(SCOPE) == []
    for _ in range(25):
        seeds = rng.sample(sorted(concepts), 4)
        wanted_out = {(c, r.target, r.type, r.unit) for c in seeds for r in concepts[c].relations if r.target in concepts}
        wanted_in = {(c.id, r.target, r.type, r.unit) for c in concepts.values() for r in c.relations if r.target in seeds}
        assert {(e.source, e.target, e.type, e.unit) for e in store.related(SCOPE, seeds, direction="out")} == wanted_out
        assert {(e.source, e.target, e.type, e.unit) for e in store.related(SCOPE, seeds, direction="in")} == wanted_in


def test_the_save_log_records_each_committed_save_and_nothing_for_a_failed_one(store):
    store.apply(first_save())
    store.apply(second_save())
    store.drop_unit(SCOPE, "D1")
    assert [(r.kind, r.unit) for r in store.saves] == [("apply", "D1"), ("apply", "D1"), ("drop", "D1")]
    assert all(r.statements > 3 and r.seconds >= 0 and r.scope == SCOPE for r in store.saves)
    store.apply(first_save())
    store._before_statement = lambda n, q: (_ for _ in ()).throw(InjectedFailure()) if n == 4 else None
    with pytest.raises(InjectedFailure):
        store.apply(second_save())
    assert len(store.saves) == 4                                    # the failed save is not in the log: it left nothing


# ------------------------------------------------------------------------ reusing a prior index file: read-only open
#
# A finished build is opened read-only: it cannot be changed by mistake, and many processes can read it at once.

def make_index(path):
    database = LadybugStore(path)
    database.apply(first_save())
    database.apply(second_save())
    database.close()
    return path


def test_a_read_only_store_reads_exactly_what_the_writable_one_does_and_leaves_the_file_alone(tmp_path):
    path = make_index(tmp_path / "i.lbdb")
    with LadybugStore(path) as writable:
        expected = snapshot(writable)
    before = path.read_bytes()
    with LadybugStore(path, read_only=True) as reader:
        assert reader.read_only and snapshot(reader) == expected and reader.check_edges(SCOPE) == []
    assert path.read_bytes() == before                                 # opened, read and closed: not one byte changed


def test_a_read_only_store_refuses_every_write_and_changes_nothing(tmp_path):
    path = make_index(tmp_path / "i.lbdb")
    with LadybugStore(path, read_only=True) as reader:
        expected = snapshot(reader)
        with pytest.raises(StoreError, match="read-only"):
            reader.apply(first_save())
        with pytest.raises(StoreError, match="read-only"):
            reader.drop_unit(SCOPE, "D1")
        with pytest.raises(StoreError, match="read-only"):
            reader.rebuild_edges(SCOPE)
        assert snapshot(reader) == expected and reader.saves == []


def test_many_processes_can_read_one_file_at_once(tmp_path):
    """Many read-only openers is the one concurrent setting Ladybug documents as safe (docs.ladybugdb.com/concurrency).
    The other half of the rule, never a writer while a reader has the file, is NOT enforced by the engine: measured
    on ladybug 0.23.1, a read-write open succeeded while a read-only store was open in another process. So it is a rule
    for whoever runs these scripts: never build onto, or upgrade, a file that a search is reading."""
    path = make_index(tmp_path / "i.lbdb")
    with LadybugStore(path, read_only=True) as probe:
        count = len(probe.concepts_in(SCOPE))
    code = ("import sys; sys.path.insert(0, %r)\nfrom stores.ladybug import LadybugStore\n"
            "s = LadybugStore(%r, read_only=True)\nprint(len(s.concepts_in(%r)))\n") % (str(ROOT), str(path), SCOPE)
    with LadybugStore(path, read_only=True):
        readers = [subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120) for _ in range(2)]
    assert [r.returncode for r in readers] == [0, 0] and [r.stdout.strip() for r in readers] == [str(count)] * 2 and count > 0


def test_opening_what_is_not_there_or_not_an_index_is_refused_with_a_message(tmp_path):
    with pytest.raises(StoreError, match="no index file"):
        LadybugStore(tmp_path / "missing.lbdb", read_only=True)
    with pytest.raises(ValueError, match="in-memory"):
        LadybugStore(None, read_only=True)
    import ladybug as lb
    other = tmp_path / "other.lbdb"                                   # a database with no LadyGraph tables
    db = lb.Database(str(other))
    lb.Connection(db).execute("CREATE NODE TABLE T(id INT64, PRIMARY KEY(id))")
    db.close()
    with pytest.raises(StoreError, match="not a LadyGraph index"):
        LadybugStore(other, read_only=True)
    old = tmp_path / "old.lbdb"                                       # an index of another schema version
    db = lb.Database(str(old))
    lb.Connection(db).execute("CREATE NODE TABLE Meta(key STRING PRIMARY KEY, value STRING)")
    lb.Connection(db).execute("CREATE (:Meta {key: 'schema_version', value: '1'})")
    db.close()
    with pytest.raises(StoreError, match="schema version 1.*without read_only"):
        LadybugStore(old, read_only=True)


def test_a_file_from_a_newer_engine_says_to_serve_it_and_use_its_address(tmp_path, monkeypatch):
    path = make_index(tmp_path / "i.lbdb")

    def refuse(*a, **k):
        raise RuntimeError("Runtime exception: Trying to read a database file with a different version. "
                           "Database file version: 47, Current build storage version: 40")
    monkeypatch.setattr("stores.ladybug.lb.Database", refuse)
    with pytest.raises(StoreError, match="different Ladybug engine.*ladybug-flight-server.*grpc://"):
        LadybugStore(path, read_only=True)
