"""Saving into an index over Flight with `LadybugFlightStore(read_only=False)`, beyond what the contract tests cover.

The contract tests (test_store_contract.py, store "flight") already show that every single-writer scenario behaves as it
does in memory and embedded. These are the things that exist only because the writer is remote: two writers at once,
a plan made from a state that has since changed, a save too big for the default message limit, a wrong login, and
the whole index built through the network coming out identical to one built in a file. Needs our server build.
"""
import threading

import pytest

pytest.importorskip("pyarrow")
pytest.importorskip("ladybug")

from flight_server import SERVER, start_server, stop_server  # noqa: E402
from stores.ladybug import LadybugStore  # noqa: E402
from stores.ladybug_flight import LadybugFlightStore  # noqa: E402
from stores.reads import StoreError  # noqa: E402
from test_ladybug_flight import build_index, dump  # noqa: E402
from test_store_contract import SCOPE, contribution, cpt, ev  # noqa: E402

pytestmark = pytest.mark.skipif(SERVER is None, reason="ladybug-flight-server not found (set LADYBUG_FLIGHT_SERVER)")
LOGIN = {"authorization": "Bearer w"}


@pytest.fixture
def served(tmp_path):
    process, uri = start_server(tmp_path / "w.lbdb", "--write-token", "w", needs_transaction=True, headers=LOGIN)
    try:
        yield uri
    finally:
        stop_server(process)


def writer(uri, **options):
    return LadybugFlightStore(uri, read_only=False, headers=LOGIN, **options)


def test_two_writers_at_once_never_lose_each_others_saves(served):
    """Each unit adds its own evidence to the same three concepts. A lost update would leave a concept with fewer pieces
    of evidence than there are units: the two writers plan from a state, and the second to send gets turned away and
    plans again."""
    units, errors = 12, []
    with writer(served, attempts=40) as a, writer(served, attempts=40) as b:
        def work(store, mine):
            try:
                for k in mine:
                    store.apply(contribution(*[cpt(f"s{i}", ev(f"e_s{i}_{k}", unit=f"D{k}", passage=f"p{i}_{k}"),
                                                   relations=[]) for i in range(3)], unit=f"D{k}", version=f"v{k}"))
            except Exception as exc:
                errors.append(repr(exc))
        threads = [threading.Thread(target=work, args=(a, range(0, units, 2))), threading.Thread(target=work, args=(b, range(1, units, 2)))]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert errors == []
        seen = {c.id: {e.unit for e in c.evidence} for c in a.concepts_in(SCOPE)}
        assert seen == {f"s{i}": {f"D{k}" for k in range(units)} for i in range(3)}           # nothing lost
        assert len(a.versions(SCOPE)) == units and a.check_edges(SCOPE) == []
        assert len(a.saves) + len(b.saves) == units


def test_a_plan_made_from_a_state_that_has_since_changed_is_refused_and_made_again(served):
    with writer(served) as slow, writer(served) as fast:
        fast.apply(contribution(cpt("c1", ev("e1")), unit="D1"))
        planned = []
        original = slow.plan_apply

        def plan_then_let_someone_else_save_first(conn, c):
            plan = original(conn, c)
            planned.append(plan.revision)
            if len(planned) == 1:                                       # between planning and sending, another writer saves
                fast.apply(contribution(cpt("c2", ev("e2", unit="D3")), unit="D3"))
            return plan
        slow.plan_apply = plan_then_let_someone_else_save_first
        slow.apply(contribution(cpt("c3", ev("e3", unit="D2")), unit="D2"))
        assert len(planned) == 2 and planned[0] != planned[1]            # it planned twice, from two different revisions
        assert {c.id for c in slow.concepts_in(SCOPE)} == {"c1", "c2", "c3"}     # and nobody's save was lost
        assert len(slow.saves) == 1


def test_a_save_that_needs_more_than_the_default_message_limit_goes_through_and_reads_back_exactly(served, tmp_path):
    """300 concepts with 768-number vectors is about 4.5 MB as text; the default limit is 4 MB."""
    import random
    rng = random.Random(3)
    concepts = [cpt(f"c{i}", ev(f"e{i}", passage=f"p{i}"), embedding=[rng.random() for _ in range(768)], embedding_model="m")
                for i in range(300)]
    with writer(served) as remote, LadybugStore(tmp_path / "same.lbdb") as local:
        remote.apply(contribution(*concepts))
        local.apply(contribution(*concepts))
        assert dump(remote.concepts_in(SCOPE)) == dump(local.concepts_in(SCOPE))
        assert len(remote.concepts_in(SCOPE)[0].embedding) == 768


def test_an_index_built_through_the_network_is_identical_to_one_built_in_a_file(served, tmp_path):
    """The same index, with hostile text, every nullable column, two scopes and relations to missing targets, saved once
    through Flight and once into a file. Then compared: concepts, contexts, versions, pins, types and edges."""
    build_index(tmp_path / "embedded.lbdb")
    with writer(served) as remote, LadybugStore(tmp_path / "embedded.lbdb") as local:
        build_index(tmp_path / "unused.lbdb", store=remote)
        for scope in ("finance", "hr"):
            assert dump(remote.concepts_in(scope)) == dump(local.concepts_in(scope))
            assert remote.versions(scope) == local.versions(scope) and remote.known_types(scope) == local.known_types(scope)
            assert [c.model_dump(mode="json") for c in remote.registry(scope).children(None)] == \
                   [c.model_dump(mode="json") for c in local.registry(scope).children(None)]
        assert remote.check_edges("finance") == [] and local.check_edges("finance") == []
        ids = [f"c{i}" for i in range(8)]
        assert remote.related("finance", ids) == local.related("finance", ids)


def test_dropping_a_unit_over_the_network_removes_what_it_contributed(served):
    with writer(served) as store:
        store.apply(contribution(cpt("c1", ev("e1", unit="D1")), unit="D1"))
        store.apply(contribution(cpt("c1", ev("e2", unit="D2")), unit="D2"))
        store.drop_unit(SCOPE, "D1")
        assert [e.unit for e in store.concepts_in(SCOPE)[0].evidence] == ["D2"] and set(store.versions(SCOPE)) == {"D2"}
        store.drop_unit(SCOPE, "D2")
        assert store.concepts_in(SCOPE) == [] and store.check_edges(SCOPE) == []


def test_a_wrong_or_missing_login_is_reported_and_changes_nothing(served):
    with pytest.raises(StoreError, match="login|token|authenticat"):
        LadybugFlightStore(served, read_only=False, headers={"authorization": "Bearer nope"})       # the first request already fails
    with pytest.raises(StoreError, match="login|token|authenticat"):
        LadybugFlightStore(served, read_only=False)
    with writer(served) as good:
        assert good.concepts_in(SCOPE) == []                                                          # and nothing was created


def test_a_store_opened_read_only_cannot_save_even_with_a_write_token(served):
    with writer(served) as creator:
        creator.apply(contribution(cpt("c1", ev("e1"))))
    with LadybugFlightStore(served, headers=LOGIN) as store:                                          # read_only defaults to True
        with pytest.raises(StoreError, match="read-only"):
            store.apply(contribution(cpt("c2", ev("e2"))))
        with pytest.raises(StoreError, match="read-only"):
            store.drop_unit(SCOPE, "D1")
        assert [c.id for c in store.concepts_in(SCOPE)] == ["c1"]


def test_a_read_only_store_on_an_empty_server_says_there_is_no_index_and_does_not_create_one(served):
    with pytest.raises(StoreError, match="cannot read an index|no LadyGraph index|does not exist"):
        LadybugFlightStore(served, headers=LOGIN)
    with writer(served) as store:                                                   # a writer creates it
        assert store.concepts_in(SCOPE) == []
