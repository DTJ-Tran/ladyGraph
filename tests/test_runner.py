"""Scheduler timing, and the whole update loop: SqlSource -> run_update -> store."""
from datetime import datetime, timedelta
from threading import Event

import pytest

from core.model import Actorstamp, Concept, Contribution, Evidence
from core.normalize import faithful, fingerprint
from core.ontology import Ontology
from core.pipeline import contribution_scope
from core.runner import Scheduler
from core.validity import DEFAULT_TZ
from stores.memory import InMemoryStore
from test_sql_source import NOW, db, make_source  # noqa: F401  (db is a fixture)

ONTOLOGY = Ontology.from_yaml("types: {term: {}}")


class Clock:
    def __init__(self, now: datetime):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta) -> None:
        self.now += timedelta(**delta)


class OneConceptPerPassage:
    """A stand-in Extractor: every passage in `changed` becomes one concept."""
    def extract(self, doc, changed, ontology, registry, pinned, context_only):
        who = Actorstamp(by="extractor/test", at=datetime(2025, 1, 1))
        concepts = []
        for p in doc.passages:
            if p.fingerprint not in changed:
                continue
            text = faithful(p.text)
            ev = Evidence(id=f"ev-{p.fingerprint[:8]}", resource=p.address, passage=p.fingerprint,
                          start=0, length=len(text), fingerprint=fingerprint(text), unit=doc.unit)
            concepts.append(Concept(id=f"cpt_{p.fingerprint[:12]}", scope=doc.scope, path=f"/{doc.scope}/x",
                                    type="term", context="ctx_t", title=text[:30], evidence=[ev], generated=who))
        return Contribution(concepts=concepts, **contribution_scope(doc, None))


class StubSource:
    """Nothing to ingest, but a controllable boundary and failure."""
    scheme, shape = "stub", "assemble"

    def __init__(self, boundary=None, failing=()):
        self.boundary, self.failing, self.calls = boundary, set(failing), []

    def manifest(self, scope, now):
        self.calls.append(scope)
        if scope in self.failing:
            raise RuntimeError("db down")
        return {}

    def read(self, scope, unit):
        raise AssertionError("nothing to read")

    def next_boundary(self, scope, now):
        return self.boundary


def scheduler(source, scopes, clock, poll=15, extractor=None):
    return Scheduler(source, extractor or OneConceptPerPassage(), InMemoryStore(), ONTOLOGY, scopes,
                     poll=timedelta(minutes=poll), clock=clock)


# ---------- when ----------

def test_first_tick_runs_every_scope_and_the_second_waits():
    source, clock = StubSource(), Clock(NOW)
    s = scheduler(source, ["a", "b"], clock)
    assert set(s.tick()) == {"a", "b"}
    assert s.tick() == {}                         # not due yet
    assert source.calls == ["a", "b"]


def test_runs_at_the_boundary_when_it_is_before_the_poll():
    source, clock = StubSource(boundary=NOW + timedelta(minutes=5)), Clock(NOW)
    s = scheduler(source, ["a"], clock, poll=15)
    s.tick()
    clock.advance(minutes=4)
    assert s.tick() == {}
    clock.advance(minutes=1)
    assert set(s.tick()) == {"a"}


def test_runs_at_the_poll_when_the_boundary_is_later_or_absent():
    source, clock = StubSource(boundary=NOW + timedelta(days=30)), Clock(NOW)
    s = scheduler(source, ["a"], clock, poll=15)
    s.tick()
    clock.advance(minutes=14)
    assert s.tick() == {}
    clock.advance(minutes=1)
    assert set(s.tick()) == {"a"}


def test_trigger_makes_a_scope_due_now():
    s = scheduler(StubSource(), ["a", "b"], Clock(NOW))
    s.tick()
    s.trigger("b")
    assert set(s.tick()) == {"b"}
    with pytest.raises(KeyError):
        s.trigger("nope")


def test_one_failing_scope_does_not_stop_the_others_and_is_retried_later():
    source, clock = StubSource(failing={"a"}), Clock(NOW)
    s = scheduler(source, ["a", "b"], clock, poll=15)
    assert set(s.tick()) == {"b"}
    assert isinstance(s.errors["a"], RuntimeError)
    source.failing.clear()
    clock.advance(minutes=15)
    assert set(s.tick()) == {"a", "b"}
    assert s.errors == {}


# ---------- the whole loop ----------

def test_update_loop_adds_changes_and_drops(db):
    clock = Clock(NOW)
    store = InMemoryStore()
    s = Scheduler(make_source(db), OneConceptPerPassage(), store, ONTOLOGY, ["finance"],
                  poll=timedelta(minutes=15), clock=clock)

    first = s.tick()["finance"]
    assert first.applied == {"D1": "add"} and not first.rejected
    assert set(store.versions("finance")) == {"D1"} and len(store.concepts) == 2
    assert first.next_run == datetime(2026, 1, 1, tzinfo=DEFAULT_TZ)      # D2 takes effect

    clock.advance(minutes=15)
    assert s.tick()["finance"].applied == {}                               # nothing changed

    *_, chunks = db                                                        # a chunk is edited
    chunks.execute("UPDATE rag_chunks SET text = 'Điều 6. Chi phí hội nghị 5 triệu' WHERE chunk_id = 2")
    chunks.commit()
    before = set(store.concepts)
    s.trigger("finance")
    assert s.tick()["finance"].applied == {"D1": "passages"}
    assert len(store.concepts) == 2 and set(store.concepts) != before      # the old concept lost its evidence

    _, _, portal, _ = db                                                   # a replacement takes effect
    portal.execute("INSERT INTO document_amendments VALUES ('D1', 'replacement', '2025-09-01')")
    portal.commit()
    clock.now = datetime(2025, 9, 1, tzinfo=DEFAULT_TZ)
    s.trigger("finance")
    assert s.tick()["finance"].dropped == ["D1"]
    assert store.concepts == {} and store.versions("finance") == {}


def test_store_registry_and_unsupported_calls():
    store = InMemoryStore()
    assert store.registry("finance") is store.registry("finance")
    with pytest.raises(NotImplementedError):
        store.export("finance", None)


def test_run_forever_stops_when_asked():
    stop = Event()

    class StoppingSource(StubSource):
        def manifest(self, scope, now):
            stop.set()                                  # stop after the first run
            return super().manifest(scope, now)

    source = StoppingSource()
    scheduler(source, ["a"], Clock(NOW)).run_forever(stop)
    assert source.calls == ["a"]
