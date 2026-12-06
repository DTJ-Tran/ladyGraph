"""When to run the update (INTERFACE §6).

`run_update` decides what to do for one scope (1 domain). `Scheduler` decides when. A
scope runs again at the earliest of three triggers:

1. a validity boundary: `UpdateResult.next_run`, from `Source.next_boundary`;
2. a slow fallback poll, in case a change was never reported;
3. `trigger(scope)`, when something reports that the source changed.

It never imports an adapter: it takes any `Source`, `Extractor` and `GraphStore`.
"""
import logging
from datetime import datetime, timedelta
from threading import Event
from typing import Callable

from .ontology import Ontology
from .pipeline import Extractor, GraphStore, Source, UpdateResult, run_update
from .validity import DEFAULT_TZ

log = logging.getLogger("ladygraph.runner")

MIN_WAIT_S = 0.1


def _now() -> datetime:
    return datetime.now(DEFAULT_TZ)


class Scheduler:
    def __init__(self, source: Source, extractor: Extractor, store: GraphStore,
                 ontology: Ontology, scopes: list[str], *,
                 poll: timedelta = timedelta(minutes=15),
                 clock: Callable[[], datetime] = _now):
        self.source, self.extractor, self.store, self.ontology = source, extractor, store, ontology
        self.poll = poll
        self.clock = clock
        self.errors: dict[str, Exception] = {}          # last failure per scope; cleared on success
        self._due = {scope: clock() for scope in scopes}   # the first tick runs every scope

    def trigger(self, scope: str) -> None:
        """The source changed: run this scope on the next tick."""
        if scope not in self._due:
            raise KeyError(f"unknown scope {scope!r}")
        self._due[scope] = self.clock()

    def next_due(self) -> datetime:
        return min(self._due.values())

    def tick(self) -> dict[str, UpdateResult]:
        """Run every scope that is due. One scope failing never stops the others."""
        now = self.clock()
        results: dict[str, UpdateResult] = {}
        for scope, due in sorted(self._due.items()):
            if due > now:
                continue
            try:
                result = run_update(scope, self.source, self.extractor, self.store, self.ontology, now)
            except Exception as exc:
                log.exception("update of scope %s failed; retrying in %s", scope, self.poll)
                self.errors[scope] = exc
                self._due[scope] = now + self.poll
                continue
            self.errors.pop(scope, None)
            results[scope] = result
            fallback = now + self.poll
            self._due[scope] = min(result.next_run, fallback) if result.next_run else fallback
        return results

    def run_forever(self, stop: Event | None = None) -> None:
        stop = stop or Event()
        while not stop.is_set():
            self.tick()
            wait = (self.next_due() - self.clock()).total_seconds()
            stop.wait(max(wait, MIN_WAIT_S))
