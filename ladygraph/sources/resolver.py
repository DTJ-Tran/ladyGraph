"""A Resolver that reads the live text back through a Source (INTERFACE section 6, "Resolver").

The index never stores source text, so a search result is only a pointer: an address, a start, a length and a
fingerprint. The Resolver is the part that turns the pointer back into the real words, and that checks the words are
still there (invariant 3). For each piece of evidence it:

  1. reads the document through the Source and finds the passage at the evidence's address;
  2. normalizes the passage text the same way the extractor did (`core.normalize.faithful`);
  3. hashes the text at `start` for `length` characters and compares it with the evidence's fingerprint.

  confirmed    the fingerprint matches at `start`: the quote is exactly where it was.
  moved        the passage changed around the quote, but the same text was found at a new `start`.
  stale        the text is nowhere in the passage (or the passage or document is gone). Search drops the hit.
  unconfirmed  the Source did not answer in time or raised an error. Search keeps the hit: a slow database must not
               make valid evidence disappear.

This one reads whole documents, which is simple and correct but slow. The production resolver (INTERFACE lists
`PgResolver`) asks the database for many passages in one query.
"""
from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, wait

from ladygraph.core.address import parse_address
from ladygraph.core.model import Document, Evidence, Resolution
from ladygraph.core.normalize import faithful, locate
from ladygraph.core.pipeline import Source


class SourceResolver:
    def __init__(self, source: Source, *, max_workers: int = 4):
        self.source = source
        self.scheme = source.scheme
        self.max_workers = max_workers

    def resolve_many(self, evidence: Sequence[Evidence], timeout_s: float,
                     with_content: bool = False) -> dict[str, Resolution]:
        """Keyed by evidence id. Each document is read once, however many pieces of evidence point into it."""
        groups: dict[tuple[str, str], list[Evidence]] = {}
        for e in evidence:
            groups.setdefault((parse_address(e.resource).scope, e.unit), []).append(e)
        results: dict[str, Resolution] = {}
        pool = ThreadPoolExecutor(max_workers=max(1, min(self.max_workers, len(groups) or 1)))
        timed_out = False
        try:
            futures = {pool.submit(self.source.read, scope, unit): (scope, unit) for scope, unit in groups}
            done, pending = wait(futures, timeout=timeout_s)
            timed_out = bool(pending)
            for future, key in futures.items():
                items = groups[key]
                if future not in done:
                    results.update({e.id: Resolution(status="unconfirmed") for e in items})
                    continue
                error = future.exception()
                if isinstance(error, KeyError):                    # the Source says the document no longer exists
                    results.update({e.id: Resolution(status="stale") for e in items})
                elif error is not None:                            # anything else: do not drop evidence over an outage
                    results.update({e.id: Resolution(status="unconfirmed") for e in items})
                else:
                    results.update(self._check(future.result(), items, with_content))
        finally:
            # Normally every read is done, so waiting is instant and leaves no thread behind. After a timeout the
            # slow read is left to finish on its own, because it cannot be interrupted.
            pool.shutdown(wait=not timed_out, cancel_futures=timed_out)
        return results

    @staticmethod
    def _check(document: Document, items: list[Evidence], with_content: bool) -> dict[str, Resolution]:
        passages = {p.address: faithful(p.text) for p in document.passages}
        out: dict[str, Resolution] = {}
        for e in items:
            text = passages.get(e.resource)
            start = None if text is None else locate(text, e.fingerprint, e.length, hint_start=e.start)
            if start is None:
                out[e.id] = Resolution(status="stale")
                continue
            out[e.id] = Resolution(status="confirmed" if start == e.start else "moved", start=start,
                                   content=text[start:start + e.length] if with_content else None)
        return out
