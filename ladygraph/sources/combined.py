"""Several Sources that feed one scope.

`run_update` compares one source's manifest with every unit stored in the scope, so a second source run into the same
scope would see the first one's units as deleted and drop them. A `CombinedSource` presents several sources as one:
the manifest is their union, `read` goes to the source that owns the unit, and `next_boundary` is the earliest of theirs.

Units must be unique across the sources. Two sources that produce the same unit raise an error, because one document
would silently replace the other. Search still resolves evidence through each source's own Resolver, keyed by its scheme.
"""
from datetime import datetime

from ladygraph.core.model import DocVersion, Document
from ladygraph.core.pipeline import Source


class CombinedSource:
    def __init__(self, *sources: Source):
        if not sources:
            raise ValueError("CombinedSource needs at least one source")
        self.sources = list(sources)
        self.scheme = "+".join(s.scheme for s in sources)       # informational: each Document carries its own scheme and shape
        self.shape = sources[0].shape
        self._owner: dict[tuple[str, str], Source] = {}

    def manifest(self, scope: str, now: datetime) -> dict[str, DocVersion]:
        merged: dict[str, DocVersion] = {}
        owner: dict[tuple[str, str], Source] = {}
        for source in self.sources:
            for unit, version in source.manifest(scope, now).items():
                if unit in merged:
                    raise ValueError(f"unit {unit!r} comes from two sources ({owner[(scope, unit)].scheme} and "
                                     f"{source.scheme}); unit ids must be unique inside one scope")
                merged[unit] = version
                owner[(scope, unit)] = source
        self._owner.update(owner)
        return merged

    def read(self, scope: str, unit: str) -> Document:
        source = self._owner.get((scope, unit))
        if source is not None:
            return source.read(scope, unit)
        for source in self.sources:                              # read before manifest: ask each in turn
            try:
                return source.read(scope, unit)
            except KeyError:
                continue
        raise KeyError(f"no source has document {unit!r} in scope {scope!r}")

    def next_boundary(self, scope: str, now: datetime) -> datetime | None:
        return min((t for t in (s.next_boundary(scope, now) for s in self.sources) if t is not None), default=None)
