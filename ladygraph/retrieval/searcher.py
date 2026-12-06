"""Search over the context tree and the concept graph (docs/DATASTURCTURE.md section 6).

The question is answered in four steps. Embeddings only choose where to start, inside one depth at a time. A
`Decider` makes every judgment that moves between granularities.

  1. Entry     The best contexts at each depth, and the contexts of the best concepts, by cosine. This is the
               "collapsed tree" idea: a good answer may sit at any depth, so every depth offers starting points.
  2. Route     From the top, the decider picks among the child contexts of each node (with 'none of these' as an
               option) and the best few are followed. This is a beam search, one decider call per node per level.
  3. Judge     In every context reached by steps 1 and 2, the decider picks among the concepts it holds. A
               concept's score is its probability there, with 'none of these' as an option, so a context that
               holds no answer gives its concepts a low score.
  4. Hops      From the best concepts, typed relations are followed for `q.hops` hops.

Before step 2, an optional relevance gate (`SearchConfig.min_cosine`, off by default). The Decider only ranks options
against each other, so a small or vague set always has a winner and "none of these" rarely wins. The gate asks a different
question: is any concept actually close to the question? It compares the question's vector with every concept's vector
and, when the best cosine is below the cut-off, returns nothing without a single Decider call. A concept with a matching
declared word skips the gate: when the gate refuses a question, the concepts whose declared word is in it are still
returned, and only those. Cosine scales depend on the embedder and on what the index holds, so the cut-off must be
calibrated (`retrieval/calibrate.py`) and is not meaningful without an embedder.

A fifth path runs beside steps 1 to 3: User words. A concept can carry words that a human declared for it (a
configuration keyword or alias). When the question contains one, the concept is a hit with a fixed score, whatever the
Decider said, because a person stated that these words mean this concept. A word may be a clause (`a & b & !c`, see
`core/words.py`). Words found by the extractor in documents (Document words) are not matched: they are the concept's
own name, and the vectors already cover them.

A concept is returned only when it may be served (spec section 4): stable, with evidence that is not past
`stale_after`, inside the caller's access labels and above the minimum trust tier. Every hit carries a `path`
and an `evidence_id` (invariant 15). Hops are capped at 2 and no concept is visited twice (invariant 14).

Reading of the spec that you should check:
  * `access_filter` lists the labels the Reader cleared. A piece of evidence is usable when all of its labels are
    cleared. A concept is served only when all of its evidence is cleared, because its text is written from every
    source. This is the strict reading; the spec only says concepts are filtered too.
  * `facets` is a hard filter on a concept's `type`, its `context` (the context or any ancestor) or `extra[key]`.
  * A relation read backwards is shown in the path as `~TYPE`.

The scores and thresholds in `SearchConfig` are starting values and have not been tuned.
"""
from __future__ import annotations

import asyncio
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from ladygraph.core.address import parse_address
from ladygraph.core.model import Concept, Context, Evidence
from ladygraph.core.ontology import Ontology
from ladygraph.core.pipeline import Embedder, Resolver
from ladygraph.core.query import Hit, Query
from ladygraph.core.registry import ContextRegistry
from ladygraph.core.words import matches, prepare_question
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.decision import Decider, DecisionError, Option, PickSpec, Preparable
from ladygraph.embedding import cosine

ROUTE_INSTRUCTIONS = "Choose the topic that most likely contains the answer to the question."
JUDGE_INSTRUCTIONS = "Choose the concept that answers the question."
UNPLACED = "__unplaced__"
MAX_DEPTH = 12
TRUST_RANK = {"unverified": 0, "machine": 1, "human": 2}


class ConceptSource(Protocol):
    """What the searcher reads. `InMemoryStore` has it; a Ladybug store will too."""
    def registry(self, scope: str) -> ContextRegistry: ...
    def concepts_in(self, scope: str) -> Iterable[Concept]: ...


@dataclass(frozen=True)
class SearchConfig:
    per_depth: int = 2          # entry contexts taken at each depth, by cosine
    entry_concepts: int = 3     # entry concepts taken by cosine; their contexts are judged
    beam: int = 3               # child contexts followed at each routing step
    min_route: float = 0.15     # a child context is followed only when its probability is at least this
    min_score: float = 0.2      # a concept is returned only when its probability in its context is at least this
    max_options: int = 60       # the largest option set sent to the decider; more are cut by cosine
    decay: float = 0.8          # a concept reached over one relation scores the seed's score times this
    max_evidence: int = 1       # evidence pointers returned per concept
    word_match: bool = True     # a concept whose human-declared word is in the question is returned
    word_score: float = 0.9     # its score, unless the Decider scored it higher
    min_cosine: float | None = None     # relevance gate: no concept this close to the question, no answer. Needs an embedder


@dataclass
class SearchStats:
    """What the last search did, for tests and for measuring cost."""
    decider_calls: int = 0
    embed_calls: int = 0
    entry_contexts: list[str] = field(default_factory=list)
    routed_contexts: list[str] = field(default_factory=list)
    judged_contexts: list[str] = field(default_factory=list)
    word_matches: dict[str, str] = field(default_factory=dict)     # concept id to the declared word that matched
    best_cosine: float | None = None        # the closest concept's cosine with the question, when there is an embedder
    gated: bool = False                     # True when the relevance gate refused the question
    errors: list[str] = field(default_factory=list)


@dataclass
class _Run:
    q: Query
    text: str
    now: datetime
    registry: ContextRegistry
    concepts: dict[str, Concept]                   # servable concepts only
    members: dict[str, list[Concept]]              # context id (or UNPLACED) to its servable concepts
    nonempty: set[str]                             # contexts with a servable concept somewhere below them
    vector: list[float] | None = None
    ctx_vectors: dict[str, list[float]] = field(default_factory=dict)
    concept_vectors: dict[str, list[float]] = field(default_factory=dict)


def _aware(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=DEFAULT_TZ)


def _context_option(ctx: Context) -> Option:
    return Option(ctx.id, ctx.description.strip() or ctx.label, label=ctx.label)


def _concept_option(concept: Concept) -> Option:
    return Option(concept.id, concept.description.strip() or concept.title, label=concept.title)


class Searcher:
    def __init__(self, source: ConceptSource, decider: Decider, embedder: Embedder | None = None, *,
                 ontology: Ontology | None = None, resolvers: Mapping[str, Resolver] | None = None,
                 config: SearchConfig | None = None, min_trust: Literal["unverified", "machine", "human"] = "unverified",
                 resolve_timeout_s: float = 2.0, clock=lambda: datetime.now(DEFAULT_TZ)):
        self.source, self.decider, self.embedder = source, decider, embedder
        self.ontology, self.resolvers = ontology, dict(resolvers or {})
        self.config, self.min_trust = config or SearchConfig(), min_trust
        self.resolve_timeout_s, self.clock = resolve_timeout_s, clock
        self.last_stats = SearchStats()
        self._cache: dict[tuple[str, str, str], list[float]] = {}     # (model, id, text) to vector

    # ---------------------------------------------------------------- setup for deciders that want it
    def option_sets(self, scope: str) -> list[PickSpec]:
        """Every option set a search of `scope` asks the decider about: the children of each context (and of the
        top level), and the concepts each context holds.

        A decider that sets its questions up in advance (DecisionLite) can load them all at once with `prepare`.
        A filter that removes concepts (access labels, facets, a validity date) changes some sets, and then that
        decider pays a reload for the new set. Sets longer than `max_options` are cut per query and are not listed.
        """
        registry = self.source.registry(scope)
        run = self._prepare(Query(scope=scope, text="-"), "-", self.clock(), registry)
        specs = []
        for node in [None, *sorted(run.nonempty)]:
            children = [c for c in registry.children(node) if c.id in run.nonempty]
            if children:
                specs.append(PickSpec([_context_option(c) for c in children], True, ROUTE_INSTRUCTIONS))
        specs += [PickSpec([_concept_option(c) for c in members], True, JUDGE_INSTRUCTIONS)
                  for members in run.members.values()]
        return specs

    def prepare(self, scope: str) -> int:
        """Hand the option sets to the decider when it can use them. Returns how many there are. Call it after
        each update of the index, not before each search."""
        specs = self.option_sets(scope)
        if isinstance(self.decider, Preparable):
            self.decider.prepare(specs)
        return len(specs)

    # ---------------------------------------------------------------- entry points
    def search(self, q: Query) -> list[Hit]:
        return asyncio.run(self.asearch(q))

    async def asearch(self, q: Query) -> list[Hit]:
        stats = self.last_stats = SearchStats()
        text = (q.text or "").strip()
        if not text:
            raise ValueError("a query needs text: the decider reads the question")
        now = _aware(q.now) if q.now else self.clock()
        registry = self.source.registry(q.scope)
        run = self._prepare(q, text, now, registry)
        if not run.concepts:
            return []

        await self._embed_entry(run, stats)
        stats.best_cosine = self._best_cosine(run)
        via = stats.word_matches = self._word_matches(run)
        gate = self.config.min_cosine
        stats.gated = gate is not None and stats.best_cosine is not None and stats.best_cosine < gate
        if stats.gated:
            # Nothing is close, so the Decider is not asked. A declared word is still a statement by a person about
            # one concept, so those concepts, and only those, are returned (none when no word matched).
            scores, judged = {cid: self.config.word_score for cid in via}, {}
        else:
            entry = self._entry_contexts(run)
            stats.entry_contexts = list(entry)
            routed = await self._route(run, stats)
            stats.routed_contexts = list(routed)
            scores = await self._judge(run, list(dict.fromkeys([*routed, *entry])), stats)
            judged = dict(scores)
            for cid in via:                                     # a declared word is a statement by a person
                scores[cid] = max(scores.get(cid, 0.0), self.config.word_score)
            if not scores and stats.errors:
                raise DecisionError(f"every decider call failed; the first error was: {stats.errors[0]}")

        seeds = sorted(scores, key=lambda cid: (-scores[cid], cid))[:q.seeds]
        found = self._hop(run, {cid: (scores[cid], ["query", f"word:{via[cid]}", cid]
                                      if cid in via and judged.get(cid, 0.0) < self.config.word_score else ["query", cid])
                                for cid in seeds})
        hits = self._hits(run, found)
        if q.resolve:
            hits = await self._resolve(run, hits)
        return sorted(hits, key=lambda h: (-h.score, h.evidence_id))

    @staticmethod
    def _best_cosine(run: _Run) -> float | None:
        if run.vector is None or not run.concept_vectors:
            return None
        return max(cosine(run.vector, v) for v in run.concept_vectors.values())

    def best_cosine(self, q: Query) -> float | None:
        """The cosine between the question and the closest servable concept, or None without an embedder or concepts.
        No Decider call is made. Use it to calibrate `SearchConfig.min_cosine` (see `retrieval/calibrate.py`)."""
        return asyncio.run(self._abest_cosine(q))

    async def _abest_cosine(self, q: Query) -> float | None:
        text = (q.text or "").strip()
        if not text:
            raise ValueError("a query needs text")
        now = _aware(q.now) if q.now else self.clock()
        run = self._prepare(q, text, now, self.source.registry(q.scope))
        if not run.concepts or self.embedder is None:
            return None
        await self._embed_entry(run, SearchStats())
        return self._best_cosine(run)

    def _word_matches(self, run: _Run) -> dict[str, str]:
        """Concepts that have a human-declared word in the question, with the first word that matched."""
        if not self.config.word_match:
            return {}
        question = prepare_question(run.text)
        found: dict[str, str] = {}
        for concept in run.concepts.values():
            for word in concept.words:
                if word.kind == "user" and matches(question, word.text):
                    found[concept.id] = word.text
                    break
        return found

    # ---------------------------------------------------------------- what may be served
    def _evidence_ok(self, e: Evidence, q: Query, now: datetime) -> bool:
        if e.stale_after is not None and _aware(e.stale_after) <= now:
            return False
        return q.access_filter is None or set(e.access_labels) <= set(q.access_filter)

    def _servable(self, c: Concept, run_q: Query, now: datetime, registry: ContextRegistry) -> bool:
        if c.status != "stable" or c.merged_into:
            return False
        if not any(self._evidence_ok(e, run_q, now) for e in c.evidence):
            return False
        if run_q.access_filter is not None and not c.access_labels <= set(run_q.access_filter):
            return False                                  # the strict reading: all of its evidence must be cleared
        if TRUST_RANK[c.trust_tier()] < TRUST_RANK[self.min_trust]:
            return False
        for key, allowed in run_q.facets.items():
            if key == "type":
                values = [c.type]
            elif key == "context":
                values, node = [], registry.get(c.context)
                while node is not None:
                    values.append(node.id)
                    node = registry.get(node.parent) if node.parent else None
                values = values or [c.context]
            else:
                raw = c.extra.get(key)
                values = raw if isinstance(raw, list) else [raw]
            if not {str(v) for v in values if v is not None} & {str(a) for a in allowed}:
                return False
        return True

    def _prepare(self, q: Query, text: str, now: datetime, registry: ContextRegistry) -> _Run:
        concepts = {c.id: c for c in self.source.concepts_in(q.scope) if self._servable(c, q, now, registry)}
        members: dict[str, list[Concept]] = {}
        nonempty: set[str] = set()
        for c in concepts.values():
            key = c.context if registry.get(c.context) is not None else UNPLACED
            members.setdefault(key, []).append(c)
            node = registry.get(c.context)
            while node is not None and node.id not in nonempty:
                nonempty.add(node.id)
                node = registry.get(node.parent) if node.parent else None
        return _Run(q=q, text=text, now=now, registry=registry, concepts=concepts, members=members, nonempty=nonempty)

    # ---------------------------------------------------------------- entry: cosine, within one depth
    async def _vectors(self, items: list[tuple[str, str, list[float] | None, str]], stats: SearchStats) -> dict[str, list[float]]:
        """id to vector for (id, text, stored vector, stored model). A stored vector is used only when it is from
        this embedder's space; otherwise the text is embedded once and remembered."""
        assert self.embedder is not None
        model, found, missing = self.embedder.model, {}, []
        for item_id, text, stored, stored_model in items:
            if stored and stored_model == model:
                found[item_id] = stored
            elif (model, item_id, text) in self._cache:
                found[item_id] = self._cache[(model, item_id, text)]
            else:
                missing.append((item_id, text))
        if missing:
            stats.embed_calls += 1
            vectors = await self.embedder.aembed([t for _, t in missing], kind="document")
            for (item_id, text), vector in zip(missing, vectors):
                self._cache[(model, item_id, text)] = found[item_id] = vector
        return found

    async def _embed_entry(self, run: _Run, stats: SearchStats) -> None:
        if self.embedder is None:
            return
        stats.embed_calls += 1
        run.vector = run.q.vector or (await self.embedder.aembed([run.text], kind="query"))[0]
        contexts = [c for cid in run.nonempty if (c := run.registry.get(cid)) is not None]
        run.ctx_vectors = await self._vectors(
            [(c.id, f"{c.label}. {c.description}", c.embedding, c.embedding_model) for c in contexts], stats)
        run.concept_vectors = await self._vectors(
            [(c.id, f"{c.title}. {c.description}", c.embedding, c.embedding_model) for c in run.concepts.values()], stats)

    def _entry_contexts(self, run: _Run) -> list[str]:
        if run.vector is None:
            return []
        picked: list[str] = []
        by_depth: dict[int, list[str]] = {}
        for cid in run.nonempty:
            by_depth.setdefault(run.registry.depth(cid), []).append(cid)
        for depth in sorted(by_depth):
            ranked = sorted(by_depth[depth], key=lambda cid: (-cosine(run.vector, run.ctx_vectors[cid]), cid))
            picked += ranked[:self.config.per_depth]
        concept_ranked = sorted(run.concepts, key=lambda cid: (-cosine(run.vector, run.concept_vectors[cid]), cid))
        for cid in concept_ranked[:self.config.entry_concepts]:
            picked.append(run.concepts[cid].context)
        return list(dict.fromkeys(c for c in picked if c in run.members))

    # ---------------------------------------------------------------- decider calls
    def _cut(self, run: _Run, options: list[Option], vectors: dict[str, list[float]]) -> list[Option]:
        """Keep at most `max_options`, the most similar to the query, when there are more."""
        if len(options) <= self.config.max_options:
            return options
        if run.vector is None:
            return options[:self.config.max_options]
        ranked = sorted(options, key=lambda o: (-cosine(run.vector, vectors.get(o.key, [])) if o.key in vectors else 0.0, o.key))
        return ranked[:self.config.max_options]

    async def _pick(self, run: _Run, options: list[Option], instructions: str, stats: SearchStats):
        stats.decider_calls += 1
        try:
            return await self.decider.apick(run.text, options, allow_other=True, instructions=instructions)
        except DecisionError as exc:
            stats.errors.append(str(exc))
            return None

    async def _route(self, run: _Run, stats: SearchStats) -> dict[str, float]:
        """A beam search down the context tree. Returns each context followed with its probability among its siblings."""
        routed: dict[str, float] = {}
        frontier: list[str | None] = [None]
        for _ in range(MAX_DEPTH):
            async def step(node: str | None) -> list[tuple[str, float]]:
                children = [c for c in run.registry.children(node) if c.id in run.nonempty]
                if not children:
                    return []
                options = self._cut(run, [_context_option(c) for c in children], run.ctx_vectors)
                pick = await self._pick(run, options, ROUTE_INSTRUCTIONS, stats)
                if pick is None:
                    return []
                return [(key, pick.probabilities[key]) for key in pick.ranked(self.config.beam)
                        if pick.probabilities[key] >= self.config.min_route]

            chosen = await asyncio.gather(*[step(node) for node in frontier])
            frontier = []
            for node_choices in chosen:
                for cid, p in node_choices:
                    if cid not in routed:
                        routed[cid] = p
                        frontier.append(cid)
            if not frontier:
                break
        return routed

    async def _judge(self, run: _Run, contexts: list[str], stats: SearchStats) -> dict[str, float]:
        """In each context, the probability of every concept it holds, with 'none of these' as an option."""
        groups = [cid for cid in contexts if run.members.get(cid)]
        if UNPLACED in run.members:
            groups.append(UNPLACED)

        async def judge(cid: str) -> dict[str, float]:
            options = self._cut(run, [_concept_option(c) for c in run.members[cid]], run.concept_vectors)
            pick = await self._pick(run, options, JUDGE_INSTRUCTIONS, stats)
            if pick is None:
                return {}
            return {k: p for k, p in pick.probabilities.items() if k in run.concepts and p >= self.config.min_score}

        stats.judged_contexts = list(groups)
        scores: dict[str, float] = {}
        for result in await asyncio.gather(*[judge(cid) for cid in groups]):
            scores.update(result)
        return scores

    # ---------------------------------------------------------------- hops
    def _follows(self, relation_type: str, q: Query) -> bool:
        if q.relation_types is not None:
            return relation_type in q.relation_types          # an undeclared type is followed only when named
        return self.ontology is None or relation_type in self.ontology.relations

    def _hop(self, run: _Run, seeds: dict[str, tuple[float, list[str]]]) -> dict[str, tuple[float, list[str]]]:
        found = dict(seeds)
        incoming: dict[str, list[tuple[Concept, str, float]]] = {}
        for c in run.concepts.values():
            for r in c.relations:
                incoming.setdefault(r.target, []).append((c, r.type, r.weight))
        layer = dict(seeds)
        for _ in range(min(run.q.hops, 2)):                     # invariant 14: at most two hops
            nxt: dict[str, tuple[float, list[str]]] = {}
            for cid, (score, path) in sorted(layer.items(), key=lambda kv: (-kv[1][0], kv[0])):
                links = [(r.target, r.type, r.weight) for r in run.concepts[cid].relations]
                links += [(c.id, f"~{t}", w) for c, t, w in incoming.get(cid, [])]
                links = [(t, kind, w) for t, kind, w in links if self._follows(kind.lstrip("~"), run.q)
                         and t in run.concepts]                 # a relation to a concept that is not served is not followed
                links.sort(key=lambda link: (-link[2], link[0], link[1]))
                for target, kind, weight in links[:run.q.fanout]:
                    if target in found or target in nxt:
                        continue                                # no concept is visited twice
                    nxt[target] = (score * self.config.decay * min(1.0, weight), path + [kind, target])
            found.update(nxt)
            layer = nxt
            if not layer:
                break
        return found

    # ---------------------------------------------------------------- hits
    def _hits(self, run: _Run, found: dict[str, tuple[float, list[str]]]) -> list[Hit]:
        hits = []
        for cid, (score, path) in found.items():
            concept = run.concepts[cid]
            usable = [e for e in concept.evidence if self._evidence_ok(e, run.q, run.now)]
            for evidence in usable[:self.config.max_evidence]:
                hits.append(Hit(address=evidence.resource, score=score, path=[*path, evidence.resource],
                                evidence_id=evidence.id, context_path=run.registry.path(concept.context),
                                access_labels=list(evidence.access_labels)))
        return hits

    async def _resolve(self, run: _Run, hits: list[Hit]) -> list[Hit]:
        """Check the evidence against the live source. Stale evidence is dropped; a timeout keeps the hit as unconfirmed."""
        evidence = {e.id: e for c in run.concepts.values() for e in c.evidence}
        by_scheme: dict[str, list[Evidence]] = {}
        for hit in hits:
            by_scheme.setdefault(parse_address(hit.address).scheme, []).append(evidence[hit.evidence_id])
        resolutions = {}
        for scheme, items in by_scheme.items():
            resolver = self.resolvers.get(scheme)
            if resolver is not None:
                resolutions.update(await asyncio.to_thread(resolver.resolve_many, items, self.resolve_timeout_s, True))
        kept = []
        for hit in hits:
            resolution = resolutions.get(hit.evidence_id)
            if resolution is None:
                kept.append(hit)                                # no resolver for this scheme: nothing confirmed it
            elif resolution.status != "stale":
                kept.append(hit.model_copy(update={
                    "resolution": resolution.status,
                    "content": resolution.content if resolution.status in ("confirmed", "moved") else None}))
        return kept
