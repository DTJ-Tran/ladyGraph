"""Search over the context tree and the concept graph, with a table-driven decider for exact control."""
from datetime import datetime, timedelta

import pytest

from core.model import Actorstamp, Concept, Context, Evidence, Relation, Resolution
from core.ontology import Ontology
from core.query import Query
from core.validity import DEFAULT_TZ
from decision import OTHER, DecisionError, LexicalDecider, Pick
from embedding import HashEmbedder
from retrieval import SearchConfig, Searcher
from stores.memory import InMemoryStore

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=DEFAULT_TZ)
STAMP = Actorstamp(by="llm-okf/test", at=NOW)
HUMAN = Actorstamp(by="human:admin", at=NOW)


class TableDecider:
    """Probabilities come from a table keyed by option key; keys not in the table get 0.01. Records every call."""

    def __init__(self, table=None, other=0.05, fail=None):
        self.table, self.other, self.fail = table or {}, other, fail
        self.model = "test/table"
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def pick(self, text, options, *, allow_other=True, instructions=""):
        keys = tuple(o.key for o in options)
        self.calls.append((keys, instructions))
        if self.fail and self.fail(keys):
            raise DecisionError("model down")
        probabilities = {k: self.table.get(k, 0.01) for k in keys}
        if allow_other:
            probabilities[OTHER] = self.other
        winner = max(probabilities, key=probabilities.get)
        return Pick(None if winner == OTHER else winner, probabilities, probabilities[winner])

    async def apick(self, text, options, **kwargs):
        return self.pick(text, options, **kwargs)

    def score(self, query, texts):
        raise AssertionError("search does not score")

    async def ascore(self, query, texts):
        raise AssertionError("search does not score")


def evidence(eid, unit="D1", labels=(), stale_after=None, scheme="pg"):
    return Evidence(id=eid, resource=f"{scheme}://finance/{unit}#{eid}", passage=f"fp-{eid}", start=0, length=10,
                    fingerprint=f"fp-{eid}", unit=unit, access_labels=list(labels), stale_after=stale_after)


def concept(cid, context, title, description, *, type="limit", relations=(), labels=(), stale_after=None,
            status="stable", verified=(), extra=None):
    return Concept(id=cid, scope="finance", path=f"/finance/{cid}", type=type, context=context, title=title,
                   description=description, generated=STAMP, status=status, verified=list(verified),
                   evidence=[evidence(f"e_{cid}", labels=labels, stale_after=stale_after)],
                   relations=[Relation(type=t, target=target, unit="D1") for t, target in relations],
                   extra=extra or {})


def context(cid, label, description, parent=None):
    return Context(id=cid, scope="finance", parent=parent, label=label, description=description, created_at=NOW)


def world(concepts=None, contexts=None) -> InMemoryStore:
    """Chi phi > (Tiep khach, Tam ung); Phe duyet. Five concepts, two relations."""
    store = InMemoryStore()
    for ctx in contexts if contexts is not None else [
            context("ctx_exp", "Chi phí", "Spending rules and limits"),
            context("ctx_ent", "Tiếp khách", "Limits for entertaining guests and clients", parent="ctx_exp"),
            context("ctx_adv", "Tạm ứng", "Cash advances and settling advances", parent="ctx_exp"),
            context("ctx_app", "Phê duyệt", "Who approves spending and approval tiers")]:
        store.registry("finance").add(ctx)
    for c in concepts if concepts is not None else [
            concept("c_limit", "ctx_ent", "định mức tiếp khách", "Entertaining guests spending is capped at 2 million dong per guest"),
            concept("c_exc", "ctx_ent", "chi vượt định mức", "Entertaining spending above the cap needs prior approval",
                    type="rule", relations=[("EXCEPTION_OF", "c_limit"), ("APPROVED_BY", "c_dir")]),
            concept("c_adv", "ctx_adv", "mức tạm ứng", "Cash advance is limited to 5 million dong per vehicle per month"),
            concept("c_settle", "ctx_adv", "hoàn ứng", "An advance must be settled within 10 working days"),
            concept("c_dir", "ctx_app", "Giám đốc Khối QTTC", "The Director of Finance approves spending above the cap", type="body")]:
        store.concepts[c.id] = c
    return store


ROUTE_TO_ENT = {"ctx_exp": 0.9, "ctx_app": 0.05, "ctx_ent": 0.8, "ctx_adv": 0.1, "c_limit": 0.8, "c_exc": 0.1}


def search(store, decider, embedder=None, text="how much can we spend on entertaining clients?", **query):
    searcher = Searcher(store, decider, embedder, clock=lambda: NOW, **query.pop("searcher", {}))
    return searcher, searcher.search(Query(scope="finance", text=text, **query))


# --- routing and judging ---

def test_the_query_is_routed_down_the_tree_and_the_best_concept_comes_first():
    decider = TableDecider(ROUTE_TO_ENT)
    searcher, hits = search(world(), decider, hops=0)
    assert [h.evidence_id for h in hits] == ["e_c_limit"]                    # c_exc scored 0.1, under min_score 0.2
    hit = hits[0]
    assert hit.path == ["query", "c_limit", "pg://finance/D1#e_c_limit"] and hit.score == 0.8
    assert hit.context_path == ["Chi phí", "Tiếp khách"] and hit.address == "pg://finance/D1#e_c_limit"
    stats = searcher.last_stats
    assert stats.routed_contexts == ["ctx_exp", "ctx_ent"] and stats.judged_contexts == ["ctx_ent"]
    assert stats.decider_calls == 3                                          # top level, the children of Chi phi, the judging
    assert [instructions.split()[0] for _, instructions in decider.calls] == ["Choose", "Choose", "Choose"]


def test_only_children_above_min_route_are_followed_and_the_beam_limits_them():
    table = {"ctx_exp": 0.5, "ctx_app": 0.4, "ctx_ent": 0.6, "ctx_adv": 0.3, "c_limit": 0.7, "c_dir": 0.6}
    searcher, hits = search(world(), TableDecider(table))
    assert set(searcher.last_stats.routed_contexts) == {"ctx_exp", "ctx_app", "ctx_ent", "ctx_adv"}
    narrow = Searcher(world(), TableDecider(table), config=SearchConfig(beam=1), clock=lambda: NOW)
    narrow.search(Query(scope="finance", text="q"))
    assert narrow.last_stats.routed_contexts == ["ctx_exp", "ctx_ent"]       # one child per level


def test_a_concept_below_min_score_is_not_returned_and_none_of_these_gives_nothing():
    _, hits = search(world(), TableDecider({"ctx_exp": 0.9, "ctx_ent": 0.9, "c_limit": 0.15, "c_exc": 0.1}))
    assert hits == []
    _, hits = search(world(), TableDecider({}, other=0.9))                    # nothing fits anywhere
    assert hits == []


# --- entry by cosine, the collapsed-tree rescue ---

def test_a_wrong_turn_at_the_top_is_rescued_by_an_entry_context():
    wrong_turn = {"ctx_app": 0.9, "ctx_exp": 0.05, "c_limit": 0.8, "c_dir": 0.1}
    text = "entertaining guests spending cap per guest"
    _, without = search(world(), TableDecider(wrong_turn), text=text)
    assert "e_c_limit" not in {h.evidence_id for h in without}               # routed to Phe duyet only
    embedder = HashEmbedder(256)
    searcher, with_entry = search(world(), TableDecider(wrong_turn), embedder, text=text)
    assert "ctx_ent" in searcher.last_stats.entry_contexts
    assert with_entry[0].evidence_id == "e_c_limit"


def test_entry_contexts_are_taken_within_one_depth_at_a_time():
    searcher, _ = search(world(), TableDecider(), HashEmbedder(256), text="advance settled",
                         searcher={"config": SearchConfig(per_depth=1, entry_concepts=0)})
    entry = searcher.last_stats.entry_contexts
    depth_one = [c for c in entry if c in ("ctx_exp", "ctx_app")]
    depth_two = [c for c in entry if c in ("ctx_ent", "ctx_adv")]
    assert len(depth_one) <= 1 and len(depth_two) <= 1 and "ctx_adv" in depth_two


def test_stored_vectors_are_used_only_from_the_same_space():
    embedder = HashEmbedder(256)
    store = world()
    for c in store.concepts.values():
        c.embedding, c.embedding_model = embedder.embed([f"{c.title}. {c.description}"])[0], embedder.model
    store.concepts["c_adv"].embedding_model = "another/model"                # this one must be embedded again
    searcher = Searcher(store, TableDecider(), embedder, clock=lambda: NOW)
    query = Query(scope="finance", text="advance")

    before = len(embedder.calls)
    searcher.search(query)
    document_texts = [t for texts, kind in embedder.calls[before:] if kind == "document" for t in texts]
    concept_texts = [t for t in document_texts if t.startswith(("định mức", "chi vượt", "mức tạm", "hoàn ứng", "Giám đốc"))]
    assert concept_texts == ["mức tạm ứng. Cash advance is limited to 5 million dong per vehicle per month"]

    before = len(embedder.calls)
    searcher.search(query)                                                   # remembered by the searcher: only the query is embedded
    assert [kind for _, kind in embedder.calls[before:]] == ["query"]


def test_concepts_without_a_registered_context_are_still_found():
    store = world(contexts=[])                                                # no contexts at all
    searcher, hits = search(store, TableDecider({"c_adv": 0.7}))
    assert [h.evidence_id for h in hits] == ["e_c_adv"] and searcher.last_stats.judged_contexts == ["__unplaced__"]


# --- hops ---

def hop_world():
    return world(), Ontology.from_yaml("""
types: { limit: {description: l}, rule: {description: r}, body: {description: b} }
relations:
  EXCEPTION_OF: { description: e, from: [rule], to: [limit] }
  APPROVED_BY: { description: a, from: [rule], to: [body] }
""")


def test_a_hop_follows_relations_in_both_directions_with_a_decayed_score():
    store, ontology = hop_world()
    _, hits = search(store, TableDecider(ROUTE_TO_ENT), hops=1, searcher={"ontology": ontology})
    by_id = {h.evidence_id: h for h in hits}
    assert set(by_id) == {"e_c_limit", "e_c_exc"}
    assert by_id["e_c_exc"].path == ["query", "c_limit", "~EXCEPTION_OF", "c_exc", "pg://finance/D1#e_c_exc"]
    assert by_id["e_c_exc"].score == pytest.approx(0.8 * 0.8)
    _, none = search(store, TableDecider(ROUTE_TO_ENT), hops=0, searcher={"ontology": ontology})
    assert [h.evidence_id for h in none] == ["e_c_limit"]


def test_two_hops_reach_further_and_no_concept_is_visited_twice():
    store, ontology = hop_world()
    _, hits = search(store, TableDecider(ROUTE_TO_ENT), hops=2, searcher={"ontology": ontology})
    paths = {h.evidence_id: h.path for h in hits}
    assert paths["e_c_dir"] == ["query", "c_limit", "~EXCEPTION_OF", "c_exc", "APPROVED_BY", "c_dir", "pg://finance/D1#e_c_dir"]
    assert len(hits) == len(set(h.evidence_id for h in hits)) == 3
    with pytest.raises(ValueError):
        Query(scope="finance", text="q", hops=3)                              # the model itself caps hops at 2


def test_relation_types_and_the_ontology_decide_what_is_followed():
    store, ontology = hop_world()
    store.concepts["c_exc"].relations.append(Relation(type="MENTIONS", target="c_adv", unit="D1"))
    table = ROUTE_TO_ENT | {"ctx_adv": 0.1}
    _, declared = search(store, TableDecider(table), hops=2, searcher={"ontology": ontology})
    assert "e_c_adv" not in {h.evidence_id for h in declared}                # MENTIONS is not declared: not followed
    _, named = search(store, TableDecider(table), hops=2, relation_types=["EXCEPTION_OF", "MENTIONS"],
                      searcher={"ontology": ontology})
    assert "e_c_adv" in {h.evidence_id for h in named} and "e_c_dir" not in {h.evidence_id for h in named}


def test_fanout_caps_each_hop_and_unserved_targets_are_not_followed():
    store, ontology = hop_world()
    store.concepts["c_limit"].relations.append(Relation(type="APPROVED_BY", target="c_missing", unit="D1"))
    store.concepts["c_limit"].relations.append(Relation(type="APPROVED_BY", target="c_dir", unit="D1", weight=0.5))
    _, hits = search(store, TableDecider(ROUTE_TO_ENT), hops=1, fanout=1, searcher={"ontology": ontology})
    assert {h.evidence_id for h in hits} == {"e_c_limit", "e_c_exc"}         # one neighbour: the heavier link; c_missing never


# --- what may be served ---

def served(store, **query):
    _, hits = search(store, TableDecider({"c_limit": 0.9, "ctx_exp": 0.9, "ctx_ent": 0.9}), hops=0, **query)
    return {h.evidence_id for h in hits}


def test_draft_deprecated_and_stale_concepts_are_not_served():
    for kwargs in ({"status": "draft"}, {"status": "deprecated"}, {"stale_after": NOW - timedelta(seconds=1)}):
        store = world()
        store.concepts["c_limit"] = concept("c_limit", "ctx_ent", "định mức tiếp khách", "Entertaining cap", **kwargs)
        assert served(store) == set(), kwargs
    store = world()
    store.concepts["c_limit"] = concept("c_limit", "ctx_ent", "x", "Entertaining cap", stale_after=NOW + timedelta(days=1))
    assert served(store) == {"e_c_limit"}


def test_a_validity_instant_is_checked_against_the_query_time():
    store = world()
    store.concepts["c_limit"] = concept("c_limit", "ctx_ent", "x", "Entertaining cap", stale_after=NOW + timedelta(days=1))
    assert served(store, now=NOW + timedelta(days=2)) == set()               # the document expires between two calls


def test_access_labels_are_applied_to_concepts_before_anything_is_returned():
    store = world()
    store.concepts["c_limit"] = concept("c_limit", "ctx_ent", "x", "Entertaining cap", labels=["confidential"])
    assert served(store, access_filter=[]) == set()
    assert served(store, access_filter=["internal"]) == set()
    assert served(store, access_filter=["confidential"]) == {"e_c_limit"}
    assert served(store) == {"e_c_limit"}                                    # no filter: nothing is judged here


def test_a_concept_with_one_uncleared_source_is_hidden_as_a_whole():
    store = world()
    c = concept("c_limit", "ctx_ent", "x", "Entertaining cap", labels=["internal"])
    c.evidence.append(evidence("e_second", unit="D2", labels=["secret"]))
    store.concepts["c_limit"] = c
    assert served(store, access_filter=["internal"]) == set()                # its text may come from the secret source


def test_the_minimum_trust_tier_and_facets_filter_hard():
    store = world()
    store.concepts["c_limit"] = concept("c_limit", "ctx_ent", "x", "Entertaining cap", verified=[HUMAN], extra={"group": "policy"})
    searcher = Searcher(store, TableDecider({"c_limit": 0.9, "ctx_exp": 0.9, "ctx_ent": 0.9}), min_trust="human", clock=lambda: NOW)
    assert {h.evidence_id for h in searcher.search(Query(scope="finance", text="q"))} == {"e_c_limit"}    # human-verified only
    assert served(world(), facets={"type": ["rule"]}) == set()               # c_limit is a limit
    assert served(world(), facets={"type": ["limit", "rule"]}) == {"e_c_limit"}
    assert served(world(), facets={"context": ["ctx_exp"]}) == {"e_c_limit"}  # an ancestor context matches
    assert served(world(), facets={"context": ["ctx_app"]}) == set()
    assert served(store, facets={"group": ["policy"]}) == {"e_c_limit"} and served(store, facets={"group": ["hr"]}) == set()


# --- resolving ---

class StubResolver:
    scheme = "pg"

    def __init__(self, answers):
        self.answers, self.asked = answers, []

    def resolve_many(self, evidence, timeout_s, with_content=False):
        self.asked.append(([e.id for e in evidence], with_content))
        return {e.id: self.answers[e.id] for e in evidence if e.id in self.answers}


def test_resolving_drops_stale_evidence_and_keeps_unconfirmed_hits():
    store = world()
    resolver = StubResolver({"e_c_limit": Resolution(status="confirmed", content="Định mức 2 triệu"),
                             "e_c_exc": Resolution(status="stale"), "e_c_dir": Resolution(status="unconfirmed")})
    table = ROUTE_TO_ENT | {"c_exc": 0.5}
    _, hits = search(store, TableDecider(table), resolve=True, hops=1, searcher={"resolvers": {"pg": resolver}})
    by_id = {h.evidence_id: h for h in hits}
    assert "e_c_exc" not in by_id                                             # stale: dropped (invariant 3)
    assert by_id["e_c_limit"].resolution == "confirmed" and by_id["e_c_limit"].content == "Định mức 2 triệu"
    assert resolver.asked and resolver.asked[0][1] is True                    # one batch, with content


def test_without_a_resolver_for_the_scheme_the_hit_is_returned_unresolved():
    _, hits = search(world(), TableDecider(ROUTE_TO_ENT), resolve=True)
    assert hits and hits[0].resolution is None and hits[0].content is None


# --- failures and edge cases ---

def test_a_failed_routing_call_is_skipped_but_the_search_continues_through_entry_contexts():
    decider = TableDecider(ROUTE_TO_ENT, fail=lambda keys: "ctx_exp" in keys)  # the top-level pick fails
    searcher, hits = search(world(), decider, HashEmbedder(256), text="entertaining guests spending cap per guest")
    assert searcher.last_stats.errors and hits and hits[0].evidence_id == "e_c_limit"


def test_when_every_decider_call_fails_the_error_is_raised():
    with pytest.raises(DecisionError, match="every decider call failed"):
        search(world(), TableDecider(fail=lambda keys: True))


def test_a_query_without_text_is_refused_and_an_empty_scope_gives_no_hits():
    with pytest.raises(ValueError, match="needs text"):
        Searcher(world(), TableDecider()).search(Query(scope="finance", text="  "))
    assert Searcher(InMemoryStore(), TableDecider()).search(Query(scope="finance", text="anything")) == []


def test_other_scopes_are_never_searched():
    store = world()
    store.concepts["c_other"] = concept("c_other", "ctx_ent", "x", "y").model_copy(update={"scope": "hr"})
    assert "e_c_other" not in served(store)


def test_the_async_entry_point_matches_the_sync_one():
    import asyncio
    searcher = Searcher(world(), TableDecider(ROUTE_TO_ENT), clock=lambda: NOW)
    query = Query(scope="finance", text="q")
    assert asyncio.run(searcher.asearch(query)) == Searcher(world(), TableDecider(ROUTE_TO_ENT), clock=lambda: NOW).search(query)


# --- option sets for deciders that set questions up in advance ---

def test_option_sets_cover_every_question_a_search_asks():
    from decision import PickSpec
    store = world()
    decider = TableDecider({**ROUTE_TO_ENT, "ctx_app": 0.5})
    searcher = Searcher(store, decider, clock=lambda: NOW)
    specs = searcher.option_sets("finance")
    prepared = {(frozenset(o.key for o in s.options), s.instructions) for s in specs}
    searcher.search(Query(scope="finance", text="q", hops=0))
    asked = {(frozenset(keys), instructions) for keys, instructions in decider.calls}
    assert asked and asked <= prepared                                       # nothing the search asked was unprepared
    assert len(specs) == 5 and all(isinstance(s, PickSpec) for s in specs)   # top level, the children of Chi phi, and the three member sets


def test_prepare_hands_the_sets_to_a_decider_that_wants_them():
    class Preparing(TableDecider):
        prepared = None

        def prepare(self, specs):
            self.prepared = list(specs)

    decider = Preparing()
    searcher = Searcher(world(), decider, clock=lambda: NOW)
    assert searcher.prepare("finance") == len(decider.prepared) and decider.prepared
    assert Searcher(world(), TableDecider(), clock=lambda: NOW).prepare("finance") > 0    # a decider without prepare: no error


# --- end to end with no model ---

def test_a_lexical_decider_and_hash_embedder_find_the_right_concept():
    searcher = Searcher(world(), LexicalDecider(), HashEmbedder(256), clock=lambda: NOW)
    hits = searcher.search(Query(scope="finance", text="An advance must be settled within 10 working days"))
    assert hits[0].evidence_id == "e_c_settle" and hits[0].context_path == ["Chi phí", "Tạm ứng"]
    assert all(h.path[0] == "query" and h.evidence_id for h in hits)         # invariant 15
