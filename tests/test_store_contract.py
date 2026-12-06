"""The contract every GraphStore must meet. It is run on each store listed in the `store` fixture below.

The rules come from docs/INTERFACE.md ("Contribution and ownership") and from the interface itself: `apply`,
`drop_unit`, `versions`, `pinned`, `known_types` and `registry`, plus `concepts_in(scope)`, which search reads and the
tests use to look at what was stored. The in-memory store is the reference, and the LadybugDB store has to pass the
same tests, so that the two behave the same way. `search` and `export` are not part of this contract.

A unit owns the evidence and relations it contributed, not the concepts. Applying a contribution:
  1. removes this unit's evidence for the replaced passages (all of them when `replaces` is None), and the relations
     that lose all their evidence; relations with no evidence are re-sent every time, so they are always replaced;
  2. restamps all of the unit's evidence with the contribution's access labels and `stale_after`;
  3. merges in the new concepts: evidence, words, relations and verifications are added, and the text of a `human:`
     actor wins, otherwise the newest `generated.at`;
  4. checks each concept left without evidence: deleted, or `deprecated` when a `human:` actor verified it.
"""
import importlib.util
from datetime import datetime, timedelta

import pytest

from core.model import (Actorstamp, Concept, Context, ContextChoice, Contribution, DocVersion, Evidence,
                        Relation, Word)
from core.validity import DEFAULT_TZ
from stores.memory import InMemoryStore

HAS_LADYBUG = importlib.util.find_spec("ladybug") is not None

T0 = datetime(2026, 1, 1, 9, 0, tzinfo=DEFAULT_TZ)
T1 = T0 + timedelta(days=1)
SCOPE = "finance"
MACHINE = Actorstamp(by="llm-okf/test", at=T0)
HUMAN = Actorstamp(by="human:admin", at=T0)


@pytest.fixture(params=["memory", pytest.param("ladybug", marks=pytest.mark.skipif(
    not HAS_LADYBUG, reason="ladybug is not installed in this environment")), "flight"])
def store(request, tmp_path):
    """Every test in this file runs on each store listed here: in memory, on an embedded Ladybug file, and on a
    Ladybug Flight server that is written to over the network (skipped when the server binary, with the
    `transaction` action, is not found; see tests/flight_server.py)."""
    if request.param == "memory":
        yield InMemoryStore()
    elif request.param == "ladybug":
        from stores.ladybug import LadybugStore
        database = LadybugStore(tmp_path / "db")
        yield database
        # Edges are derived from the relation rows, so after whatever a test did they must equal the rows. Checking it
        # here turns every scenario in this file into an edge-consistency test.
        problems = database.check_edges(SCOPE) + database.check_edges("hr")
        database.close()
        assert problems == [], problems
    else:
        pytest.importorskip("pyarrow")
        from flight_server import start_server, stop_server
        from stores.ladybug_flight import LadybugFlightStore
        login = {"authorization": "Bearer contract-write-token"}           # the writes below also prove the login works
        process, uri = start_server(tmp_path / "index.lbdb", "--write-token", "contract-write-token",
                                    needs_transaction=True, headers=login)
        database = LadybugFlightStore(uri, read_only=False, headers=login)
        try:
            yield database
            problems = database.check_edges(SCOPE) + database.check_edges("hr")
        finally:
            database.close()
            stop_server(process)
        assert problems == [], problems


# ---------------------------------------------------------------------------------------------------- builders

def ev(eid: str, unit: str = "D1", passage: str = "p1", labels=(), stale_after=None, scope: str = SCOPE) -> Evidence:
    return Evidence(id=eid, resource=f"pg://{scope}/{unit}#{eid}", passage=passage, start=0, length=10,
                    fingerprint=f"fp-{eid}", unit=unit, access_labels=list(labels), stale_after=stale_after)


def rel(target: str, type: str = "APPLIES_TO", unit: str = "D1", evidence_ids=()) -> Relation:
    return Relation(type=type, target=target, unit=unit, evidence_ids=list(evidence_ids))


def cpt(cid: str, *evidence: Evidence, scope: str = SCOPE, type: str = "limit", description: str = "d",
        by: Actorstamp = MACHINE, relations=(), verified=(), words=(), context: str = "ctx_a", **fields) -> Concept:
    return Concept(id=cid, scope=scope, path=f"/{scope}/{cid}", type=type, context=context, title=f"title {cid}",
                   description=description, evidence=list(evidence), generated=by, relations=list(relations),
                   verified=list(verified), words=list(words), **fields)


def contribution(*concepts: Concept, unit: str = "D1", scope: str = SCOPE, replaces=None, labels=(), stale_after=None,
                 contexts=(), choices=(), version: str = "v1") -> Contribution:
    return Contribution(scope=scope, unit=unit, version=DocVersion(file=version, metadata="m", passages="p"),
                        replaces=replaces, access_labels=list(labels), stale_after=stale_after,
                        concepts=list(concepts), contexts=list(contexts), choices=list(choices))


def stored(store, scope: str = SCOPE) -> dict[str, Concept]:
    return {c.id: c for c in store.concepts_in(scope)}


def evidence_ids(store, cid: str, scope: str = SCOPE) -> set[str]:
    return {e.id for e in stored(store, scope)[cid].evidence}


# ------------------------------------------------------------------------------------- creating and reading back

def test_a_new_concept_is_stored_with_its_evidence_and_relations(store):
    store.apply(contribution(cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])])))
    got = stored(store)["c1"]
    assert [e.id for e in got.evidence] == ["e1"] and [(r.type, r.target) for r in got.relations] == [("APPLIES_TO", "c2")]
    assert store.known_types(SCOPE) == {"c1": "limit"}


def test_everything_a_concept_and_a_context_hold_comes_back_unchanged(store):
    """Dates keep their time zone, text keeps its diacritics, nested values stay nested, vectors stay close."""
    concept = cpt("c1", ev("e1", labels=["Công khai nội bộ"], stale_after=T1), description="Định mức tiếp khách: 15 triệu/tháng",
                  words=[Word(text="tiếp khách", kind="document", generated=MACHINE),
                         Word(text="đãi khách", kind="user", generated=HUMAN)],
                  verified=[HUMAN], body="Nội dung [^e1]", embedding=[0.25, -0.5, 0.125, 1.0], embedding_model="litert/x",
                  resource="pg://finance/D1#e1", extra={"group": ["policy", "hr"], "owner": {"name": "Phòng Tài chính"}})
    context = Context(id="ctx_a", scope=SCOPE, parent=None, label="Tiếp khách", description="Hạn mức tiếp khách",
                      metadata_seen={"topics": ["chi phí", "tiếp khách"], "section": ["Điều 5"]},
                      embedding=[0.5, 0.5, -0.5, 0.5], embedding_model="litert/x", status="draft", created_at=T0)
    store.apply(contribution(concept, contexts=[context], labels=["Công khai nội bộ"], stale_after=T1))

    got, got_context = stored(store)["c1"], store.registry(SCOPE).get("ctx_a")
    assert got.embedding == pytest.approx(concept.embedding, rel=1e-6)
    assert got_context.embedding == pytest.approx(context.embedding, rel=1e-6)
    assert got.model_copy(update={"embedding": None}) == concept.model_copy(update={"embedding": None})
    assert got_context.model_copy(update={"embedding": None}) == context.model_copy(update={"embedding": None})


def test_the_store_keeps_its_own_copy_of_what_it_was_given(store):
    """Changing the objects after `apply` must not change what is stored."""
    concept = cpt("c1", ev("e1"), relations=[rel("c2", evidence_ids=["e1"])], words=[Word(text="a", kind="document", generated=MACHINE)])
    context = Context(id="ctx_a", scope=SCOPE, label="Chi phí", metadata_seen={"topics": ["x"]}, created_at=T0)
    store.apply(contribution(concept, contexts=[context]))
    concept.relations.append(rel("c9"))
    concept.words.append(Word(text="b", kind="document", generated=MACHINE))
    concept.evidence[0].access_labels.append("leak")
    context.metadata_seen["topics"].append("leak")
    got = stored(store)["c1"]
    assert len(got.relations) == 1 and len(got.words) == 1 and got.evidence[0].access_labels == []
    assert store.registry(SCOPE).get("ctx_a").metadata_seen == {"topics": ["x"]}


def test_applying_the_same_contribution_twice_changes_nothing(store):
    contribution_ = contribution(cpt("c1", ev("e1"), ev("e2", passage="p2"), relations=[rel("c2", evidence_ids=["e1"])]),
                                 choices=[ContextChoice(passage_fingerprint="p1", metadata_version="m", word="w",
                                                        context="ctx_a", generated=MACHINE)])
    store.apply(contribution_)
    once = (stored(store), store.versions(SCOPE), store.pinned(SCOPE, "D1"))
    store.apply(contribution_)
    assert (stored(store), store.versions(SCOPE), store.pinned(SCOPE, "D1")) == once


# ------------------------------------------------------------------------------------------------------ scopes

def test_scopes_are_kept_apart(store):
    # Concept ids are hashes that include the scope, so two scopes never share one; the ids here differ for that reason.
    store.apply(contribution(cpt("c1", ev("e1"))))
    store.apply(contribution(cpt("h1", ev("e1", scope="hr"), scope="hr", type="rule"), scope="hr"))
    assert set(stored(store)) == {"c1"} and set(stored(store, "hr")) == {"h1"}
    assert store.known_types(SCOPE) == {"c1": "limit"} and store.known_types("hr") == {"h1": "rule"}
    store.drop_unit("hr", "D1")
    assert set(stored(store)) == {"c1"} and stored(store, "hr") == {} and set(store.versions(SCOPE)) == {"D1"}
    assert store.known_types("nowhere") == {} and store.versions("nowhere") == {} and store.pinned("nowhere", "D1") == []


def test_a_context_from_another_scope_is_refused_and_nothing_is_stored(store):
    """`apply` is atomic: a contribution that cannot be applied leaves the store exactly as it was."""
    foreign = Context(id="ctx_x", scope="hr", label="Nhân sự", created_at=T0)
    with pytest.raises(ValueError):
        store.apply(contribution(cpt("c1", ev("e1")), contexts=[foreign]))
    assert stored(store) == {} and store.versions(SCOPE) == {} and store.pinned(SCOPE, "D1") == []


# ------------------------------------------------------------------------- step 1: what a unit removes and keeps

def test_reapplying_a_unit_replaces_all_of_its_evidence_and_deletes_concepts_that_lose_it(store):
    store.apply(contribution(cpt("old", ev("e1")), cpt("kept", ev("e2"))))
    store.apply(contribution(cpt("kept", ev("e3")), cpt("new", ev("e4"))))          # replaces=None: the whole unit
    assert set(stored(store)) == {"kept", "new"} and evidence_ids(store, "kept") == {"e3"}


def test_replacing_some_passages_leaves_the_evidence_of_the_others_alone(store):
    store.apply(contribution(cpt("both", ev("e1", passage="p1"), ev("e2", passage="p2")), cpt("only_p1", ev("e3", passage="p1"))))
    store.apply(contribution(replaces=["p1"]))
    assert set(stored(store)) == {"both"} and evidence_ids(store, "both") == {"e2"}      # "only_p1" lost its last evidence


def test_a_concept_shared_by_two_units_keeps_the_other_units_evidence(store):
    store.apply(contribution(cpt("shared", ev("e1", unit="D1")), unit="D1"))
    store.apply(contribution(cpt("shared", ev("e2", unit="D2")), unit="D2"))
    assert evidence_ids(store, "shared") == {"e1", "e2"}
    store.apply(contribution(unit="D1"))                                              # D1 now contributes nothing
    assert evidence_ids(store, "shared") == {"e2"}
    store.drop_unit(SCOPE, "D2")
    assert "shared" not in stored(store)


def test_a_relation_goes_when_all_its_evidence_goes_and_stays_while_some_is_left(store):
    store.apply(contribution(cpt("c1", ev("e1", passage="p1"), ev("e2", passage="p2"),
                                 relations=[rel("a", evidence_ids=["e1"]), rel("b", evidence_ids=["e1", "e2"]),
                                            rel("c", evidence_ids=["e2"])])))
    store.apply(contribution(replaces=["p1"]))                                        # e1 goes, e2 stays
    assert {r.target for r in stored(store)["c1"].relations} == {"b", "c"}            # "a" lost all of its evidence


def test_relations_without_evidence_are_always_replaced_and_other_units_relations_are_untouched(store):
    structural = rel("s", type="PART_OF")                                             # from the database, no evidence
    store.apply(contribution(cpt("c1", ev("e1"), relations=[structural, rel("t", evidence_ids=["e1"])])))
    store.apply(contribution(cpt("c1", ev("e2", unit="D2"), relations=[rel("u", unit="D2", evidence_ids=["e2"])]), unit="D2"))
    store.apply(contribution(replaces=[]))                                            # D1 again, replacing no passage
    assert {(r.target, r.unit) for r in stored(store)["c1"].relations} == {("t", "D1"), ("u", "D2")}


# ---------------------------------------------------------------------------------------- step 2: restamping

def test_a_metadata_change_reaches_evidence_whose_text_did_not_change(store):
    store.apply(contribution(cpt("c1", ev("e1", unit="D1"), ev("e2", unit="D2")), labels=["internal"], stale_after=T1))
    store.apply(contribution(replaces=[], labels=["secret"], stale_after=None))
    by_id = {e.id: e for e in stored(store)["c1"].evidence}
    assert by_id["e1"].access_labels == ["secret"] and by_id["e1"].stale_after is None     # restamped
    assert by_id["e2"].unit == "D2"                                                        # D2 was never D1's to restamp


def test_new_and_kept_evidence_are_restamped_together(store):
    store.apply(contribution(cpt("c1", ev("e1", passage="p1")), labels=["old"]))
    store.apply(contribution(cpt("c1", ev("e2", passage="p2")), replaces=["p2"], labels=["new"], stale_after=T1))
    assert {(e.id, tuple(e.access_labels), e.stale_after) for e in stored(store)["c1"].evidence} == {
        ("e1", ("new",), T1), ("e2", ("new",), T1)}


# ----------------------------------------------------------------------------------------------- step 3: merging

def test_merging_adds_evidence_words_relations_and_verifications_without_duplicates(store):
    word = Word(text="tiếp khách", kind="document", generated=MACHINE)
    store.apply(contribution(cpt("c1", ev("e1"), words=[word], relations=[rel("x", evidence_ids=["e1"])]), unit="D1"))
    store.apply(contribution(cpt("c1", ev("e2", unit="D2"), words=[word, Word(text="đãi khách", kind="user", generated=HUMAN)],
                                 relations=[rel("x", unit="D2", evidence_ids=["e2"]), rel("y", unit="D2", evidence_ids=["e2"])],
                                 verified=[HUMAN]), unit="D2"))
    store.apply(contribution(cpt("c1", ev("e2", unit="D2"), verified=[HUMAN]), unit="D2", replaces=[]))
    got = stored(store)["c1"]
    assert evidence_ids(store, "c1") == {"e1", "e2"}
    assert sorted(w.text for w in got.words) == ["tiếp khách", "đãi khách"]
    assert sorted((r.target, r.unit) for r in got.relations) == [("x", "D1"), ("x", "D2"), ("y", "D2")]
    assert got.verified == [HUMAN]


def test_when_two_units_disagree_the_newest_machine_text_wins(store):
    store.apply(contribution(cpt("c1", ev("e1"), description="older", embedding=[1.0, 0.0], embedding_model="m"), unit="D1"))
    newer = Actorstamp(by="llm-okf/test", at=T1)
    store.apply(contribution(cpt("c1", ev("e2", unit="D2"), description="newer", by=newer, embedding=[0.0, 1.0],
                                 embedding_model="m"), unit="D2"))
    got = stored(store)["c1"]
    assert got.description == "newer" and got.generated == newer
    assert got.embedding == pytest.approx([0.0, 1.0])                                  # the vector goes with the winning text
    store.apply(contribution(cpt("c1", ev("e1"), description="older again", by=MACHINE), unit="D1"))
    assert stored(store)["c1"].description == "newer"                                  # an older stamp never wins back


def test_a_human_authored_text_beats_a_newer_machine_text(store):
    store.apply(contribution(cpt("c1", ev("e1"), description="written by a person", by=HUMAN), unit="D1"))
    newer_machine = Actorstamp(by="llm-okf/test", at=T1)
    store.apply(contribution(cpt("c1", ev("e2", unit="D2"), description="machine, newer", by=newer_machine), unit="D2"))
    assert stored(store)["c1"].description == "written by a person"
    newer_human = Actorstamp(by="human:other", at=T1)
    store.apply(contribution(cpt("c1", ev("e3", unit="D3"), description="a later human edit", by=newer_human), unit="D3"))
    assert stored(store)["c1"].description == "a later human edit"                     # between humans, the newest wins


# ------------------------------------------------------------------- step 4: a concept left without evidence

def test_a_concept_without_evidence_is_deleted_unless_a_human_verified_it(store):
    store.apply(contribution(cpt("machine", ev("e1")), cpt("checked", ev("e2"), verified=[HUMAN])))
    store.apply(contribution())                                                         # the unit now holds nothing
    assert "machine" not in stored(store)
    kept = stored(store)["checked"]
    assert kept.status == "deprecated" and kept.evidence == []


def test_dropping_a_unit_follows_the_same_rule(store):
    store.apply(contribution(cpt("machine", ev("e1")), cpt("checked", ev("e2"), verified=[HUMAN]), cpt("shared", ev("e3"))))
    store.apply(contribution(cpt("shared", ev("e4", unit="D2")), unit="D2"))
    store.drop_unit(SCOPE, "D1")
    assert set(stored(store)) == {"checked", "shared"} and stored(store)["checked"].status == "deprecated"
    assert evidence_ids(store, "shared") == {"e4"}


def test_a_redirect_left_by_a_merge_is_not_deleted_for_having_no_evidence(store):
    store.apply(contribution(cpt("old", ev("e1"), status="deprecated", merged_into="new")))
    store.apply(contribution())
    assert stored(store)["old"].merged_into == "new"


# ------------------------------------------------------------------------------------------------ drop_unit

def test_dropping_a_unit_removes_its_version_and_pins_and_nothing_of_the_others(store):
    choice = lambda p: ContextChoice(passage_fingerprint=p, metadata_version="m", word="w", context="ctx_a", generated=MACHINE)
    store.apply(contribution(cpt("a", ev("e1")), unit="D1", choices=[choice("p1")]))
    store.apply(contribution(cpt("b", ev("e2", unit="D2")), unit="D2", choices=[choice("p9")]))
    store.drop_unit(SCOPE, "D1")
    assert set(store.versions(SCOPE)) == {"D2"} and store.pinned(SCOPE, "D1") == [] and len(store.pinned(SCOPE, "D2")) == 1
    assert set(stored(store)) == {"b"}


def test_dropping_a_unit_that_was_never_applied_is_not_an_error(store):
    store.drop_unit(SCOPE, "never")
    assert stored(store) == {} and store.versions(SCOPE) == {}


# ------------------------------------------------------------------------------------------- pinned choices

def choice(passage: str, word: str = "định mức", context: str = "ctx_a", metadata: str = "m1") -> ContextChoice:
    return ContextChoice(passage_fingerprint=passage, metadata_version=metadata, word=word, context=context, generated=MACHINE)


def test_pinned_choices_come_back_as_they_were_given(store):
    store.apply(contribution(cpt("c1", ev("e1")), choices=[choice("p1", "định mức", "ctx_a"), choice("p1", "Tổng Giám đốc", "ctx_b")]))
    assert {(c.passage_fingerprint, c.word, c.context, c.metadata_version) for c in store.pinned(SCOPE, "D1")} == {
        ("p1", "định mức", "ctx_a", "m1"), ("p1", "Tổng Giám đốc", "ctx_b", "m1")}
    assert store.pinned(SCOPE, "D2") == []


def test_one_choice_per_passage_and_word_and_words_are_compared_without_case(store):
    store.apply(contribution(cpt("c1", ev("e1")), choices=[choice("p1", "Định mức", "ctx_a"), choice("p1", "ĐỊNH MỨC", "ctx_b")]))
    assert [(c.context) for c in store.pinned(SCOPE, "D1")] == ["ctx_b"]                # the later one replaced the earlier


def test_a_new_contribution_replaces_the_pins_of_the_passages_it_replaces_and_keeps_the_rest(store):
    store.apply(contribution(cpt("c1", ev("e1", passage="p1"), ev("e2", passage="p2")),
                             choices=[choice("p1", context="ctx_old"), choice("p2", context="ctx_keep")]))
    store.apply(contribution(cpt("c1", ev("e3", passage="p1")), replaces=["p1"], choices=[choice("p1", context="ctx_new")]))
    assert {(c.passage_fingerprint, c.context) for c in store.pinned(SCOPE, "D1")} == {("p1", "ctx_new"), ("p2", "ctx_keep")}
    store.apply(contribution(cpt("c1", ev("e4", passage="p3")), choices=[choice("p3", context="ctx_all")]))      # whole unit
    assert {(c.passage_fingerprint, c.context) for c in store.pinned(SCOPE, "D1")} == {("p3", "ctx_all")}


# ----------------------------------------------------------------------------------------- document versions

def test_versions_follow_the_last_contribution_of_each_unit(store):
    store.apply(contribution(cpt("a", ev("e1")), unit="D1", version="v1"))
    store.apply(contribution(cpt("b", ev("e2", unit="D2")), unit="D2", version="v1"))
    store.apply(contribution(cpt("a", ev("e5")), unit="D1", version="v2"))
    assert {u: v.file for u, v in store.versions(SCOPE).items()} == {"D1": "v2", "D2": "v1"}
    assert store.versions(SCOPE)["D1"] == DocVersion(file="v2", metadata="m", passages="p")


# --------------------------------------------------------------------------------------------- known_types

def test_known_types_lists_every_concept_of_the_scope_and_follows_deletion(store):
    store.apply(contribution(cpt("limit1", ev("e1"), type="limit"), cpt("rule1", ev("e2"), type="rule", status="draft"),
                             cpt("body1", ev("e3", passage="p2"), type="body")))
    assert store.known_types(SCOPE) == {"limit1": "limit", "rule1": "rule", "body1": "body"}     # drafts included
    store.apply(contribution(replaces=["p2"]))
    assert store.known_types(SCOPE) == {"limit1": "limit", "rule1": "rule"}


# ---------------------------------------------------------------------------------------------- registry

def test_contexts_are_added_to_the_scopes_registry_as_a_tree(store):
    top = Context(id="ctx_top", scope=SCOPE, label="Chi phí", created_at=T0)
    child = Context(id="ctx_child", scope=SCOPE, parent="ctx_top", label="Tiếp khách", description="d", created_at=T0)
    store.apply(contribution(cpt("c1", ev("e1")), contexts=[top, child]))
    registry = store.registry(SCOPE)
    assert [c.id for c in registry.children(None)] == ["ctx_top"] and [c.id for c in registry.children("ctx_top")] == ["ctx_child"]
    assert registry.path("ctx_child") == ["Chi phí", "Tiếp khách"] and registry.depth("ctx_child") == 2
    assert list(store.registry("other").children(None)) == []


def test_an_existing_context_is_not_overwritten_by_a_later_contribution(store):
    """Ids are permanent and an admin may have renamed or described a context since: the first one stands."""
    store.apply(contribution(cpt("c1", ev("e1")), contexts=[Context(id="ctx_a", scope=SCOPE, label="Original", created_at=T0)]))
    store.apply(contribution(cpt("c2", ev("e2", unit="D2")), unit="D2",
                             contexts=[Context(id="ctx_a", scope=SCOPE, label="Rewritten by the LLM", created_at=T1)]))
    assert store.registry(SCOPE).get("ctx_a").label == "Original"


def test_contexts_survive_when_their_unit_is_dropped(store):
    """A context belongs to the tree, not to the document that first created it."""
    store.apply(contribution(cpt("c1", ev("e1")), contexts=[Context(id="ctx_a", scope=SCOPE, label="Chi phí", created_at=T0)]))
    store.drop_unit(SCOPE, "D1")
    assert store.registry(SCOPE).get("ctx_a") is not None


# ---------------------------------------------------------------------------------------------- exact text

TRICKY = ['["a"]', "[]", '{"v": [1, 2]}', "{}", "~tilde", "[Điều 5] text", "", "a\nb", "it's", '"quoted"', "[[1,2],[3]]",
          '[{"text": "x", "kind": "document"}]']


@pytest.mark.parametrize("text", TRICKY)
def test_text_comes_back_exactly_even_when_it_looks_like_a_list_or_a_map(store, text):
    """Found with the database store: its driver parses a text parameter that is a well-formed list or map instead of
    storing it ('["a"]' came back as '[a]'). Any text a person or a model writes must survive, whatever it looks like."""
    concept = cpt("c1", ev("e1"), description=text, body=text, words=[Word(text=text, kind="document", generated=MACHINE)],
                  relations=[rel(text, evidence_ids=["e1"])], extra={"k": [text], "m": {"v": text}})
    concept = concept.model_copy(update={"title": text})
    context = Context(id="ctx_a", scope=SCOPE, label=text, description=text, metadata_seen={"topics": [text]}, created_at=T0)
    store.apply(contribution(concept, contexts=[context], labels=[text, "ok"], choices=[choice("p1", word=text)]))

    got = stored(store)["c1"]
    assert (got.title, got.description, got.body) == (text, text, text)
    assert got.words[0].text == text and got.relations[0].target == text and got.extra == {"k": [text], "m": {"v": text}}
    assert got.evidence[0].access_labels == [text, "ok"]
    got_context = store.registry(SCOPE).get("ctx_a")
    assert (got_context.label, got_context.description, got_context.metadata_seen) == (text, text, {"topics": [text]})
    assert store.pinned(SCOPE, "D1")[0].word == text
