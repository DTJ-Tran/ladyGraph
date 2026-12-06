"""Extraction and search on the real finance documents: the automated version of tutorial/12_retrieval/.

This is a LIVE test. It reads the real Postgres, calls two Modal endpoints and runs the EmbeddingGemma model on this
machine, and the first run takes several minutes because an LLM reads the documents. So it is skipped unless you ask:

    LADYGRAPH_LIVE=1 PG_DB_URL=postgresql+psycopg://user:password@host:5432/dbname \\
        GEMMA_URL=https://<your-gemma-endpoint> CLEF_URL=https://<your-clef-endpoint> \\
        python -m pytest tests/test_real_finance.py -q

(use a Python environment that has google-adk, mediapipe, litert-lm-api and sqlalchemy installed).
If one of those three variables is not set, or a service is not reachable, the test is skipped with the reason instead of failing.

It builds the index once for the whole file, then each test checks one property of it. The properties are the
invariants from docs/invariant.md that can be checked from outside, plus what a user would notice: the right document
comes back for a real question, and an off-topic question comes back empty. The human-readable walkthrough of the same
flow is tutorial/12_retrieval/README.md.
"""
import importlib.util
import os
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from core.address import parse_address
from core.normalize import faithful, fingerprint
from core.ontology import Ontology
from core.pipeline import run_update
from core.query import Query
from core.validity import DEFAULT_TZ
from envcheck import skip_unless_env

ROOT = Path(__file__).resolve().parent.parent
pytestmark = pytest.mark.skipif(os.environ.get("LADYGRAPH_LIVE") != "1",
                                reason="live test (minutes, real database and models): set LADYGRAPH_LIVE=1")

SCOPE = "finance"
EMBEDDING_MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or ROOT.parent / "embedding_model/embeddinggemma-2-text-270m.litertlm")
SOURCE_CONFIG = ROOT / "ladygraph/tutorial/08_extractors/sql_source.yaml"
ONTOLOGY_FILE = ROOT / "ladygraph/tutorial/08_extractors/ontology.yaml"
INTERNAL = "Công khai nội bộ"

# The same four short documents as tutorial/12_retrieval/01_build_index.py, matched by the start of the title.
TITLES = {"qd211": "101 EXAMPLE ISSUE EXPENSE LIMITS", "tiep_khach": "101_APX05_CLIENT ENTERTAINMENT LIMITS",
          "tam_ung": "101_APX02_ADVANCE LIMIT RULES", "qd56": "56 EXAMPLE ISSUE APPROVAL TIERS"}

# (question, the fact the answer must contain, the document that holds it). The fact is looked for in the top three
# hits, in the concept's description or in the live text of its evidence. The answer is not always the first hit.
ANSWERABLE = [
    ("Hạn mức chi tiếp khách của Khối Khách hàng Cá nhân là bao nhiêu một tháng?", r"\b15\b", "tiep_khach"),
    ("Lái xe được tạm ứng tối đa bao nhiêu tiền mỗi lần ở các đơn vị kinh doanh?", r"5[.,]000[.,]000", "tam_ung"),
    ("Chi vượt định mức có cần phê duyệt không?", r"vượt định mức", "qd211"),
    ("Quyết định 56/2026 thay thế quyết định nào?", r"825/2023", "qd56"),
    ("Hoa tặng khách hàng có tính vào hạn mức tiếp khách không?", r"Hoa/Lẵng hoa", "tiep_khach"),
]
OFF_TOPIC = "Chính sách nghỉ phép năm của nhân viên là gì?"
QUESTIONS = [question for question, _, _ in ANSWERABLE]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Build the index once: read the documents, extract with Gemma, embed with EmbeddingGemma."""
    import requests
    from embedding import LiteRtEmbedder
    from extractors.llm_okf import LlmOkfExtractor
    from llm import LlmConfig
    from llm.adk import create_client
    from sources.resolver import SourceResolver
    from sources.sql import SqlSource, SqlSourceConfig
    from stores.memory import InMemoryStore

    if importlib.util.find_spec("litert_lm") is None or not EMBEDDING_MODEL.is_file():
        pytest.skip("needs litert_lm and the EmbeddingGemma file")
    skip_unless_env("PG_DB_URL", "the Postgres URL of the document database")
    gemma_url = skip_unless_env("GEMMA_URL", "the base URL of your Gemma endpoint")
    clef_url = skip_unless_env("CLEF_URL", "the base URL of your Clef endpoint")
    try:
        source = SqlSource(SqlSourceConfig.model_validate(yaml.safe_load(open(SOURCE_CONFIG))["sources"][0]))
        now = datetime.now(DEFAULT_TZ)
        valid = source.manifest(SCOPE, now)
        units = {key: next((u for u in valid if source.read(SCOPE, u).title.startswith(prefix)), None)
                 for key, prefix in TITLES.items()}
    except Exception as exc:
        pytest.skip(f"the finance database is not reachable: {type(exc).__name__}: {str(exc)[:120]}")
    missing = [key for key, unit in units.items() if unit is None]
    if missing:
        pytest.skip(f"documents not found among the valid ones (they may have expired): {missing}")
    for name, api in (("Gemma", gemma_url), ("Clef", clef_url)):
        try:
            requests.get(api + "/health", timeout=400).raise_for_status()      # wakes a sleeping Modal container
        except Exception as exc:
            pytest.skip(f"the {name} endpoint is not reachable: {type(exc).__name__}")

    chosen = set(units.values())

    class OnlyThese:
        scheme, shape = source.scheme, source.shape

        def manifest(self, scope, at): return {u: v for u, v in source.manifest(scope, at).items() if u in chosen}
        def read(self, scope, unit): return source.read(scope, unit)
        def next_boundary(self, scope, at): return None

    llm = create_client(LlmConfig(backend="litellm", model="google/gemma-4-E4B-it", api_base=gemma_url + "/v1",
                                  temperature=0.0, timeout_s=300, attempts=2, max_output_tokens=4096))
    embedder = LiteRtEmbedder(EMBEDDING_MODEL, cache_dir=tmp_path_factory.mktemp("litert"))
    store = InMemoryStore()
    extractor = LlmOkfExtractor(llm, embedder=embedder)
    ontology = Ontology.load(ONTOLOGY_FILE)
    result = run_update(SCOPE, OnlyThese(), extractor, store, ontology, now)
    yield SimpleNamespace(source=source, now=now, units=units, chosen=chosen, store=store, llm=llm, embedder=embedder,
                          extractor=extractor, ontology=ontology, result=result, only=OnlyThese(),
                          resolver=SourceResolver(source), concepts=store.concepts_in(SCOPE),
                          registry=store.registry(SCOPE))
    embedder.close()


@pytest.fixture(scope="module")
def searcher(world):
    from decision import SystemOneDecider
    from retrieval import Searcher
    with SystemOneDecider(skip_unless_env("CLEF_URL", "the base URL of your Clef endpoint")) as decider:
        yield Searcher(world.store, decider, world.embedder, ontology=world.ontology,
                       resolvers={world.source.scheme: world.resolver})


def ask(searcher, world, text, **query):
    return searcher.search(Query(scope=SCOPE, text=text, **{"hops": 0, **query}))


def unit_of(hit) -> str:
    return parse_address(hit.address).locator                                  # the document the passage belongs to


def all_contexts(registry):
    """Every context, from the top level down."""
    found, stack = [], [None]
    while stack:
        for context in registry.children(stack.pop()):
            found.append(context)
            stack.append(context.id)
    return found


# ------------------------------------------------------------------------------------------ building the index

def test_every_document_was_applied_and_none_was_rejected(world):
    assert set(world.result.applied) == world.chosen
    assert not world.result.rejected, {u: r.errors[:2] for u, r in world.result.rejected.items()}


def test_the_index_holds_concepts_in_a_tree_of_draft_contexts(world):
    assert len(world.concepts) >= 8, f"only {len(world.concepts)} concepts were extracted"
    for concept in world.concepts:
        assert concept.status == "stable" and concept.evidence                  # invariant 1: real text behind every concept
        assert world.registry.get(concept.context) is not None                  # every concept sits in a known context
    contexts = all_contexts(world.registry)
    assert contexts and all(c.status == "draft" for c in contexts)             # the LLM proposes, a person promotes
    assert {c.embedding_model for c in world.concepts} == {world.embedder.model}
    assert all(len(c.embedding) == 768 for c in world.concepts)


def test_no_source_text_is_stored_in_the_index(world):
    """The index holds pointers and fingerprints, never the words. Concepts and contexts are written by the model
    in its own words, so no long run of any passage may appear in what is stored."""
    stored = [faithful(c.model_dump_json()) for c in [*world.concepts, *all_contexts(world.registry)]]
    window = 80
    for unit in world.chosen:
        for passage in world.source.read(SCOPE, unit).passages:
            text = faithful(passage.text)
            for start in range(0, len(text) - window + 1, 20):
                piece = text[start:start + window]
                assert not any(piece in s for s in stored), f"text of {passage.address} is stored: {piece!r}"


def test_every_piece_of_evidence_resolves_to_exactly_its_quote(world):
    # Two concepts can cite the same quote (the same evidence id), so count ids and not pieces.
    evidence = list({e.id: e for c in world.concepts for e in c.evidence}.values())
    resolved = world.resolver.resolve_many(evidence, 120, with_content=True)
    assert Counter(r.status for r in resolved.values()) == {"confirmed": len(evidence)}     # invariant 3
    for e in evidence:
        assert fingerprint(resolved[e.id].content) == e.fingerprint and len(resolved[e.id].content) == e.length


def test_updating_again_changes_nothing_and_costs_no_llm_call(world):
    before = world.llm.usage.calls
    again = run_update(SCOPE, world.only, world.extractor, world.store, world.ontology, world.now)
    assert world.llm.usage.calls == before and all(action == "unchanged" for action in again.applied.values())


# ---------------------------------------------------------------------------------------------- searching

# ------------------------------------------------------------------------- answer quality (a rate, not an invariant)
#
# Everything above is an invariant and must hold on every build. What follows depends on what Gemma E4B happened to
# extract, and it does not extract the same index twice. Three builds of these same four documents at temperature 0
# gave 67, 73 and 70 concepts, different context names, and 12, 25 and 25 relations. So these are measured as a
# rate with a floor. The rate is printed (see it with `-rA`) and the assertion message says which questions missed.

def top_three_text(searcher, world, question):
    hits = ask(searcher, world, question, resolve=True)[:3]
    by_evidence = {e.id: c for c in world.concepts for e in c.evidence}
    return hits, [by_evidence[h.evidence_id].description + " | " + (h.content or "") for h in hits]


def test_most_real_questions_find_their_fact_in_the_top_three_hits(searcher, world):
    """Measured so far: 4 of 5 on the first build (read by eye from the script output), 3 of 5 on the second, and at
    least 3 of 5 on the third. The rule question (over-limit payments need approval) has missed every time I looked:
    none of the three builds I inspected had a `rule` concept, so that sentence is not in the index. The floor is 3 of 5."""
    misses = []
    for question, fact, document in ANSWERABLE:
        hits, shown = top_three_text(searcher, world, question)
        if not any(re.search(fact, text) for text in shown):
            misses.append((question, f"{fact!r} not in the top {len(hits)} hits", [h.context_path for h in hits]))
    print(f"answered {len(ANSWERABLE) - len(misses)} of {len(ANSWERABLE)}; missed: {[m[0] for m in misses]}")
    assert len(ANSWERABLE) - len(misses) >= 3, misses


@pytest.mark.xfail(strict=False, reason="a known weakness, not an invariant: 'none of these' is not a reliable gate yet. "
                                        "A build can return weak hits from a small context of legal-basis documents "
                                        "(scores 0.4 to 0.5) for a question the documents do not answer. Thresholds "
                                        "in SearchConfig are untuned; calibrate them on the 232 evaluation questions.")
def test_a_question_the_documents_do_not_answer_comes_back_empty(world, searcher):
    hits = ask(searcher, world, OFF_TOPIC)
    assert hits == [], [(h.context_path, round(h.score, 2)) for h in hits]


def test_every_hit_can_say_why_it_is_there_and_shows_the_live_text(world, searcher):
    """Invariant 15 (a path and an evidence id on every hit) and invariant 3 (the quote is really in the document)."""
    for question in QUESTIONS:
        for hit in ask(searcher, world, question, resolve=True, hops=1):
            assert hit.path[0] == "query" and hit.path[-1] == hit.address and hit.evidence_id
            assert hit.context_path and unit_of(hit) in world.chosen
            assert hit.resolution in ("confirmed", "moved") and hit.content
            assert hit.access_labels == [INTERNAL]


def test_access_labels_are_a_hard_limit(world, searcher):
    question = QUESTIONS[0]
    assert ask(searcher, world, question, access_filter=[]) == []                      # cleared for nothing
    assert ask(searcher, world, question, access_filter=["Bí mật"]) == []              # cleared for another label
    assert ask(searcher, world, question, access_filter=[INTERNAL])                    # cleared for this one


def test_facets_limit_what_may_be_returned(world, searcher):
    question = QUESTIONS[0]
    types = {c.type for c in world.concepts}
    by_evidence = {e.id: c for c in world.concepts for e in c.evidence}
    for wanted in sorted(types):
        for hit in ask(searcher, world, question, facets={"type": [wanted]}):
            assert by_evidence[hit.evidence_id].type == wanted
    assert ask(searcher, world, question, facets={"type": ["no-such-type"]}) == []


def test_hops_only_add_hits_and_each_added_hit_names_its_relation(world, searcher):
    linked = [c for c in world.concepts if c.relations]
    if not linked:
        pytest.skip("the extractor found no relations in these documents, so there is nothing to hop along")
    for question in QUESTIONS:
        plain = {h.evidence_id for h in ask(searcher, world, question)}
        with_hops = ask(searcher, world, question, hops=2)
        assert plain <= {h.evidence_id for h in with_hops}                              # invariant 13: only adds
        for hit in with_hops:
            if hit.evidence_id not in plain:
                assert len(hit.path) >= 4 and hit.path[2].lstrip("~") in world.ontology.relations


def test_the_search_asks_the_decider_a_handful_of_questions_not_one_per_concept(world, searcher):
    ask(searcher, world, QUESTIONS[0])
    stats = searcher.last_stats
    assert 0 < stats.decider_calls <= 12 and stats.decider_calls < len(world.concepts)
