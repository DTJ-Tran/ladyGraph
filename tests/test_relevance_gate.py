"""The relevance gate: no concept close to the question, no answer, and no Decider call. Calibration of its cut-off."""
from datetime import datetime

import pytest

from core.model import Actorstamp, Concept, Context, Evidence, Word
from core.query import Query
from core.validity import DEFAULT_TZ
from decision import OTHER, Pick
from embedding import HashEmbedder
from retrieval import SearchConfig, Searcher, calibrate
from stores.memory import InMemoryStore

NOW = datetime(2026, 11, 29, 12, 0, tzinfo=DEFAULT_TZ)
STAMP = Actorstamp(by="llm-okf/test", at=NOW)
HUMAN = Actorstamp(by="human:config", at=NOW)

RELATED = "entertainment spending cap per guest"
UNRELATED = "weather forecast for tomorrow"


class AlwaysAnswers:
    """A decider that always picks the first option, so only the gate can make a search come back empty. Counts its calls."""
    model = "test/always"

    def __init__(self):
        self.calls = 0

    def pick(self, text, options, *, allow_other=True, instructions=""):
        self.calls += 1
        p = {o.key: (0.9 if i == 0 else 0.05) for i, o in enumerate(options)}
        p[OTHER] = 0.05
        return Pick(options[0].key, p, 0.9)

    async def apick(self, text, options, **kwargs):
        return self.pick(text, options, **kwargs)


def concept(cid, title, description, words=()):
    e = Evidence(id=f"e_{cid}", resource=f"pg://finance/D#{cid}", passage=f"fp-{cid}", start=0, length=10,
                 fingerprint=f"fp-{cid}", unit="D")
    return Concept(id=cid, scope="finance", path=f"/finance/{cid}", type="limit", context="ctx", title=title,
                   description=description, generated=STAMP, evidence=[e], words=list(words))


def world(extra=()) -> InMemoryStore:
    store = InMemoryStore()
    store.registry("finance").add(Context(id="ctx", scope="finance", label="Chi phí", description="Spending rules",
                                          created_at=NOW))
    for c in [concept("c1", "entertainment cap", "Entertainment spending is capped per guest at two million dong"),
              concept("c2", "cash advance", "A cash advance must be settled within ten working days"),
              concept("c3", "approval tiers", "The director approves spending above the cap"), *extra]:
        store.concepts[c.id] = c
    return store


def searcher(store, config=None, embedder="hash", decider=None):
    emb = HashEmbedder(256) if embedder == "hash" else None
    return Searcher(store, decider or AlwaysAnswers(), emb, clock=lambda: NOW, config=config)


def ask(s, text, **q):
    return s.search(Query(scope="finance", text=text, hops=0, **q))


def midpoint():
    probe = searcher(world())
    related, unrelated = (probe.best_cosine(Query(scope="finance", text=t)) for t in (RELATED, UNRELATED))
    assert related > unrelated
    return related, unrelated, (related + unrelated) / 2


# ---------- the gate ----------

def test_the_gate_is_off_by_default_so_an_unrelated_question_still_gets_an_answer():
    decider = AlwaysAnswers()
    hits = ask(searcher(world(), decider=decider), UNRELATED)
    assert hits and decider.calls > 0                                             # the Decider always has a winner


def test_a_question_with_no_close_concept_gets_nothing_and_costs_no_decider_call():
    related, unrelated, tau = midpoint()
    decider = AlwaysAnswers()
    s = searcher(world(), SearchConfig(min_cosine=tau), decider=decider)
    assert ask(s, UNRELATED) == [] and decider.calls == 0
    assert s.last_stats.gated is True and s.last_stats.best_cosine == pytest.approx(unrelated)
    assert ask(s, RELATED) and s.last_stats.gated is False and decider.calls > 0   # a close concept passes


def test_the_cut_off_is_inclusive():
    related, _, _ = midpoint()
    assert ask(searcher(world(), SearchConfig(min_cosine=related)), RELATED)
    assert ask(searcher(world(), SearchConfig(min_cosine=related + 1e-6)), RELATED) == []


def test_a_concept_with_a_declared_word_in_the_question_skips_the_gate():
    word = Word(text="weather", kind="user", generated=HUMAN)
    store = world([concept("c4", "forecast service", "Where to see the weekly forecast", words=[word])])
    decider = AlwaysAnswers()
    s = searcher(store, SearchConfig(min_cosine=0.99), decider=decider)           # nothing is that close
    hits = ask(s, UNRELATED)
    assert [h.evidence_id for h in hits] == ["e_c4"] and hits[0].path[1] == "word:weather"   # only the declared concept
    assert s.last_stats.gated is True and decider.calls == 0                      # and the Decider was not asked
    assert ask(s, "football results") == []


def test_the_gate_is_ignored_without_an_embedder():
    decider = AlwaysAnswers()
    s = searcher(world(), SearchConfig(min_cosine=0.99), embedder=None, decider=decider)
    assert ask(s, UNRELATED) and s.last_stats.best_cosine is None and s.last_stats.gated is False


def test_best_cosine_is_none_without_an_embedder_or_concepts():
    assert searcher(world(), embedder=None).best_cosine(Query(scope="finance", text=RELATED)) is None
    assert searcher(InMemoryStore()).best_cosine(Query(scope="finance", text=RELATED)) is None
    with pytest.raises(ValueError):
        searcher(world()).best_cosine(Query(scope="finance", text="  "))


# ---------- calibration ----------

OFF = ["weather forecast for tomorrow", "football match results", "how to bake bread"]
ON = [RELATED, "cash advance settled in ten working days", "who approves spending above the cap"]


def test_calibration_suggests_a_cut_off_just_above_the_highest_off_topic_cosine():
    result = calibrate(searcher(world()), "finance", OFF, ON)
    assert result.suggested == pytest.approx(result.off_max + 0.02) and result.separable is True
    assert result.on_min > result.suggested and result.refused_on_topic == []
    s = searcher(world(), SearchConfig(min_cosine=result.suggested))
    assert all(ask(s, q) == [] for q in OFF) and all(ask(s, q) for q in ON)         # and it does what it promised
    assert "suggested min_cosine" in result.summary() and "gap" in result.summary()


def test_calibration_says_when_the_groups_overlap():
    close_but_off_topic = "entertainment spending cap per guest at another company"      # shares the domain's own words
    vague_but_on_topic = "what about costs?"                                           # answerable, but few shared words
    result = calibrate(searcher(world()), "finance", OFF + [close_but_off_topic], ON + [vague_but_on_topic])
    assert result.separable is False and vague_but_on_topic in result.refused_on_topic
    assert "overlap" in result.summary()


def test_calibration_without_on_topic_questions_and_its_errors():
    assert calibrate(searcher(world()), "finance", OFF).separable is None
    with pytest.raises(ValueError, match="at least one"):
        calibrate(searcher(world()), "finance", [])
    with pytest.raises(ValueError, match="needs an embedder"):
        calibrate(searcher(world(), embedder=None), "finance", OFF)
