"""The LLM-judge decider with a scripted LLM, the rating rule, the composite, and PickSpec."""
import asyncio

import pytest

from decision import (OTHER, CompositeDecider, Decider, DecisionError, FakeDecider, LlmJudgeDecider, Option, Pick,
                      PickSpec, Preparable)
from decision.llm_judge import pick_from_ratings, ratings_model
from llm import FakeLlmClient, LlmError, LlmOutputError

OPTIONS = [Option("ctx_a", "Entertaining guests and clients"),
           Option("ctx_b", "Cash advances and settling them"),
           Option("ctx_c", "Who approves spending")]


def ratings(*values: int):
    """A scripted LLM reply: whatever schema is asked for, filled with these ratings."""
    return lambda system, prompt, schema: schema(ratings=list(values))


def judge(*replies) -> tuple[LlmJudgeDecider, FakeLlmClient]:
    llm = FakeLlmClient(list(replies), model="fake/judge-model")
    return LlmJudgeDecider(llm), llm


# --- the rule from ratings to a Pick ---

def test_the_best_rated_option_wins_and_the_probabilities_sum_to_one():
    pick = pick_from_ratings(OPTIONS, [8, 1, 0], allow_other=True)
    assert pick.key == "ctx_a" and pick.ranked() == ["ctx_a", "ctx_b", "ctx_c"]
    assert sum(pick.probabilities.values()) == pytest.approx(1.0)
    assert pick.confidence == pytest.approx(8 / 11)             # other weight is 10 - 8 = 2


def test_other_wins_when_the_best_option_is_rated_below_five():
    pick = pick_from_ratings(OPTIONS, [3, 1, 0], allow_other=True)
    assert pick.key is None and pick.uncertain and pick.probabilities[OTHER] == pytest.approx(7 / 11)


def test_a_best_rating_of_exactly_five_beats_other():
    assert pick_from_ratings(OPTIONS, [5, 0, 0], allow_other=True).key == "ctx_a"


def test_without_other_the_best_option_always_wins_and_all_zero_is_uniform():
    assert pick_from_ratings(OPTIONS, [1, 2, 0], allow_other=False).key == "ctx_b"
    flat = pick_from_ratings(OPTIONS, [0, 0, 0], allow_other=False)
    assert flat.key == "ctx_a" and flat.probabilities["ctx_b"] == pytest.approx(1 / 3)


def test_ties_go_to_the_earliest_option():
    assert pick_from_ratings(OPTIONS, [6, 6, 2], allow_other=True).key == "ctx_a"


# --- LlmJudgeDecider.pick ---

def test_pick_sends_the_numbered_options_and_asks_for_one_rating_each():
    decider, llm = judge(ratings(2, 1, 9))
    pick = decider.pick("The Director approves spending above the cap.", OPTIONS, instructions="Place the concept.")
    assert pick.key == "ctx_c"
    request = llm.requests[0]
    assert "exactly 3 ratings" in request["system"] and "Place the concept." in request["system"]
    assert request["prompt"] == ("Text: The Director approves spending above the cap.\n\nOptions:\n"
                                 "1. Entertaining guests and clients\n2. Cash advances and settling them\n3. Who approves spending")
    assert request["schema"] is ratings_model(3)
    assert decider.model == "llm-judge/fake/judge-model"


def test_a_pick_can_be_other_and_the_async_path_agrees():
    decider, _ = judge(ratings(1, 0, 2), ratings(1, 0, 2))
    sync = decider.pick("The logo is blue.", OPTIONS)
    asynchronous = asyncio.run(decider.apick("The logo is blue.", OPTIONS))
    assert sync.key is None and asynchronous == sync


def test_a_failed_model_call_is_a_decision_error():
    for failure in (LlmError("down"), LlmOutputError("not json")):
        decider, _ = judge(failure)
        with pytest.raises(DecisionError, match="judge model failed"):
            decider.pick("x", OPTIONS)


def test_bad_options_are_rejected_before_any_call():
    decider, llm = judge()
    with pytest.raises(ValueError):
        decider.pick("x", [])
    assert llm.requests == []


def test_the_ratings_schema_demands_exactly_n_values_from_0_to_10():
    schema = ratings_model(3)
    assert schema(ratings=[0, 5, 10]).ratings == [0, 5, 10]
    for bad in ([1, 2], [1, 2, 3, 4], [1, 2, 11], [1, 2, -1]):
        with pytest.raises(ValueError):
            schema(ratings=bad)


# --- LlmJudgeDecider.score ---

def test_score_returns_one_value_per_text_in_order_and_scales_to_0_1():
    decider, llm = judge(ratings(9, 2, 4))
    assert decider.score("How much for entertaining?", ["cap is 2 million", "approval needed", "about guests"]) == [0.9, 0.2, 0.4]
    request = llm.requests[0]
    assert request["prompt"].startswith("Question: How much for entertaining?\n\nTexts:\n1. cap is 2 million")
    assert "at most 4" in request["system"]


def test_score_with_no_texts_makes_no_call_and_too_many_texts_is_refused():
    decider, llm = judge()
    assert decider.score("q", []) == [] and llm.requests == []
    with pytest.raises(ValueError, match="at most 40"):
        decider.score("q", ["t"] * 41)


def test_a_failed_score_call_is_a_decision_error():
    decider, _ = judge(LlmError("down"))
    with pytest.raises(DecisionError):
        decider.score("q", ["a"])


def test_the_judge_satisfies_the_protocol():
    assert isinstance(judge()[0], Decider)


# --- PickSpec and the composite ---

def test_a_pickspec_validates_and_is_hashable():
    spec = PickSpec([Option("a", "x"), Option("b", "y")])
    assert spec.options == (Option("a", "x"), Option("b", "y")) and hash(spec) == hash(PickSpec(spec.options))
    with pytest.raises(ValueError):
        PickSpec([Option("a", "x"), Option("a", "y")])


def test_the_composite_picks_with_one_and_scores_with_the_other():
    picker = FakeDecider([FakeDecider.choosing("ctx_b", OPTIONS)], model="fake/picker")
    scorer = FakeDecider(scores=[[0.1, 0.9]], model="fake/scorer")
    both = CompositeDecider(picker, scorer)
    assert both.pick("settle the advance", OPTIONS).key == "ctx_b"
    assert both.score("q", ["a", "b"]) == [0.1, 0.9]
    assert len(picker.score_requests) == 0 and len(scorer.pick_requests) == 0
    assert both.model == "fake/picker+fake/scorer" and isinstance(both, Decider)


def test_the_composite_forwards_prepare_only_when_the_picker_supports_it():
    class Preparing(FakeDecider):
        def __init__(self):
            super().__init__()
            self.prepared = []

        def prepare(self, specs):
            self.prepared.extend(specs)

    picker = Preparing()
    spec = PickSpec(OPTIONS)
    CompositeDecider(picker, FakeDecider()).prepare([spec])
    assert picker.prepared == [spec] and isinstance(picker, Preparable)
    CompositeDecider(FakeDecider(), FakeDecider()).prepare([spec])          # no prepare on the picker: no error
