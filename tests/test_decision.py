"""The decision Protocol, its result types, the option check and the scripted fake."""
import asyncio

import pytest

from decision import OTHER, Decider, DecisionError, FakeDecider, Option, Pick, check_options

OPTIONS = [Option("ctx_a", "Entertaining guests and clients"),
           Option("ctx_b", "Cash advances and settling them"),
           Option("ctx_c", "Who approves spending")]


# --- Pick ---

def test_a_pick_ranks_option_keys_best_first_and_leaves_out_other():
    pick = Pick("ctx_c", {"ctx_a": 0.1, "ctx_b": 0.2, "ctx_c": 0.6, OTHER: 0.1})
    assert pick.ranked() == ["ctx_c", "ctx_b", "ctx_a"]
    assert pick.ranked(2) == ["ctx_c", "ctx_b"]
    assert pick.uncertain is False


def test_other_winning_means_no_key_and_uncertain():
    pick = Pick(None, {"ctx_a": 0.2, "ctx_b": 0.1, OTHER: 0.7})
    assert pick.key is None and pick.uncertain is True


def test_ties_keep_the_option_order():
    pick = Pick("ctx_a", {"ctx_a": 0.4, "ctx_b": 0.4, "ctx_c": 0.2})
    assert pick.ranked() == ["ctx_a", "ctx_b", "ctx_c"]


def test_a_pick_must_be_consistent_with_its_probabilities():
    with pytest.raises(ValueError, match="not in probabilities"):
        Pick("ctx_z", {"ctx_a": 1.0})
    with pytest.raises(ValueError, match="negative"):
        Pick("ctx_a", {"ctx_a": 1.2, "ctx_b": -0.2})


# --- check_options ---

def test_check_options_accepts_a_good_set():
    check_options(OPTIONS)


@pytest.mark.parametrize("options, message", [
    ([], "at least one"),
    ([Option("a", "x"), Option("a", "y")], "unique"),
    ([Option(OTHER, "x")], "reserved"),
    ([Option("a", "   ")], "description"),
    ([Option("", "x")], "key"),
])
def test_check_options_rejects_a_bad_set(options, message):
    with pytest.raises(ValueError, match=message):
        check_options(options)


# --- FakeDecider ---

def test_the_fake_satisfies_the_protocol():
    assert isinstance(FakeDecider(), Decider)


def test_a_scripted_pick_is_returned_and_the_request_is_recorded():
    fake = FakeDecider([FakeDecider.choosing("ctx_c", OPTIONS)])
    pick = fake.pick("The Director approves spending above the cap.", OPTIONS, instructions="Place the concept.")
    assert pick.key == "ctx_c" and pick.ranked()[0] == "ctx_c"
    request = fake.pick_requests[0]
    assert request["text"].startswith("The Director") and request["instructions"] == "Place the concept."
    assert [o.key for o in request["options"]] == ["ctx_a", "ctx_b", "ctx_c"] and request["allow_other"] is True


def test_choosing_other_spreads_the_rest_over_the_options():
    pick = FakeDecider.choosing(None, OPTIONS)
    assert pick.key is None and pick.probabilities[OTHER] == 0.8
    assert sum(pick.probabilities.values()) == pytest.approx(1.0)


def test_a_reply_may_be_a_function_of_the_request():
    fake = FakeDecider([lambda text, options, allow_other: FakeDecider.choosing(
        "ctx_a" if "entertain" in text.lower() else "ctx_b", options, allow_other=allow_other)])
    assert fake.pick("Entertainment is capped.", OPTIONS).key == "ctx_a"


def test_other_is_refused_when_the_request_did_not_allow_it():
    fake = FakeDecider([FakeDecider.choosing(None, OPTIONS)])
    with pytest.raises(AssertionError, match="did not allow"):
        fake.pick("x", OPTIONS, allow_other=False)


def test_a_bad_option_set_is_rejected_before_the_reply_is_used():
    fake = FakeDecider([FakeDecider.choosing("ctx_a", OPTIONS)])
    with pytest.raises(ValueError):
        fake.pick("x", [])
    assert len(fake.picks) == 1                      # the reply was not consumed


def test_errors_are_raised_and_an_empty_script_fails_loudly():
    fake = FakeDecider([DecisionError("model down")])
    with pytest.raises(DecisionError):
        fake.pick("x", OPTIONS)
    with pytest.raises(AssertionError, match="no pick reply"):
        fake.pick("x", OPTIONS)


def test_scores_are_one_per_text_in_order():
    fake = FakeDecider(scores=[[0.9, 0.2, 0.5]])
    assert fake.score("how much?", ["a", "b", "c"]) == [0.9, 0.2, 0.5]
    assert fake.score_requests[0] == {"query": "how much?", "texts": ["a", "b", "c"]}


def test_a_score_reply_of_the_wrong_length_is_a_test_bug():
    fake = FakeDecider(scores=[[0.9]])
    with pytest.raises(AssertionError, match="1 scores for 2 texts"):
        fake.score("q", ["a", "b"])


def test_the_async_path_gives_the_same_result():
    fake = FakeDecider([FakeDecider.choosing("ctx_b", OPTIONS)], [[0.3, 0.7]])

    async def both():
        return await fake.apick("settle the advance", OPTIONS), await fake.ascore("q", ["a", "b"])

    pick, scores = asyncio.run(both())
    assert pick.key == "ctx_b" and scores == [0.3, 0.7]
