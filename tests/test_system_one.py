"""The System One decider against a mock HTTP server: request shape, naming, retries, scoring, async."""
import asyncio
import json
import os

import httpx
import pytest

from decision import OTHER, Decider, DecisionError, Option, SystemOneDecider

OPTIONS = [Option("ctx_a", "Rules and limits for entertaining guests", label="Entertainment"),
           Option("ctx_b", "Cash advances and settling them", label="Advances"),
           Option("ctx_c", "Who approves spending", label="Approval")]


def choice_reply(winner: str, probs: dict[str, float], confidence: float | None = 0.9) -> dict:
    answer = {"type": "choice", "choice": winner, "probabilities": probs}
    if confidence is not None:
        answer["confidence"] = confidence
    return {"model": "m", "answers": {"q": answer}, "usage": {"input_tokens": 10, "output_tokens": 0}}


def make(handler, **kwargs) -> tuple[SystemOneDecider, list[httpx.Request], list[float]]:
    seen: list[httpx.Request] = []
    sleeps: list[float] = []

    async def asleep(seconds: float) -> None:
        sleeps.append(seconds)

    def route(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    decider = SystemOneDecider("https://clef.example", transport=httpx.MockTransport(route),
                               sleep=sleeps.append, asleep=asleep, **kwargs)
    return decider, seen, sleeps


def body(request: httpx.Request) -> dict:
    return json.loads(request.content)


def ok(payload: dict) -> httpx.Response:
    return httpx.Response(200, json=payload)


PROBS = {"Entertainment": 0.1, "Advances": 0.1, "Approval": 0.7, "none of the above": 0.1}


# --- pick: the request ---

def test_pick_sends_one_choice_question_with_an_explicit_other_option():
    decider, seen, _ = make(lambda r: ok(choice_reply("Approval", PROBS)))
    decider.pick("The Director approves spending.", OPTIONS, instructions="Place the concept.")
    request = seen[0]
    assert (request.method, request.url.path, str(request.url.host)) == ("POST", "/v1/systemone", "clef.example")
    sent = body(request)
    assert sent["model"] == "Cloudflare/clef-flash" and sent["state"] == "The Director approves spending."
    question = sent["questions"]["q"]
    assert question["type"] == "choice" and question["instructions"] == "Place the concept."
    assert question["criteria"] == {"Entertainment": "Rules and limits for entertaining guests",
                                    "Advances": "Cash advances and settling them", "Approval": "Who approves spending",
                                    "none of the above": "None of the other options fit this text"}


def test_without_other_no_extra_option_is_sent_and_default_instructions_are_used():
    decider, seen, _ = make(lambda r: ok(choice_reply("Approval", {"Entertainment": 0.1, "Advances": 0.1, "Approval": 0.8})))
    pick = decider.pick("x", OPTIONS, allow_other=False)
    criteria = body(seen[0])["questions"]["q"]
    assert "none of the above" not in criteria["criteria"] and criteria["instructions"]
    assert pick.key == "ctx_c" and OTHER not in pick.probabilities


# --- pick: the answer ---

def test_the_answer_is_mapped_back_from_names_to_keys():
    decider, _, _ = make(lambda r: ok(choice_reply("Approval", PROBS, confidence=0.66)))
    pick = decider.pick("x", OPTIONS)
    assert pick.key == "ctx_c" and pick.confidence == 0.66
    assert set(pick.probabilities) == {"ctx_a", "ctx_b", "ctx_c", OTHER}
    assert pick.ranked() == ["ctx_c", "ctx_a", "ctx_b"]                 # ties keep the option order
    assert sum(pick.probabilities.values()) == pytest.approx(1.0)


def test_other_winning_gives_no_key():
    decider, _, _ = make(lambda r: ok(choice_reply("none of the above", {"Entertainment": 0.1, "Advances": 0.05, "Approval": 0.15, "none of the above": 0.7})))
    pick = decider.pick("The logo is blue.", OPTIONS)
    assert pick.key is None and pick.uncertain and pick.probabilities[OTHER] == pytest.approx(0.7)


def test_confidence_falls_back_to_the_winners_probability():
    decider, _, _ = make(lambda r: ok(choice_reply("Approval", PROBS, confidence=None)))
    assert decider.pick("x", OPTIONS).confidence == pytest.approx(0.7)


def test_unexpected_labels_in_the_answer_are_an_error():
    decider, _, _ = make(lambda r: ok(choice_reply("Approval", {"Approval": 1.0})))
    with pytest.raises(DecisionError, match="unexpected choice answer"):
        decider.pick("x", OPTIONS)
    decider, _, _ = make(lambda r: ok({"answers": {}}))
    with pytest.raises(DecisionError, match="unexpected response"):
        decider.pick("x", OPTIONS)


# --- option names ---

def test_names_use_the_label_then_the_key_and_whitespace_is_cleaned():
    options = [Option("ctx_a", "d1", label="  Tiếp\nkhách  "), Option("ctx_b", "d2"), Option("ctx_c", "d3", label="   ")]
    decider, seen, _ = make(lambda r: ok(choice_reply("ctx_b", {"Tiếp khách": 0.2, "ctx_b": 0.5, "ctx_c": 0.2, "none of the above": 0.1})))
    assert decider.pick("x", options).key == "ctx_b"
    assert list(body(seen[0])["questions"]["q"]["criteria"]) == ["Tiếp khách", "ctx_b", "ctx_c", "none of the above"]


def test_colliding_names_fall_back_to_positional_names_and_still_map_back():
    options = [Option("k1", "d1", label="Advances"), Option("k2", "d2", label="advances"), Option("k3", "d3")]
    probs = {"option 1": 0.1, "option 2": 0.6, "option 3": 0.2, "none of the above": 0.1}
    decider, seen, _ = make(lambda r: ok(choice_reply("option 2", probs)))
    assert decider.pick("x", options).key == "k2"
    assert list(body(seen[0])["questions"]["q"]["criteria"])[:3] == ["option 1", "option 2", "option 3"]


def test_the_other_option_never_collides_with_a_real_name():
    options = [Option("k1", "d1", label="None of the Above"), Option("k2", "d2", label="Advances")]
    probs = {"None of the Above": 0.2, "Advances": 0.3, "none of the above (other)": 0.5}
    decider, seen, _ = make(lambda r: ok(choice_reply("none of the above (other)", probs)))
    assert decider.pick("x", options).key is None
    assert "none of the above (other)" in body(seen[0])["questions"]["q"]["criteria"]


def test_more_than_255_options_is_refused_before_any_request():
    decider, seen, _ = make(lambda r: ok({}))
    with pytest.raises(ValueError, match="255"):
        decider.pick("x", [Option(f"k{i}", f"d{i}") for i in range(255)])      # 255 options plus 'other'
    assert seen == []


def test_bad_options_are_refused_before_any_request():
    decider, seen, _ = make(lambda r: ok({}))
    with pytest.raises(ValueError):
        decider.pick("x", [])
    assert seen == []


# --- score ---

def relevance(request: httpx.Request) -> httpx.Response:
    state = body(request)["state"]
    value = 1.4 if "cap is" in state else 0.1                           # 1.4 checks the clamp
    return ok({"answers": {"r": {"type": "noul", "noul": value}}})


def test_score_sends_one_noul_request_per_text_and_keeps_the_order():
    decider, seen, _ = make(relevance)
    scores = decider.score("How much for entertaining?", ["about guests", "the cap is 2 million", "about travel"])
    assert scores == [0.1, 1.0, 0.1]
    sent = sorted(body(r)["state"] for r in seen)
    assert len(seen) == 3 and sent[0] == "Question: How much for entertaining?\n\nText: about guests"
    question = body(seen[0])["questions"]["r"]
    assert question["type"] == "noul" and "answer the question" in question["instructions"]


def test_score_with_no_texts_sends_nothing():
    decider, seen, _ = make(relevance)
    assert decider.score("q", []) == [] and seen == []


def test_a_bad_noul_answer_is_an_error():
    decider, _, _ = make(lambda r: ok({"answers": {"r": {"type": "noul"}}}))
    with pytest.raises(DecisionError, match="unexpected noul"):
        decider.score("q", ["a"])


# --- failures and retries ---

def test_a_server_error_is_retried_with_backoff_and_then_succeeds():
    replies = [httpx.Response(503, text="busy"), ok(choice_reply("Approval", PROBS))]
    decider, seen, sleeps = make(lambda r: replies.pop(0), backoff_s=1.0)
    assert decider.pick("x", OPTIONS).key == "ctx_c"
    assert len(seen) == 2 and sleeps == [1.0]


def test_a_rate_limit_is_retried():
    replies = [httpx.Response(429), ok(choice_reply("Approval", PROBS))]
    decider, seen, _ = make(lambda r: replies.pop(0))
    assert decider.pick("x", OPTIONS).key == "ctx_c" and len(seen) == 2


def test_a_wrong_request_is_not_retried():
    decider, seen, sleeps = make(lambda r: httpx.Response(422, json={"detail": [{"msg": "option names must be unique"}]}))
    with pytest.raises(DecisionError, match="422.*unique"):
        decider.pick("x", OPTIONS)
    assert len(seen) == 1 and sleeps == []


def test_connection_errors_are_retried_and_then_reported():
    def refuse(request):
        raise httpx.ConnectError("refused")

    decider, seen, sleeps = make(refuse, attempts=3, backoff_s=1.0)
    with pytest.raises(DecisionError, match="after 3 attempts"):
        decider.pick("x", OPTIONS)
    assert len(seen) == 3 and sleeps == [1.0, 2.0]


def test_a_timeout_is_retried():
    calls = []

    def slow_then_fast(request):
        calls.append(1)
        if len(calls) == 1:
            raise httpx.ReadTimeout("slow")
        return ok(choice_reply("Approval", PROBS))

    decider, _, _ = make(slow_then_fast)
    assert decider.pick("x", OPTIONS).key == "ctx_c" and len(calls) == 2


# --- async, auth, protocol ---

def test_the_async_paths_give_the_same_results():
    def handler(request):
        return relevance(request) if "r" in body(request)["questions"] else ok(choice_reply("Approval", PROBS))

    decider, _, _ = make(handler, max_concurrency=2)

    async def both():
        return await decider.apick("x", OPTIONS), await decider.ascore("q", ["the cap is 2", "other", "other"])

    pick, scores = asyncio.run(both())
    assert pick.key == "ctx_c" and scores == [1.0, 0.1, 0.1]


def test_an_async_failure_is_a_decision_error_and_empty_scores_send_nothing():
    decider, seen, _ = make(lambda r: httpx.Response(400, text="blank input"))
    with pytest.raises(DecisionError, match="400"):
        asyncio.run(decider.apick("x", OPTIONS))
    assert asyncio.run(decider.ascore("q", [])) == [] and len(seen) == 1


def test_the_api_key_is_read_from_the_named_variable(monkeypatch):
    monkeypatch.setenv("CLEF_TEST_KEY", "secret-token")
    decider, seen, _ = make(lambda r: ok(choice_reply("Approval", PROBS)), api_key_env="CLEF_TEST_KEY")
    decider.pick("x", OPTIONS)
    assert seen[0].headers["authorization"] == "Bearer secret-token"
    decider, seen, _ = make(lambda r: ok(choice_reply("Approval", PROBS)))
    decider.pick("x", OPTIONS)
    assert "authorization" not in seen[0].headers


def test_it_satisfies_the_protocol_and_names_its_model():
    decider, _, _ = make(lambda r: ok({}))
    assert isinstance(decider, Decider) and decider.model == "system-one/Cloudflare/clef-flash"


def test_the_label_is_optional_and_does_not_change_equality_of_plain_options():
    assert Option("a", "x").label is None and Option("a", "x") == Option("a", "x", None)


# --- the real endpoint, only when asked for ---

@pytest.mark.skipif(not os.environ.get("CLEF_URL"), reason="set CLEF_URL to test the real endpoint")
def test_the_real_endpoint_picks_and_scores():
    with SystemOneDecider(os.environ["CLEF_URL"]) as decider:
        options = [Option("ctx_a", "Rules and limits for entertaining guests and customers", label="entertainment"),
                   Option("ctx_b", "Who has authority to approve spending, and approval tiers", label="approval")]
        assert decider.pick("The Director of Finance approves spending above the cap.", options).key == "ctx_b"
        assert decider.pick("Tiếp khách tối đa bao nhiêu?", options).key == "ctx_a"           # Vietnamese, untranslated
        scores = decider.score("How much can we spend on entertaining clients?",
                               ["Entertainment spending is capped at 2 million dong per guest.",
                                "The company logo must be printed in blue."])
        assert scores[0] > 0.5 > scores[1]
