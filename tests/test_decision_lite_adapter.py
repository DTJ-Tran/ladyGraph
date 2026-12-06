"""The DecisionLite adapter. Config building needs nothing; the rest needs decision_sdk and the model file."""
import asyncio
import importlib.util
import os
import threading
from pathlib import Path

import pytest
import yaml

from decision import OTHER, CompositeDecider, Decider, DecisionError, DecisionLiteDecider, FakeDecider, Option, PickSpec, Preparable
from decision.decision_lite import OTHER_DESCRIPTION, build_config_text, spec_name

MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or Path(__file__).resolve().parents[2] / "embedding_model/embeddinggemma-2-text-270m.litertlm")
live = pytest.mark.skipif(importlib.util.find_spec("decision_sdk") is None or not MODEL.is_file(),
                          reason="needs decision_sdk and the EmbeddingGemma file")

OPTIONS = [Option("entertainment", "Rules and limits for entertaining guests and customers"),
           Option("business_travel", "Per diem, lodging and travel allowances for business trips"),
           Option("advances", "Cash advances, advance payment limits and settling advances"),
           Option("approval", "Who has authority to approve spending, and approval tiers")]
INSTRUCTIONS = "Place the concept in the right context."


# --- no SDK needed ---

def test_the_name_ignores_option_order_and_changes_with_the_content():
    spec = PickSpec(OPTIONS)
    assert spec_name(spec) == spec_name(PickSpec(list(reversed(OPTIONS))))
    assert spec_name(spec) != spec_name(PickSpec(OPTIONS, allow_other=False))
    assert spec_name(spec) != spec_name(PickSpec(OPTIONS, instructions="other words"))
    assert spec_name(spec) != spec_name(PickSpec(OPTIONS[:3]))
    assert spec_name(spec).startswith("pick_") and len(spec_name(spec)) == len("pick_") + 16


def test_the_config_has_one_choice_per_spec_with_other_marked_uncertain():
    text = build_config_text("/models/gemma.litertlm", [PickSpec(OPTIONS, instructions=INSTRUCTIONS), PickSpec(OPTIONS[:2], allow_other=False)])
    config = yaml.safe_load(text)
    assert config["models"] == {"decision": "/models/gemma.litertlm"}                 # no translator
    assert len(config["decisions"]) == 2
    first = config["decisions"][spec_name(PickSpec(OPTIONS, instructions=INSTRUCTIONS))]
    assert first["kind"] == "choice" and first["instructions"] == INSTRUCTIONS
    assert first["criteria"][OTHER] == {"description": OTHER_DESCRIPTION, "uncertain": True}
    assert first["criteria"]["approval"] == {"description": OPTIONS[3].description}
    no_other = config["decisions"][spec_name(PickSpec(OPTIONS[:2], allow_other=False))]
    assert OTHER not in no_other["criteria"] and "uncertain" not in str(no_other)


def test_awkward_keys_and_descriptions_survive_the_yaml_round_trip():
    odd = [Option("ctx: a #1", "Contains: colons, 'quotes', and \"double quotes\""), Option("ctx_b", "Tiếp khách và hoàn ứng")]
    config = yaml.safe_load(build_config_text("/m", [PickSpec(odd)]))
    criteria = next(iter(config["decisions"].values()))["criteria"]
    assert criteria["ctx: a #1"]["description"] == odd[0].description and criteria["ctx_b"]["description"] == "Tiếp khách và hoàn ứng"


def test_scoring_is_refused_and_the_class_satisfies_the_protocols():
    decider = DecisionLiteDecider(MODEL)
    assert isinstance(decider, Decider) and isinstance(decider, Preparable)
    with pytest.raises(DecisionError, match="CompositeDecider"):
        decider.score("q", ["a"])


def test_prepare_with_nothing_new_makes_no_load():
    decider = DecisionLiteDecider(MODEL)
    decider.prepare([])
    assert decider.reloads == 0


# --- with the real model ---

@live
def test_pick_places_text_and_reports_probabilities():
    with DecisionLiteDecider(MODEL) as decider:
        decider.prepare([PickSpec(OPTIONS, instructions=INSTRUCTIONS)])
        pick = decider.pick("The Director of Finance approves spending above the cap.", OPTIONS, instructions=INSTRUCTIONS)
        assert pick.key == "approval" and pick.ranked()[0] == "approval"
        assert set(pick.probabilities) == {o.key for o in OPTIONS} | {OTHER}
        assert sum(pick.probabilities.values()) == pytest.approx(1.0) and 0 < pick.confidence <= 1
        assert decider.reloads == 1


@live
def test_text_that_fits_nothing_comes_back_as_other_only_when_other_is_allowed():
    with DecisionLiteDecider(MODEL) as decider:
        text = "The company logo must be printed in blue."
        assert decider.pick(text, OPTIONS, instructions=INSTRUCTIONS).key is None
        forced = decider.pick(text, OPTIONS, allow_other=False, instructions=INSTRUCTIONS)
        assert forced.key in {o.key for o in OPTIONS} and OTHER not in forced.probabilities


@live
def test_a_known_option_set_never_reloads_and_an_unknown_one_does_once():
    with DecisionLiteDecider(MODEL) as decider:
        decider.prepare([PickSpec(OPTIONS, instructions=INSTRUCTIONS)])
        decider.pick("How much can we spend on entertaining clients?", OPTIONS, instructions=INSTRUCTIONS)
        decider.pick("Who can approve over-limit expenses?", list(reversed(OPTIONS)), instructions=INSTRUCTIONS)
        assert decider.reloads == 1                                   # same set, other order: no reload
        decider.pick("Rent for offices", OPTIONS[:2], instructions=INSTRUCTIONS)
        assert decider.reloads == 2                                   # a new set registered itself


@live
def test_with_auto_prepare_off_an_unknown_set_is_an_error_and_replace_prunes():
    with DecisionLiteDecider(MODEL, auto_prepare=False) as decider:
        with pytest.raises(DecisionError, match="not prepared"):
            decider.pick("x", OPTIONS)
        decider.prepare([PickSpec(OPTIONS), PickSpec(OPTIONS[:2])])
        assert decider.pick("Who can approve over-limit expenses?", OPTIONS).key == "approval"
        decider.prepare([PickSpec(OPTIONS)], replace=True)
        with pytest.raises(DecisionError, match="not prepared"):
            decider.pick("x", OPTIONS[:2])


@live
def test_the_composite_picks_with_decisionlite_and_scores_with_another_decider():
    with DecisionLiteDecider(MODEL) as picker:
        scorer = FakeDecider(scores=[[0.9, 0.1]])
        both = CompositeDecider(picker, scorer)
        both.prepare([PickSpec(OPTIONS)])
        assert both.pick("Who can approve over-limit expenses?", OPTIONS).key == "approval"
        assert both.score("q", ["a", "b"]) == [0.9, 0.1]


@live
def test_the_model_loads_once_however_many_threads_call_it(monkeypatch):
    """Concurrent picks from asyncio threads used to load the model once per thread (160 MB and seconds each)
    until the process was killed. The SDK now lends instances from a fixed pool."""
    import decision_sdk.decision_stage as stage_module
    loads: list[str] = []
    original = stage_module.DecisionStage._ensure_loaded

    def traced(self):
        if self._maker is None:
            loads.append(threading.current_thread().name)
        return original(self)

    monkeypatch.setattr(stage_module.DecisionStage, "_ensure_loaded", traced)
    with DecisionLiteDecider(MODEL) as decider:
        decider.prepare([PickSpec(OPTIONS, instructions=INSTRUCTIONS)])

        async def many():
            return await asyncio.gather(*[decider.apick(f"question {i}: who approves spending?", OPTIONS,
                                                        instructions=INSTRUCTIONS) for i in range(6)])

        first, second = asyncio.run(many()), asyncio.run(many())              # two rounds: asyncio.run makes new threads
        decider.prepare([PickSpec(OPTIONS[:2])])                              # and a reload in between
        assert all(p.key == "approval" for p in first + second)
    assert len(loads) == 1
