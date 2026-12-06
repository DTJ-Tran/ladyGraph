"""FieldTriage: a Decider decides once per kind of field whether it is knowledge, and the answer is saved."""
import json
from datetime import datetime
from pathlib import Path

import pytest

from core.validity import DEFAULT_TZ
from decision import FakeDecider, Option
from decision.base import OTHER, DecisionError, Pick
from sources.json import JsonSource, JsonSourceConfig
from sources.triage import FieldTriage, value_type

NOW = datetime(2026, 6, 1, tzinfo=DEFAULT_TZ)
SETTING_WORDS = ("switch", "e-mail", "channel", "number")          # what the scripted decider calls a setting


def scripted(p_setting: float = 0.9):
    """A decider that calls a field a setting when its description mentions one of SETTING_WORDS."""
    def reply(text, options, allow_other):
        if any(w in text for w in SETTING_WORDS):
            return Pick("setting", {"knowledge": 1 - p_setting, "setting": p_setting, OTHER: 0.0}, p_setting)
        return Pick("knowledge", {"knowledge": 0.9, "setting": 0.05, OTHER: 0.05}, 0.9)
    return reply


def decider(*replies) -> FakeDecider:
    return FakeDecider(picks=list(replies) or [scripted()] * 50)


BLUEPRINT = {"rules": [
    {"id": "a", "label": "Complaints", "enabled": True, "notify": "ops@example.com", "action": "refuse the question"},
    {"id": "b", "label": "Refunds", "enabled": False, "notify": "fin@example.com", "action": "send to the desk"},
]}


def source(tmp_path: Path, triage_decider=None, rules=None, **triage) -> JsonSource:
    (tmp_path / "bp.json").write_text(json.dumps(BLUEPRINT), encoding="utf-8")
    entry = {"name": "bp", "scheme": "bp", "path": "bp.json", "triage": {"cache": "triage.json", **triage},
             "rules": rules or [{"pointer": "/rules/*", "kind": "escalation rule", "id": "id", "title": "label"}]}
    return JsonSource(JsonSourceConfig.model_validate(entry), tmp_path, triage_decider)


def fields_of(doc) -> list[str]:
    return [p.address.split("#")[1] for p in doc.passages]


# ---------- value types ----------

def test_value_type_is_a_stable_english_phrase():
    assert value_type(True) == "a yes or no switch" and value_type(5) == "a number"
    assert value_type("ops@example.com") == "an e-mail address"
    assert value_type("https://example.com/x") == "a web address"
    assert value_type("2026-01-01") == "a date" and value_type("direct_rag") == "a short identifier"
    assert value_type("tiếp khách") == "a short phrase"
    assert value_type("Fixed assets are not the same as supplies, and are depreciated.") == "a sentence"
    assert value_type(["a b", "c d"]) == "a list where each item is a short phrase"
    assert value_type([]) == "an empty list" and value_type({"k": 1}) == "a group of fields"
    assert value_type("a") == value_type("b")                                 # the same kind of value: the same phrase


# ---------- the decision ----------

def test_a_confident_setting_is_dropped_and_knowledge_is_kept(tmp_path):
    src = source(tmp_path, decider())
    doc = src.read("finance", "rules~a")
    assert fields_of(doc) == ["label", "action"]                              # enabled (a switch) and notify (an e-mail) are gone
    assert {k.split(" | ")[1]: v["keep"] for k, v in src.triage.decisions.items()} == {
        "enabled": False, "notify": False, "action": True}


def test_one_decision_per_kind_of_field_not_per_value(tmp_path):
    ask = decider()
    src = source(tmp_path, ask)
    src.manifest("finance", NOW)                                              # both entries have the same three field kinds
    assert len(ask.pick_requests) == 3
    src.read("finance", "rules~a")
    src.read("finance", "rules~b")
    assert len(ask.pick_requests) == 3                                        # nothing is asked twice
    assert 'Field "notify" of a escalation rule: it holds an e-mail address.' in [r["text"] for r in ask.pick_requests]


def test_decisions_are_saved_and_a_later_run_needs_no_model(tmp_path):
    first = source(tmp_path, decider())
    expected = first.read("finance", "rules~a")
    saved = json.loads((tmp_path / "triage.json").read_text(encoding="utf-8"))
    assert saved["format"] == "ladygraph/field-triage/v1"
    notify = saved["decisions"]["escalation rule | notify | an e-mail address"]
    assert notify["keep"] is False and notify["decided_by"] == "fake/decider" and notify["p_setting"] == 0.9

    later = source(tmp_path)                                                  # no decider at all
    assert later.read("finance", "rules~a") == expected                       # the same Document, so the same fingerprints
    assert later.manifest("finance", NOW) == first.manifest("finance", NOW)


def test_editing_the_saved_file_overrides_the_model(tmp_path):
    source(tmp_path, decider()).manifest("finance", NOW)
    path = tmp_path / "triage.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["decisions"]["escalation rule | notify | an e-mail address"]["keep"] = True
    path.write_text(json.dumps(data), encoding="utf-8")
    assert "notify" in fields_of(source(tmp_path).read("finance", "rules~a"))
    data["decisions"].pop("escalation rule | notify | an e-mail address")      # delete an entry to decide it again
    path.write_text(json.dumps(data), encoding="utf-8")
    ask = decider()
    assert "notify" not in fields_of(source(tmp_path, ask).read("finance", "rules~a"))
    assert len(ask.pick_requests) == 1


# ---------- fail open ----------

def test_an_unsure_or_weak_answer_keeps_the_field(tmp_path):
    unsure = lambda text, options, allow_other: Pick(None, {"knowledge": 0.3, "setting": 0.3, OTHER: 0.4}, 0.4)
    assert "notify" in fields_of(source(tmp_path, FakeDecider(picks=[unsure] * 9)).read("finance", "rules~a"))
    (tmp_path / "w").mkdir()
    weak = source(tmp_path / "w", decider(scripted(0.6)), drop_threshold=0.7)
    assert "notify" in fields_of(weak.read("finance", "rules~a"))             # a setting at 0.6 is below the 0.7 threshold


def test_a_model_error_keeps_the_field_and_is_not_saved(tmp_path):
    src = source(tmp_path, FakeDecider(picks=[DecisionError("model down")] * 9))
    assert fields_of(src.read("finance", "rules~a")) == ["label", "enabled", "notify", "action"]
    assert not (tmp_path / "triage.json").exists()                            # asked again next time


# ---------- what is never judged ----------

def test_fields_the_author_chose_are_never_sent_to_the_decider(tmp_path):
    ask = decider()
    rules = [{"pointer": "/rules/*", "kind": "escalation rule", "id": "id", "title": "label",
              "labels": {"notify": "Who to tell"}, "render": {"action": "text"}}]
    src = source(tmp_path, ask, rules=rules)
    assert fields_of(src.read("finance", "rules~a")) == ["label", "notify", "action"]   # notify is labeled, so kept; enabled is judged
    asked = [r["text"] for r in ask.pick_requests]
    assert asked == ['Field "enabled" of a escalation rule: it holds a yes or no switch.']        # only the unmentioned field


def test_the_title_and_an_id_that_is_the_title_are_never_judged(tmp_path):
    (tmp_path / "bp.json").write_text(json.dumps({"glossary": [{"term": "laptop", "note": "A portable computer"}]}),
                                      encoding="utf-8")
    ask = FakeDecider(picks=[lambda t, o, a: Pick("setting", {"knowledge": 0.0, "setting": 1.0, OTHER: 0.0}, 1.0)] * 9)
    cfg = {"name": "g", "scheme": "bp", "path": "bp.json", "triage": {"cache": "t.json"},
           "rules": [{"pointer": "/glossary/*", "kind": "glossary", "id": "term", "title": "term"}]}
    doc = JsonSource(JsonSourceConfig.model_validate(cfg), tmp_path, ask).read("finance", "glossary~laptop")
    assert [p.text for p in doc.passages] == ["term: laptop"]                 # a decider that calls everything a setting
    assert [r["text"] for r in ask.pick_requests] == ['Field "note" of a glossary: it holds a short phrase.']


def test_without_a_triage_section_nothing_changes(tmp_path):
    (tmp_path / "bp.json").write_text(json.dumps(BLUEPRINT), encoding="utf-8")
    plain = JsonSource(JsonSourceConfig(name="bp", scheme="bp", path="bp.json",
                                        rules=[{"pointer": "/rules/*", "id": "id", "title": "label"}]), tmp_path)
    assert fields_of(plain.read("finance", "rules~a")) == ["label", "enabled", "notify", "action"]
    assert plain.triage is None


def test_decisions_work_with_the_real_option_set(tmp_path):
    ask = decider()
    source(tmp_path, ask).manifest("finance", NOW)
    request = ask.pick_requests[0]
    assert [o.key for o in request["options"]] == ["knowledge", "setting"] and request["allow_other"] is True
    assert isinstance(request["options"][0], Option)
