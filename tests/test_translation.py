"""Aligned translation, escalation and verification. The models are plain functions or a FakeLlmClient: no model file is needed."""
import pytest
from pydantic import ValidationError

from ladygraph.core.normalize import faithful
from ladygraph.llm.fake import FakeLlmClient
from ladygraph.translation import (AlignedConfig, AlignedTranslator, LlmVerifier, Step, Verdict, escalate, make_check, numbers_match, parse_numbered,
                                   segments, verifier_check)

PASSAGE = "Rule 1.  The limit is 5.5 per person.\n\n  Approved by Office A.\nRule 1.  The limit is 5.5 per person."


# ---------- segments ----------

def test_segments_carry_offsets_into_the_faithful_passage_and_skip_blank_lines():
    passage, segs = segments(PASSAGE)
    assert passage == faithful(PASSAGE) and len(segs) == 3
    assert all(passage[s.start:s.start + s.length] == s.text for s in segs)
    assert [s.text for s in segs] == ["Rule 1. The limit is 5.5 per person.", "Approved by Office A.", "Rule 1. The limit is 5.5 per person."]
    assert segs[2].start > segs[0].start + segs[0].length                     # a repeated line is found where it is, not at the first copy


def test_segments_of_an_empty_text_are_empty():
    assert segments("  \n\n")[1] == []


# ---------- the numbered reply ----------

def test_parse_numbered_ignores_noise_out_of_range_numbers_and_repeats():
    reply = "Here you go:\n[1] first\n[2]   second  \n[2] again\n[9] out of range\n[0] zero\nnot numbered"
    assert parse_numbered(reply, 3) == {1: "first", 2: "second"}


def test_numbers_match_compares_numbers_as_a_multiset():
    assert numbers_match("a 5.5 and 10%", "10% and 5.5") and not numbers_match("limit 5", "limit 50") and not numbers_match("1 1", "1")


# ---------- the translator ----------

def numbered_model(drop=(), log=None):
    """A model that answers numbered requests with `T:<line>`, leaving out the numbers in `drop`, and single requests with `S:<line>`."""
    def ask(prompt):
        log is not None and log.append(prompt)
        if "[1]" in prompt:
            lines = [ln for ln in prompt.splitlines() if ln.startswith("[")]
            return "\n".join(f"[{i}] T:{ln.split('] ', 1)[1]}" for i, ln in enumerate(lines, 1) if i not in drop)
        return "S:" + prompt.rsplit("\n\n", 1)[1]
    return ask


def test_a_valid_numbered_reply_is_used_whole_in_one_call():
    log = []
    out = AlignedTranslator(numbered_model(log=log)).translate(PASSAGE, hint="\n\nTerms: x = y")
    assert len(log) == 1 and out.first_try_ok and out.refilled == 0
    assert out.translations[1] == "T:Approved by Office A." and out.numbers_ok == [True, True, True]
    assert log[0].endswith("Terms: x = y")                                      # the hint reaches the prompt


def test_missing_numbers_are_translated_again_one_by_one_and_only_those():
    log = []
    out = AlignedTranslator(numbered_model(drop={2}, log=log)).translate(PASSAGE)
    assert not out.first_try_ok and out.refilled == 1 and len(log) == 2
    assert out.translations == ["T:Rule 1. The limit is 5.5 per person.", "S:Approved by Office A.", "T:Rule 1. The limit is 5.5 per person."]


def test_a_changed_number_is_flagged_per_segment():
    out = AlignedTranslator(lambda p: "[1] The limit is 6\n[2] ok\n[3] ok").translate(PASSAGE)
    assert out.numbers_ok == [False, True, False]                              # 5.5 became 6, and the third lost both numbers


def test_the_default_wording_names_no_language_and_the_config_injects_one():
    default = AlignedConfig().numbered("[1] x")
    assert "Vietnamese" not in default and "bank" not in default
    custom = AlignedConfig(source_language="German", domain="contract clauses").numbered("[1] x")
    assert "German" in custom and "contract clauses" in custom
    with pytest.raises(ValidationError):
        AlignedConfig(langauge="x")


# ---------- escalation ----------

def check(source, translation):
    return [] if translation.startswith("good") else ["bad"] * (1 + translation.count("!"))


def test_a_first_answer_that_passes_makes_no_further_call():
    calls = []
    steps = [Step("a", lambda s, h: "good a"), Step("b", lambda s, h: calls.append("b") or "good b")]
    out = escalate("src", steps, check)
    assert out.route == "first" and out.text == "good a" and out.ok and calls == []


def test_a_failing_first_answer_is_replaced_by_a_better_later_one():
    out = escalate("src", [Step("a", lambda s, h: "bad!"), Step("b", lambda s, h: "good b")], check)
    assert out.route == "escalated" and out.text == "good b" and out.ok and [a.step for a in out.attempts] == ["a", "b"]


def test_escalation_never_returns_something_worse_by_the_checks_own_count():
    out = escalate("src", [Step("a", lambda s, h: "bad"), Step("b", lambda s, h: "bad!!")], check)
    assert out.route == "first_kept" and out.text == "bad" and out.problems == ["bad"]


def test_an_empty_or_failed_later_step_never_replaces_the_answer():
    def boom(s, h):
        raise RuntimeError("endpoint down")
    out = escalate("src", [Step("a", lambda s, h: "bad"), Step("b", boom)], check)
    assert out.text == "bad" and out.route == "first_kept" and out.attempts[1].text == ""


def test_a_before_hook_can_add_to_the_hint_and_steps_run_in_order():
    seen = []
    steps = [Step("a", lambda s, h: "bad"),
             Step("search", lambda s, h: seen.append(h) or "bad", before=lambda s, p: f"found: {p[0]}"),
             Step("big", lambda s, h: seen.append(h) or "good")]
    out = escalate("src", steps, check, hint="base")
    assert out.text == "good" and seen == ["base\n\nfound: bad", "base"] and [a.step for a in out.attempts] == ["a", "search", "big"]


def test_escalate_needs_a_step():
    with pytest.raises(ValueError):
        escalate("x", [], check)


# ---------- checks ----------

def test_the_basic_check_reports_empty_answers_and_changed_numbers_and_takes_extra_checks():
    chk = make_check(extra=[lambda s, t: ["shouty"] if t.isupper() else []])
    assert chk("limit 5", "limit 5") == [] and chk("limit 5", " ") == ["empty answer"]
    assert chk("limit 5", "LIMIT 6") == ["numbers differ from the source", "shouty"]


# ---------- the verifier ----------

def verdict_reply(items):
    return lambda system, prompt, schema: schema.model_validate({"verdicts": items})


def test_verdicts_come_back_in_order_and_a_wrong_echo_is_not_trusted():
    pairs = [("c1", "Source one is long enough to echo", "T1"), ("c2", "Source two is long enough to echo", "T2")]
    llm = FakeLlmClient([verdict_reply([
        {"source_start": "Source one is long enough to echo", "verdict": "major", "errors": [{"type": "wrong_term", "source": "one", "correct": "1"}]},
        {"source_start": "Source ONE is long enough to echo", "verdict": "ok"}])])               # attached to the wrong item
    out = LlmVerifier(llm).verify(pairs)
    assert [(v.id, v.verdict) for v in out] == [("c1", "major"), ("c2", "unchecked")] and out[0].errors[0].type == "wrong_term"


def test_a_short_reply_leaves_the_missing_items_unchecked_and_batches_are_split():
    pairs = [(f"c{i}", f"Source number {i}", "t") for i in range(3)]
    llm = FakeLlmClient([verdict_reply([{"source_start": "Source number 0", "verdict": "ok"}]),
                         verdict_reply([{"source_start": "Source number 2", "verdict": "minor"}])])
    out = LlmVerifier(llm, batch=2).verify(pairs)
    assert [v.verdict for v in out] == ["ok", "unchecked", "minor"] and llm.usage.calls == 2


def test_the_verifier_check_fails_only_on_the_verdicts_it_is_told_to():
    class Fixed:
        def __init__(self, verdict): self.verdict = verdict
        def verify(self, pairs):
            from ladygraph.translation.verify import VerdictError
            return [Verdict(id="x", verdict=self.verdict, errors=[VerdictError(type="wrong_term", source="a", correct="b")])]
    assert verifier_check(Fixed("minor"))("s", "t") == [] and verifier_check(Fixed("ok"))("s", "t") == []
    assert verifier_check(Fixed("major"))("s", "t") == ["wrong_term: 'a' -> 'b'"]
    assert verifier_check(Fixed("minor"), fail_on=("minor", "major"))("s", "t")
