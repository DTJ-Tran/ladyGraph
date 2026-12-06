"""LiteRtLlmClient: structured output by constrained decoding, the instruction fallback, repair, one call at a time, config, the Translator on top.
The engine is a fake, so nothing here needs `litert_lm` or a model file; the last test runs the real model when LITERT_LLM_MODEL names one."""
import asyncio
import json
import os
import threading
import time
from pathlib import Path

import pytest
from pydantic import BaseModel

from ladygraph.core.concept import extraction_schema
from ladygraph.llm import LiteRtLlmClient, LlmConfig, LlmError, LlmOutputError
from ladygraph.llm.adk import create_client
from ladygraph.llm.translate import Glossary, Translator


class Answer(BaseModel):
    english: str


class FakeEngine:
    """Returns scripted texts and records every request. A reply that is an Exception is raised."""

    def __init__(self, *replies, delay: float = 0.0):
        self.replies, self.requests, self.delay = list(replies), [], delay
        self.running = self.max_running = 0
        self.closed = False

    def generate(self, system, prompt, json_schema, max_output_tokens):
        self.running += 1
        self.max_running = max(self.max_running, self.running)
        try:
            self.requests.append({"system": system, "prompt": prompt, "json_schema": json_schema, "max_output_tokens": max_output_tokens})
            time.sleep(self.delay)
            reply = self.replies.pop(0)
            if isinstance(reply, Exception):
                raise reply
            return reply
        finally:
            self.running -= 1

    def close(self):
        self.closed = True


def client(*replies, **kwargs) -> tuple[LiteRtLlmClient, FakeEngine]:
    engine = FakeEngine(*replies, delay=kwargs.pop("delay", 0.0))
    return LiteRtLlmClient("/models/gemma-4-E2B-it-gpu.litertlm", engine=engine, **kwargs), engine


def test_the_schema_is_sent_for_constrained_decoding_and_the_answer_is_parsed():
    llm, engine = client('{"english": "Ceiling is 200%"}')
    out = llm.complete("translate", "Mức trần 200%", Answer)
    assert out == Answer(english="Ceiling is 200%") and llm.model == "gemma-4-E2B-it-gpu.litertlm"
    req = engine.requests[0]
    assert req["json_schema"] == Answer.model_json_schema() and req["system"] == "translate" and req["max_output_tokens"] == 2048
    assert (llm.usage.calls, llm.usage.repairs) == (1, 0)


def test_the_real_extraction_schema_goes_through_as_it_is():
    found = extraction_schema(["rule", "unit"], ["APPLIES_TO"], 40)
    llm, engine = client(json.dumps({"candidates": [{"word": "a", "type": "rule", "description": "d", "quote": "q"}], "relations": []}))
    assert llm.complete("s", "p", found).candidates[0].type == "rule"
    assert "$defs" in engine.requests[0]["json_schema"]                      # nested models travel with their $ref, no rewriting


def test_a_schema_the_engine_refuses_falls_back_to_an_instruction_and_is_remembered(caplog):
    llm, engine = client(RuntimeError("unsupported keyword"), '```json\n{"english": "fenced"}\n```', '{"english": "again"}')
    assert llm.complete("sys", "p", Answer).english == "fenced"               # the fence is stripped
    first, second = engine.requests[0], engine.requests[1]
    assert first["json_schema"] is not None and second["json_schema"] is None
    assert "ONE JSON object" in second["system"] and second["system"].startswith("sys\n\n")
    assert llm.complete("sys", "p", Answer).english == "again"
    assert engine.requests[2]["json_schema"] is None and engine.requests[2]["system"].startswith("sys\n\n")   # not tried again
    assert caplog.text.count("could not constrain") == 1 and llm.usage.calls == 3


def test_a_wrong_answer_is_repaired_once_with_the_error_in_the_prompt():
    llm, engine = client('{"translation": "wrong key"}', '{"english": "fixed"}')
    assert llm.complete("s", "the text", Answer).english == "fixed"
    retry = engine.requests[1]["prompt"]
    assert "the text" in retry and '{"translation": "wrong key"}' in retry and "does not match the schema" in retry
    assert llm.usage.repairs == 1 and llm.usage.calls == 2


def test_an_answer_that_never_matches_is_an_output_error():
    llm, _ = client("not json", "still not json")
    with pytest.raises(LlmOutputError, match="Answer"):
        llm.complete("s", "p", Answer)
    llm, _ = client("not json", repair_attempts=0)
    with pytest.raises(LlmOutputError):
        llm.complete("s", "p", Answer)


def test_an_engine_failure_without_a_constraint_is_an_llm_error():
    llm, _ = client(RuntimeError("gpu lost"), RuntimeError("gpu lost"), constrained=False)
    with pytest.raises(LlmError, match="generation failed"):
        llm.complete("s", "p", Answer)


def test_calls_are_serialized_because_the_engine_is_not_thread_safe():
    llm, engine = client(*['{"english": "x"}'] * 4, delay=0.05)
    threads = [threading.Thread(target=llm.complete, args=("s", "p", Answer)) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert engine.max_running == 1 and llm.usage.calls == 4


def test_acomplete_is_the_same_call_in_a_thread():
    llm, _ = client('{"english": "async"}')
    assert asyncio.run(llm.acomplete("s", "p", Answer)).english == "async"


def test_the_client_closes_its_engine_and_works_as_a_context_manager():
    engine = FakeEngine('{"english": "x"}')
    with LiteRtLlmClient("/m/model.litertlm", engine=engine) as llm:
        llm.complete("s", "p", Answer)
    assert engine.closed


def test_a_missing_model_file_is_an_error_when_the_engine_is_first_needed(tmp_path):
    pytest.importorskip("litert_lm")
    llm = LiteRtLlmClient(tmp_path / "nope.litertlm")
    with pytest.raises(LlmError, match="not found"):
        llm.complete("s", "p", Answer)


def test_the_config_selects_the_backend_and_the_device(tmp_path):
    cfg = LlmConfig(backend="litert", model=str(tmp_path / "m.litertlm"), device="gpu", max_output_tokens=512, thinking="off", repair_attempts=2)
    llm = LiteRtLlmClient.from_config(cfg)
    assert (llm._device, llm.max_output_tokens, llm.repair_attempts, llm._thinking, llm.model) == ("gpu", 512, 2, "off", "m.litertlm")
    assert isinstance(create_client(cfg), LiteRtLlmClient)
    with pytest.raises(ValueError, match="backend='litert'"):
        LiteRtLlmClient.from_config(LlmConfig(backend="litellm", model="m"))


def test_the_translator_runs_on_the_local_client_and_its_gate_still_decides(tmp_path):
    glossary = tmp_path / "g.yaml"
    glossary.write_text("terms:\n  - {vi: [tổng giám đốc], en: General Director, expect: [general director]}\n", encoding="utf-8")
    llm, engine = client('{"english": "The boss approves."}', '{"english": "The General Director approves."}')
    result = Translator(llm, Glossary.load(glossary)).translate("Tổng giám đốc phê duyệt.")
    assert result.ok and result.attempts == 2 and result.text == "The General Director approves."
    assert "rejected" in engine.requests[1]["prompt"] and "General Director" in engine.requests[0]["system"]


MODEL = os.environ.get("LITERT_LLM_MODEL", "")


@pytest.mark.skipif(not MODEL or not Path(MODEL).is_file() or pytest.importorskip("litert_lm") is None,
                    reason="needs litert_lm and a .litertlm LLM file: set LITERT_LLM_MODEL")
def test_the_real_model_translates_with_the_gate_and_is_reproducible():
    with LiteRtLlmClient(MODEL, device=os.environ.get("LITERT_LLM_DEVICE", "cpu")) as llm:
        translator = Translator(llm)                                          # the packaged glossary
        text = "Mức chi hội thảo tối đa 2 triệu đồng/người."
        first, second = translator.translate(text), translator.translate(text)
        assert first.ok and "2 million" in first.text
        assert first.text == second.text                                       # greedy sampling: the same answer twice


# ---------- plain text ----------

def test_complete_text_asks_for_no_schema_strips_the_answer_and_counts_one_call():
    engine = FakeEngine("  [1] one\n[2] two \n")
    client = LiteRtLlmClient("/models/m.litertlm", engine=engine)
    assert client.complete_text("sys", "prompt") == "[1] one\n[2] two"
    assert engine.requests[0]["json_schema"] is None and engine.requests[0]["system"] == "sys" and client.usage.calls == 1


def test_complete_text_reports_an_engine_failure_as_an_llm_error_and_the_async_form_agrees():
    client = LiteRtLlmClient("/models/m.litertlm", engine=FakeEngine(RuntimeError("gpu lost"), "ok"))
    with pytest.raises(LlmError, match="gpu lost"):
        client.complete_text("s", "p")
    assert asyncio.run(client.acomplete_text("s", "p")) == "ok"


def test_the_fake_client_answers_plain_text_requests_with_strings_only():
    from ladygraph.llm.fake import FakeLlmClient
    fake = FakeLlmClient(["plain", lambda s, p, schema: f"{p}!"])
    assert fake.complete_text("s", "a") == "plain" and fake.complete_text("s", "b") == "b!" and fake.requests[0]["schema"] is None
    with pytest.raises(AssertionError, match="string"):
        FakeLlmClient([Answer(english="x")]).complete_text("s", "p")
