"""The translator and its gate. No model: a scripted client stands in for the LLM."""
import asyncio

import pytest

from llm import FakeLlmClient, LlmError
from llm.translate import Glossary, Translator, _English, gate

GLOSSARY = Glossary.load()


def english(text: str) -> _English:
    return _English(english=text)


def flags(source: str, out: str) -> list[str]:
    return gate(source, out, GLOSSARY)


# --- the gate ---

def test_a_faithful_translation_passes():
    assert flags("Mức phụ cấp lưu trú không bao gồm thuế giá trị gia tăng và không được bù trừ giữa các năm.",
                 "The accommodation allowance does not include VAT and cannot be carried over between years.") == []


def test_a_missing_amount_is_caught():
    result = flags("Thẩm quyền phê duyệt của Tổng Giám đốc đến 3 tỷ đồng.", "The General Director's approval authority is limited.")
    assert any("missing numbers ['3']" in f for f in result)


def test_an_invented_amount_is_caught():
    result = flags("Mức phụ cấp lưu trú là bao nhiêu một ngày?", "What is the accommodation allowance of 600.000 dong per day?")
    assert any("invented numbers" in f for f in result)


def test_thousands_separators_do_not_matter():
    assert flags("Tạm ứng tối đa 5.000.000 đồng/xe/tháng.", "The maximum cash advance is 5,000,000 dong per vehicle per month.") == []


def test_a_statement_turned_into_a_question_is_caught():
    result = flags("Thẩm quyền phê duyệt của Tổng Giám đốc đến 3 tỷ đồng.", "What is the General Director's approval authority up to 3 billion?")
    assert any("question" in f for f in result)


def test_empty_answer_vietnamese_preamble_and_currency_are_caught():
    assert flags("Xin chào.", "") == ["empty answer"]
    assert any("Vietnamese" in f for f in flags("Phòng Kiểm toán nội bộ kiểm tra chi phí.", "Internal audit kiểm tra expenses."))
    assert any("preamble" in f for f in flags("Phòng Kiểm toán nội bộ kiểm tra chi phí.", "Here's my translation: Internal audit checks expenses."))
    assert any("currency" in f for f in flags("Định mức 2 triệu đồng.", "The limit is $2 million."))


def test_a_glossary_term_must_be_used():
    result = flags("Phải hoàn ứng trong vòng 10 ngày.", "Reimbursement is due within 10 days.")
    assert any("hoàn ứng" in f and "settle the advance" in f for f in result)


def test_a_stem_match_accepts_other_word_forms():
    assert flags("Hoàn ứng chậm quá 30 ngày sẽ bị trừ vào lương kỳ tiếp theo.",
                 "Settling the advance more than 30 days late will result in a deduction from the next salary period.") == []


def test_a_glossary_term_copied_into_an_unrelated_sentence_is_caught():
    result = flags("Chi phí thuê văn phòng chi nhánh phải có hợp đồng thuê hợp lệ.", "Business travel expenses must be put into an approved contract.")
    assert any("business travel expenses" in f and "does not mention" in f for f in result)


def test_a_common_word_is_not_treated_as_contamination():
    assert flags("Hạn mức chi tiêu là 5 triệu đồng.", "The spending limit is 5 million dong.") == []


def test_acceptance_minutes_is_rejected_for_the_acceptance_record():
    result = flags("Hồ sơ gồm biên bản nghiệm thu.", "The file includes the acceptance minutes.")
    assert any("acceptance record" in f for f in result)


# --- the translator ---

def test_a_passing_answer_costs_one_call():
    llm = FakeLlmClient([english("The maximum entertainment expense limit is 2 million dong per person.")])
    result = Translator(llm).translate("Định mức chi phí tiếp khách tối đa là 2 triệu đồng/người.")
    assert (result.ok, result.attempts, result.flags) == (True, 1, [])
    assert result.text.startswith("The maximum entertainment")
    assert len(llm.requests) == 1


def test_the_system_prompt_carries_the_glossary_and_the_examples():
    llm = FakeLlmClient([english("Spending above the limit needs approval.")])
    Translator(llm).translate("Chi vượt định mức cần phê duyệt.")
    system = llm.requests[0]["system"]
    assert "định mức = spending limit" in system
    assert "Director of the Finance Administration Division" in system
    assert "carried over to the next quarter" in system        # a few-shot example
    assert llm.requests[0]["prompt"] == "Chi vượt định mức cần phê duyệt."


def test_a_rejected_answer_is_retried_with_the_reasons():
    llm = FakeLlmClient([english("The General Director approves."),
                         english("The General Director's approval authority is up to 3 billion dong.")])
    result = Translator(llm).translate("Thẩm quyền phê duyệt của Tổng Giám đốc đến 3 tỷ đồng.")
    assert (result.ok, result.attempts) == (True, 2)
    retry_prompt = llm.requests[1]["prompt"]
    assert retry_prompt.startswith("Thẩm quyền phê duyệt của Tổng Giám đốc đến 3 tỷ đồng.")
    assert "[Fix:" in retry_prompt and "The General Director approves." in retry_prompt and "missing numbers ['3']" in retry_prompt


def test_it_gives_up_after_the_retries_and_reports_why():
    llm = FakeLlmClient([english("Approved."), english("Still approved.")])
    result = Translator(llm).translate("Thẩm quyền phê duyệt của Tổng Giám đốc đến 3 tỷ đồng.")
    assert (result.ok, result.attempts) == (False, 2)
    assert result.text == "Still approved." and any("missing numbers" in f for f in result.flags)


def test_retries_can_be_turned_off():
    llm = FakeLlmClient([english("Approved.")])
    result = Translator(llm, retries=0).translate("Thẩm quyền phê duyệt của Tổng Giám đốc đến 3 tỷ đồng.")
    assert (result.ok, result.attempts) == (False, 1)


def test_a_dead_endpoint_is_an_error_and_not_a_bad_translation():
    llm = FakeLlmClient([LlmError("down")])
    with pytest.raises(LlmError):
        Translator(llm).translate("Tiếp khách tối đa bao nhiêu?")


def test_empty_text_makes_no_call():
    llm = FakeLlmClient([])
    assert Translator(llm).translate("   ").ok is True
    assert llm.requests == []


def test_the_async_path_gives_the_same_result():
    llm = FakeLlmClient([english("What is the maximum for entertaining guests and clients?")])
    result = asyncio.run(Translator(llm).atranslate("Tiếp khách tối đa bao nhiêu?"))
    assert (result.ok, result.attempts) == (True, 1)


# --- the glossary file ---

def test_every_term_has_a_stem_and_the_file_loads():
    assert len(GLOSSARY.terms) >= 10 and len(GLOSSARY.examples) >= 3
    assert all(term.expect and term.vi for term in GLOSSARY.terms)


def test_the_examples_pass_their_own_gate():
    for vi, en in GLOSSARY.examples:
        assert gate(vi, en, GLOSSARY) == [], vi
