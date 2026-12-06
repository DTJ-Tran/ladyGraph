"""Glossary status: a proposed term is a hint to the translator and never rejects a translation; an approved term is enforced."""
import textwrap

from ladygraph.llm.translate import Glossary, gate

YAML = textwrap.dedent("""
    terms:
      - {vi: [tổng giám đốc], en: General Director, expect: [general director]}
      - {vi: [hội đồng quản trị], en: Board of Directors, status: proposed, kind: public, confidence: high, source: "own knowledge"}
""")


def _load(tmp_path):
    f = tmp_path / "g.yaml"
    f.write_text(YAML, encoding="utf-8")
    return Glossary.load(f)


def test_status_defaults_to_approved_and_expect_defaults_to_the_english(tmp_path):
    g = _load(tmp_path)
    assert [t.status for t in g.terms] == ["approved", "proposed"]
    assert g.terms[1].expect == ("board of directors",) and g.terms[1].confidence == "high" and g.terms[1].source == "own knowledge"


def test_the_gate_enforces_approved_terms_and_ignores_proposed_ones(tmp_path):
    g = _load(tmp_path)
    assert gate("Tổng giám đốc phê duyệt.", "The boss approves.", g)                 # approved term missing: rejected
    assert not gate("Hội đồng quản trị phê duyệt.", "The board approves.", g)        # proposed term missing: accepted
    assert not gate("Hội đồng quản trị phê duyệt.", "The Board of Directors approves.", g)


def test_a_bad_status_is_an_error(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("terms:\n  - {vi: [a], en: b, status: maybe}\n", encoding="utf-8")
    try:
        Glossary.load(f)
    except ValueError as e:
        assert "status" in str(e)
    else:
        raise AssertionError("a bad status was accepted")
