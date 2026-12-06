"""Entity kinds from the ingestion config: validation, ownership of text, keys, resolvers, tiers, pointers, the command line."""
import textwrap
from pathlib import Path

import pytest
import yaml

from core.model import DocVersion, Document, Passage
from core.normalize import faithful, fingerprint, passage_fingerprint
from sources.entities import EntityConfig, EntityEngine, fold, load_entities, main, report

EXAMPLE = Path(__file__).parents[1] / "docs/entity_kinds.example.yaml"

CONFIG = r"""
order: [form_code, document_code, abbreviation]
kinds:
  document_code:
    answer: title
    pattern: '(?<![\w.])(?P<doc>[A-ZĐ]{1,3}[.\-][A-ZĐ]{2,3}[.\-]\d{3})(?:[ ]?v(?P<ver>\d+(?:\.\d+)?))?(?![\w])'
    key: [doc]
    classes: {from: doc, by_prefix: {QT: process, "QĐ": regulation}}
    title: {strip: [numbers, extension, kinds], min_words: 2, reject: ['cấm sao chép', '^bước\b']}
    resolvers:
      - {type: metadata, code: policy_code}
      - {type: title, skip_title_matching: '^\s*(?:\d+[._ ]+)*(?:PL|MB)[ ]?\d'}
      - {type: text, pattern: '(?P<title>[^.;\n]{10,160}?)\s*\(Mã số:\s*{self}\)'}
  form_code:
    answer: title
    pattern: '(?<![\w.])(?P<form>(?:PL|MB)[ ]?\d{1,3}(?:[ ]?[A-Z])?)[ ]?[/.\-][ ]?{document_code}'
    key: [form, doc]
    title: {strip: [numbers, extension, kinds], min_words: 2, reject: ['cấm sao chép', '^bước\b']}
    resolvers:
      - {type: metadata, code: policy_code}
      - {type: text, pattern: '\|\s*\d*\s*\|\s*{self}\s*\|\s*(?P<title>[^|\n]{4,110})\|'}
      - {type: text, pattern: '{self}[ ]*\n+[ ]*(?P<title>[A-ZĐ][^\n]{8,120})'}
  abbreviation:
    answer: expansion
    pattern: '(?<![\w.])(?P<abbr>[A-ZĐ]{2,8})(?![\w.])'
    key: [abbr]
    resolvers:
      - type: text
        tier: A
        in_sections: 'viết tắt|giải thích'
        pattern: '(?m)^[ \t]*(?:[a-zđ]\)|[-•*])?[ \t]*{self}[ \t]*[:：][ \t]*(?P<title>[A-ZĐa-zđà-ỹ][^;\n]{2,90}?)[ \t]*(?:;|\.|$)'
      - type: text
        tier: B
        check: initials
        pattern: '(?m)^[ \t]*(?:[a-zđ]\)|[-•*]|\d+[.)])?[ \t]*{self}[ \t]*[:：][ \t]*(?P<title>[A-ZĐa-zđà-ỹ][^;\n]{2,90}?)[ \t]*(?:;|\.|$)'
      - {type: paren_initials, tier: B}
"""


def config(text=CONFIG) -> EntityConfig:
    return EntityConfig.model_validate(yaml.safe_load(text))


def doc(unit="d1", title="", passages=(), metadata=None) -> Document:
    ps = [Passage(address=f"t://s/{unit}#{i}", text=t, fingerprint=passage_fingerprint(t), section=sec)
          for i, (t, sec) in enumerate(passages)]
    return Document(address=f"t://s/{unit}", scope="s", unit=unit, shape="assemble",
                    version=DocVersion(file="f", metadata="m", passages="p"), title=title, passages=ps, metadata=metadata or {})


def build(*docs, text=CONFIG):
    return EntityEngine(config(text)).build(docs)


def p(text, section=""):
    return (text, section)


# ---------- the config ----------

def test_the_example_config_loads_and_every_kind_in_it_is_usable(tmp_path):
    c = load_entities(EXAMPLE)
    assert c.order == ["form_code", "document_code", "instrument_number", "abbreviation"]
    EntityEngine(c)                                                       # every regex compiles
    (tmp_path / "x.yaml").write_text("sources: []\n", encoding="utf-8")
    assert load_entities(tmp_path / "x.yaml") is None                     # no `entities:` section


@pytest.mark.parametrize("edit,message", [
    (lambda c: c["order"].pop(), "must list every kind exactly once"),
    (lambda c: c["kinds"]["form_code"].update(pattern="(?P<form>PL01) {nope}"), "is not a kind"),
    (lambda c: c["kinds"]["document_code"].update(pattern="(?P<doc>QT) {form_code}"), "in a loop"),
    (lambda c: c["kinds"]["document_code"].update(key=["missing"]), "not named groups"),
    (lambda c: c["kinds"]["document_code"].update(pattern="(?P<doc>[A-Z"), "not a valid regex"),
    (lambda c: c["kinds"]["document_code"]["resolvers"].append({"type": "text", "pattern": "{self}(?P<other>x)"}), "named group `title`"),
    (lambda c: c["kinds"]["document_code"]["resolvers"].append({"type": "text", "pattern": "(?P<title>x+) code"}), "must contain {self}"),
    (lambda c: c["kinds"]["document_code"]["resolvers"].append({"type": "metadata"}), "needs `code`"),
    (lambda c: c["kinds"]["document_code"]["resolvers"].append({"type": "paren_initials"}), "gives an expansion"),
    (lambda c: c["kinds"]["document_code"]["resolvers"].append({"type": "carrier-pigeon"}), "Input should be"),
    (lambda c: c["kinds"]["document_code"]["title"].update(reject=["("]), "not a valid regex"),
    (lambda c: c["kinds"]["document_code"].update(classes={"from": "ver", "by_prefix": {}}), "classes.from"),
])
def test_a_wrong_config_is_refused_with_a_message_that_says_what_is_wrong(edit, message):
    c = yaml.safe_load(CONFIG)
    edit(c)
    with pytest.raises(ValueError, match=message):
        EntityConfig.model_validate(c)


# ---------- finding things, and who owns the text ----------

def test_a_composite_kind_owns_its_text_so_the_document_inside_a_form_is_not_found_again():
    lex = build(doc(passages=[p("Dùng mẫu MB02 / QĐ.AA.007 v2.0 và theo QĐ.AA.007.")]))
    assert [e.key for e in lex.of("form_code")] == [("form_code", "mb02", "qdaa007")]
    assert [(e.key, e.passages) for e in lex.of("document_code")] == [(("document_code", "qdaa007"), 1)]    # only the standalone one


def test_spelling_variants_are_one_entry_and_the_same_form_of_two_documents_are_two():
    lex = build(doc(passages=[p("QD.CC.010 và QĐ.CC.010 và qđ-cc-010"), p("PL01 B / QĐ.AA.007, PL01B/QĐ.AA.007, MB02 / QĐ.BB.011 và MB02 / QĐ.AA.007")]))
    assert [e.key for e in lex.of("document_code")] == [("document_code", "qdcc010")]   # QD.CC.010 = QĐ.CC.010; the codes inside the forms belong to the forms
    assert lex.get("form_code", "PL01 B", "QĐ.AA.007").passages == 1 and lex.get("form_code", "PL01B", "QD.AA.007") is lex.get("form_code", "PL01 B", "QĐ.AA.007")
    assert lex.get("form_code", "MB02", "QĐ.BB.011") is not lex.get("form_code", "MB02", "QĐ.AA.007")
    assert fold("QĐ.AA.007") == fold("qd-aa-007") == "qdaa007"


def test_classes_come_from_the_start_of_a_key_group():
    lex = build(doc(passages=[p("QT.CC.020, QĐ.AA.007, QC.AA.001")]))
    assert {e.display: e.label for e in lex.of("document_code")} == {"QT.CC.020": "process", "QĐ.AA.007": "regulation", "QC.AA.001": ""}


# ---------- resolvers ----------

def test_the_metadata_resolver_gives_a_form_its_title_and_never_gives_that_title_to_the_document_inside_it():
    form = doc("f", "MB02 QĐ.AA.007 v2.0 DE NGHI THANH TOAN (1).docx", metadata={"policy_code": "MB02 / QĐ.AA.007 v2.0"})
    parent = doc("p", "QĐ.AA.007 v2.0 QUY DINH THUC HIEN QCTC (2).pdf", metadata={"policy_code": "QĐ.AA.007 v2.0"})
    lex = build(form, parent)
    assert lex.get("form_code", "MB02", "QĐ.AA.007").best().text == "DE NGHI THANH TOAN"
    assert lex.get("document_code", "QĐ.AA.007").best().text == "QUY DINH THUC HIEN QCTC"
    assert lex.get("document_code", "QĐ.AA.007").best().resolver == "document_code:1:metadata"


def test_the_title_resolver_skips_an_appendix_file_and_strips_codes_numbers_and_the_extension():
    lex = build(doc("a", "07. 6630 QĐ.BB.011 v1.0 BAN HANH QUY DINH CHAM DUT.pdf"),
                doc("b", "PL01B QT.CC.020 v1.1 HO SO MO TAI KHOAN THANH TOAN.pdf"))
    assert lex.get("document_code", "QĐ.BB.011").best().text == "BAN HANH QUY DINH CHAM DUT"
    assert lex.get("document_code", "QT.CC.020") is None                                 # the appendix file is not the title of its parent, so no entry


def test_text_resolvers_read_table_rows_header_lines_and_ma_so_and_the_first_resolver_in_the_config_wins():
    table = "| 1 | MB01/QĐ.BB.011 v1.0 | Đơn xin chấm dứt HĐLĐ |\n| 2 | MB02/QĐ.BB.011 v1.0 | Biên bản bàn giao |"
    header = "PHỤ LỤC PL01/QĐ.AA.007 v2.0\nQUY TRÌNH THỰC HIỆN THANH TOÁN CÁC KHOẢN CHI"
    maso = "Quy định quản lý và thanh toán một số khoản chi phí tại EXB (Mã số: QĐ.AA.007); căn cứ"
    lex = build(doc(passages=[p(table), p(header), p(maso)]))
    assert lex.get("form_code", "MB01", "QĐ.BB.011").best().text == "Đơn xin chấm dứt HĐLĐ"
    assert lex.get("form_code", "PL01", "QĐ.AA.007").best().text == "QUY TRÌNH THỰC HIỆN THANH TOÁN CÁC KHOẢN CHI"
    assert lex.get("document_code", "QĐ.AA.007").best().text.endswith("một số khoản chi phí tại EXB")
    both = build(doc("m", "MB01 QĐ.BB.011 DON XIN CHAM DUT", metadata={"policy_code": "MB01 / QĐ.BB.011"}),
                 doc("t", passages=[p(table)]))
    entry = both.get("form_code", "MB01", "QĐ.BB.011")
    assert entry.best().resolver == "form_code:1:metadata" and len(entry.answers) == 2          # the metadata answer is first in the config


def test_agreement_needs_two_resolvers_that_start_the_same_way():
    table = "| 1 | MB01/QĐ.BB.011 v1.0 | Đơn xin chấm dứt |"
    same = build(doc("m", "MB01 QĐ.BB.011 Đơn xin chấm dứt", metadata={"policy_code": "MB01 / QĐ.BB.011"}), doc("t", passages=[p(table)]))
    assert same.get("form_code", "MB01", "QĐ.BB.011").agree()
    differ = build(doc("m", "MB01 QĐ.BB.011 Biên bản khác hẳn", metadata={"policy_code": "MB01 / QĐ.BB.011"}), doc("t", passages=[p(table)]))
    assert not differ.get("form_code", "MB01", "QĐ.BB.011").agree()
    assert not build(doc("t", passages=[p(table)])).get("form_code", "MB01", "QĐ.BB.011").agree()          # one resolver is not agreement


def test_a_title_must_pass_the_filters_and_never_holds_a_table_cell_separator():
    junk = ("PL01/QĐ.AA.007 v2.0\nTài liệu này chứa các thông tin là tài sản của EXB. Cấm sao chép\n"
            "MB02/QĐ.AA.007\nBước 2: kiểm tra đối chiếu\nMB03/QĐ.AA.007\nSTT: | Chỉ tiêu: THUPHI | Tỷ trọng\nPL04/QĐ.AA.007\nTên mẫu rõ ràng và dài")
    lex = build(doc(passages=[p(junk)]))
    assert lex.get("form_code", "PL01", "QĐ.AA.007").best() is None            # a rejected phrase
    assert lex.get("form_code", "MB02", "QĐ.AA.007").best() is None            # a rejected step
    assert lex.get("form_code", "MB03", "QĐ.AA.007").best() is None            # a serialized table, whatever the reject list says
    assert lex.get("form_code", "PL04", "QĐ.AA.007").best().text == "Tên mẫu rõ ràng và dài"


# ---------- abbreviations: tiers and the initials check ----------

DEFS = "a) EXB: Ngân hàng TMCP Ví Dụ;\nb) QTTC: Quản trị tài chính;\nc) HĐQT: Hội đồng quản trị;"


def test_a_definition_list_is_taken_as_written_but_elsewhere_the_initials_must_spell_the_abbreviation():
    lex = build(doc("d", passages=[p(DEFS, "Từ viết tắt"),
                                   p("a) KTNB: Kiểm toán nội bộ;\nb) KTNB: chịu trách nhiệm kiểm tra;\nc) V1: đối với khách hàng;", "Điều 5")]))
    assert lex.get("abbreviation", "EXB").best().text == "Ngân hàng TMCP Ví Dụ" and lex.get("abbreviation", "EXB").best().tier == "A"
    assert lex.get("abbreviation", "HĐQT").best().text == "Hội đồng quản trị"        # Đ folds to d, the initials still spell it
    ktnb = lex.get("abbreviation", "KTNB")
    assert [(a.text, a.tier) for a in ktnb.answers] == [("Kiểm toán nội bộ", "B")]    # the role statement is not a definition
    assert lex.get("abbreviation", "V1") is None or lex.get("abbreviation", "V1").best() is None


def test_a_version_is_never_an_abbreviation_even_when_the_pattern_allows_digits():
    digits = CONFIG.replace("(?P<abbr>[A-ZĐ]{2,8})", "(?P<abbr>[A-ZĐ][A-ZĐ0-9]{1,7})")
    lex = build(doc("d", passages=[p("a) V1: Văn 1;\nb) QD2: Quản đốc 2;", "Điều 5")]), text=digits)
    assert lex.get("abbreviation", "V1").best() is None                                  # "Văn 1" spells v1, but v1 is a version
    assert lex.get("abbreviation", "QD2").best().text == "Quản đốc 2"                    # a real abbreviation with a digit still works


def test_the_words_before_a_parenthesis_can_define_an_abbreviation_when_their_initials_spell_it():
    lex = build(doc("d", passages=[p("Theo quy định của Kiểm toán nội bộ (KTNB), Hội đồng quản trị (HĐQT) và xem thêm Bộ phận (ABC).")]))
    assert lex.get("abbreviation", "KTNB").best().text == "Kiểm toán nội bộ" and lex.get("abbreviation", "KTNB").best().resolver == "abbreviation:3:paren_initials"
    assert lex.get("abbreviation", "HĐQT").best().text == "Hội đồng quản trị"
    assert lex.get("abbreviation", "ABC").best() is None


def test_unresolved_things_are_listed_by_how_often_they_occur():
    lex = build(doc("d", passages=[p("GDV nhận hồ sơ. GDV kiểm tra. DVKD ký."), p("GDV chuyển hồ sơ"), p(DEFS, "Từ viết tắt")]))
    assert [(e.display, e.passages) for e in lex.unresolved("abbreviation")][:2] == [("GDV", 2), ("DVKD", 1)]
    assert "GDV (2)" in report(lex, config(), unresolved=True, frequent=2)


# ---------- evidence pointers ----------

def test_a_pointer_is_an_address_and_a_span_that_fits_the_normalized_passage():
    text = "Quy   định\n\nchung.\n| 1 | MB01/QĐ.BB.011 v1.0 |   Đơn xin   chấm dứt HĐLĐ |"
    lex = build(doc("d", passages=[p(text)]))
    answer = lex.get("form_code", "MB01", "QĐ.BB.011").best()
    ft = faithful(text)
    span = ft[answer.at.start:answer.at.start + answer.at.length]
    assert "Đơn xin chấm dứt HĐLĐ" in span and fingerprint(span) == answer.at.fingerprint
    assert answer.at.passage == "t://s/d#0" and answer.at.document == "t://s/d"
    meta = build(doc("m", "MB01 QĐ.BB.011 DON XIN CHAM DUT", metadata={"policy_code": "MB01/QĐ.BB.011"})).get("form_code", "MB01", "QĐ.BB.011").best()
    assert meta.at.start == -1 and meta.at.document == "t://s/m"                     # a field has no span


def test_mentions_are_capped_and_count_passages_and_documents():
    many = doc("a", passages=[p("QT.CC.020 " * 30)] + [p("QT.CC.020")] * 40)
    lex = build(many, doc("b", passages=[p("QT.CC.020")]))
    e = lex.get("document_code", "QT.CC.020")
    assert e.passages == 42 and e.documents == {"a", "b"} and len(e.mentions) == 20


# ---------- the command line ----------

def test_the_command_reads_the_sources_and_entities_of_one_config(tmp_path, capsys):
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "qd.md").write_text(textwrap.dedent("""\
        ---
        title: Quy định thanh toán
        ---
        ## Từ viết tắt
        a) KTNB: Kiểm toán nội bộ;

        ## Biểu mẫu
        | 1 | MB01/QĐ.AA.007 v2.0 | Đề nghị tạm ứng |
        Theo QĐ.AA.007 và GDV xử lý.
        """), encoding="utf-8")
    (tmp_path / "ladygraph.yaml").write_text(
        "sources:\n  - {name: notes, kind: markdown, scheme: md, path: notes}\n"
        "entities:\n" + textwrap.indent(CONFIG, "  "), encoding="utf-8")
    main(["--config", str(tmp_path / "ladygraph.yaml"), "--scope", "any", "--unresolved"])
    out = capsys.readouterr().out
    assert "notes/any: 2 documents" in out
    assert "'Kiểm toán nội bộ'" in out and "'Đề nghị tạm ứng'" in out
    with pytest.raises(SystemExit, match="no `entities:`"):
        (tmp_path / "bare.yaml").write_text("sources: []\n", encoding="utf-8")
        main(["--config", str(tmp_path / "bare.yaml"), "--scope", "x"])
