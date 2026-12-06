"""Lexicon entries as concepts (extractors/lexicon.py): shape, which entries, which links, merging across documents."""
from datetime import datetime

import pytest
import yaml

from core.model import Actorstamp, Concept, Contribution, DocVersion, Document, Evidence, Passage
from core.normalize import faithful, fingerprint, passage_fingerprint
from core.ontology import Ontology
from core.pipeline import contribution_scope, replaces_for, run_update
from core.registry import ContextRegistry
from core.validate import validate_contribution
from core.validity import DEFAULT_TZ
from embedding import HashEmbedder
from extractors.llm_okf import LlmOkfExtractor, evidence_id
from extractors.lexicon import LexiconExtractor
from llm import FakeLlmClient
from sources.entities import ConceptRules, EntityConfig, EntityEngine, report
from stores.memory import InMemoryStore

NOW = datetime(2026, 6, 1, tzinfo=DEFAULT_TZ)
SCOPE = "s"
ONTOLOGY = Ontology.from_yaml("""
types:
  term: { description: A word with a defined meaning }
  rule: { description: An obligation }
relations:
  REFERS_TO: { description: A passage mentions a code, to: [term], origin: entities }
""")

CONFIG = r"""
order: [form_code, document_code, abbreviation]
concepts: {actor: cfg, max_share: 1.0, min_passages_unresolved: 1, lowercase_words: 3}
kinds:
  document_code:
    answer: title
    pattern: '(?<![\w.])(?P<doc>[A-ZĐ]{1,3}[.\-][A-ZĐ]{2,3}[.\-]\d{3})(?:[ ]?v(?P<ver>\d+(?:\.\d+)?))?(?![\w])'
    key: [doc]
    label: Document codes
    title: {strip: [numbers, extension, kinds], min_words: 2}
    resolvers:
      - {type: metadata, code: policy_code}
  form_code:
    answer: title
    pattern: '(?<![\w.])(?P<form>(?:PL|MB)[ ]?\d{1,3}(?:[ ]?[A-Z])?)[ ]?[/.\-][ ]?{document_code}'
    key: [form, doc]
    label: Form codes
    title: {strip: [numbers, extension, kinds], min_words: 2}
    resolvers:
      - {type: metadata, code: policy_code}
  abbreviation:
    answer: expansion
    pattern: '(?<![\w.])(?P<abbr>[A-ZĐ]{2,8})(?![\w]|\.[\w])'
    key: [abbr]
    resolvers:
      - type: text
        tier: A
        in_sections: 'viết tắt'
        pattern: '(?m)^[ \t]*(?:[a-zđ]\)|[-•*])?[ \t]*{self}[ \t]*[:：][ \t]*(?P<title>[A-ZĐa-zđà-ỹ][^;\n]{2,90}?)[ \t]*(?:;|\.|$)'
"""


def make(concepts=None, text=CONFIG) -> EntityEngine:
    cfg = yaml.safe_load(text)
    if concepts is not None:
        cfg["concepts"] = {**cfg["concepts"], **concepts}
    return EntityEngine(EntityConfig.model_validate(cfg))


def doc(unit, passages, title="", metadata=None) -> Document:
    ps = [Passage(address=f"t://{SCOPE}/{unit}#{i}", text=t, fingerprint=passage_fingerprint(t), section=sec)
          for i, (t, sec) in enumerate(passages)]
    return Document(address=f"d://{SCOPE}/{unit}", scope=SCOPE, unit=unit, shape="assemble",
                    version=DocVersion(file=f"f-{unit}", metadata="m", passages=fingerprint("".join(p.fingerprint for p in ps))),
                    title=title or unit, passages=ps, metadata=metadata or {})


def p(text, section=""):
    return (text, section)


def concept_of(d: Document, quote: str, title: str, description: str = "", passage: int = 0) -> Concept:
    """A concept the inner extractor made: its evidence is `quote` in one passage."""
    ps = d.passages[passage]
    start = faithful(ps.text).find(quote)
    assert start >= 0, quote
    ev = Evidence(id=evidence_id(ps, start, len(quote)), resource=ps.address, passage=ps.fingerprint, start=start,
                  length=len(quote), fingerprint=fingerprint(quote), unit=d.unit)
    return Concept(id=f"cpt_{abs(hash(title)) % 10**8}", scope=SCOPE, type="rule", context="ctx_doc", title=title, path=f"/{SCOPE}/{title}",
                   description=description, evidence=[ev], generated=Actorstamp(by="llm-okf/x/p1", at=NOW))


class Inner:
    """Stands in for the LLM extractor: the concepts it 'found' per unit."""
    def __init__(self, found=None):
        self.found = found or {}

    def extract(self, d, changed, ontology, registry, pinned, context_only):
        c = Contribution(**contribution_scope(d, replaces_for(d, changed, pinned, context_only)))
        c.concepts = [k.model_copy(deep=True) for k in self.found.get(d.unit, [])]
        return c


def extractor(docs, found=None, concepts=None, **kw) -> LexiconExtractor:
    engine = make(concepts)
    return LexiconExtractor(Inner(found), engine, engine.build(docs), embedder=HashEmbedder(64), clock=lambda: NOW, **kw)


def run(ext, d, changed=None, registry=None) -> Contribution:
    return ext.extract(d, changed if changed is not None else {x.fingerprint for x in d.passages}, ONTOLOGY,
                       registry or ContextRegistry(SCOPE, []), [], False)


def by_title(c: Contribution) -> dict[str, Concept]:
    return {k.title: k for k in c.concepts}


# ---------- the shape of a concept ----------

DEFS = "a) TKTT: Tài khoản thanh toán;\nb) KTNB: Kiểm toán nội bộ;"
USES = "Khách hàng mở TKTT tại quầy. TKTT được ủy quyền cho GDV. Số dư TKTT được kiểm tra."


def test_a_code_is_a_concept_titled_by_the_code_with_the_meaning_in_the_description():
    a = doc("a", [p(DEFS, "Từ viết tắt"), p(USES)])
    out = by_title(run(extractor([a]), a))
    k = out["TKTT"]
    assert k.type == "term" and k.description == "Tài khoản thanh toán (TKTT)."
    assert [(w.text, w.kind, w.generated.by) for w in k.words] == [("TKTT", "user", "human:cfg")]
    assert k.generated.by == "process:lexicon/1" and k.status == "stable"
    assert k.embedding is not None and k.id.startswith("cpt_")


def test_the_written_meaning_is_the_first_evidence_and_others_fill_the_cap_per_document():
    a = doc("a", [p(USES), p(DEFS, "Từ viết tắt"), p("TKTT một. TKTT hai.")])
    k = by_title(run(extractor([a]), a))["TKTT"]
    first = k.evidence[0]
    assert faithful(a.passages[1].text)[first.start:first.start + first.length] == "TKTT" and first.resource.endswith("#1")
    assert len(k.evidence) == 3 and all(e.unit == "a" for e in k.evidence)         # the meaning plus two mentions: the cap is 3
    capped = by_title(run(extractor([a], concepts={"evidence_per_document": 1}), a))["TKTT"]
    assert len(capped.evidence) == 1 and capped.evidence[0].resource.endswith("#1")  # the meaning is never cut by the cap


def test_a_code_with_no_meaning_says_so_and_a_template_can_change_the_wording():
    a = doc("a", [p("GDV nhận hồ sơ."), p("Mã GDV ghi trên mẫu.")])
    d = doc("b", [p("Giấy đề nghị. Mã GDV: ...")])
    ext = extractor([a, d], found={"b": [concept_of(d, "Giấy đề nghị", "Giấy đề nghị")]},
                    concepts={"describe_unresolved": "{code}: chưa rõ, {count} đoạn."})
    k = by_title(run(ext, d))["GDV"]
    assert k.description == "GDV: chưa rõ, 3 đoạn." and k.resource is None


def test_one_context_per_kind_named_by_its_label_and_reused_when_it_exists():
    a = doc("a", [p(DEFS, "Từ viết tắt"), p("Mẫu MB02 / QĐ.AA.007 dùng cho TKTT.")], title="MB02 QĐ.AA.007 DE NGHI THANH TOAN",
            metadata={"policy_code": "MB02 / QĐ.AA.007"})
    out = run(extractor([a]), a)
    assert {c.label for c in out.contexts} == {"Abbreviation", "Form codes"}        # a kind with no label is named by its kind
    assert all(c.parent is None and c.status == "draft" and c.embedding for c in out.contexts)
    registry = ContextRegistry(SCOPE, out.contexts)
    again = run(extractor([a]), a, registry=registry)
    assert again.contexts == [] and {k.context for k in again.concepts} == {c.id for c in out.contexts}


def test_a_context_is_made_only_when_a_concept_ends_up_in_it():
    a = doc("a", [p(DEFS, "Từ viết tắt"), p("Mẫu PL09 / QĐ.AA.007 để dùng.")])        # the form has no meaning and no link: dropped
    out = run(extractor([a]), a)
    assert [c.label for c in out.contexts] == ["Abbreviation"] and "PL09 / QĐ.AA.007" not in by_title(out)


def test_a_meaning_found_in_a_title_or_field_makes_the_document_the_pointer():
    form = doc("f", [p("Mẫu MB02 / QĐ.AA.007 dùng để đề nghị.")], title="MB02 QĐ.AA.007 DE NGHI THANH TOAN",
               metadata={"policy_code": "MB02 / QĐ.AA.007"})
    k = by_title(run(extractor([form]), form))["MB02 / QĐ.AA.007"]
    assert k.description == "DE NGHI THANH TOAN (MB02 / QĐ.AA.007)." and k.resource == form.address
    assert [e.resource for e in k.evidence] == [form.passages[0].address]


def test_the_code_is_written_as_the_key_groups_were_first_seen_so_the_title_does_not_vary_with_spacing():
    a = doc("a", [p("Mẫu PL01 B / QĐ.AA.007 và PL01B/QĐ.AA.007.")], title="PL01B QĐ.AA.007 MAU GIAY DE NGHI",
            metadata={"policy_code": "PL01 B / QĐ.AA.007"})
    assert [k.title for k in run(extractor([a]), a).concepts] == ["PL01 B / QĐ.AA.007"]


# ---------- which entries ----------

def test_an_entry_in_too_many_passages_is_a_hub_and_gets_no_concept():
    a = doc("a", [p(DEFS, "Từ viết tắt")] + [p("EXB nói TKTT.")] * 3)
    assert "TKTT" in by_title(run(extractor([a], concepts={"max_share": 1.0}), a))           # in 4 of 4 passages: not more than 100%
    assert "TKTT" not in by_title(run(extractor([a], concepts={"max_share": 0.9}), a))
    b = doc("b", [p(DEFS, "Từ viết tắt")] + [p("Không có mã nào ở đây.")] * 9 + [p("Một TKTT.")])
    assert "TKTT" in by_title(run(extractor([b], concepts={"max_share": 0.5}), b))          # 2 of 11 passages


def test_a_capitalised_word_with_no_meaning_is_a_word_and_a_real_abbreviation_is_not():
    a = doc("a", [p("CHI PHÍ TIẾP KHÁCH"), p("chi phí đi lại và chi tiêu, chi trả"), p("KTNB kiểm tra. KTNB báo cáo.")])
    out = by_title(run(extractor([a], found={"a": [concept_of(a, "CHI PHÍ TIẾP KHÁCH", "Chi phí tiếp khách"), concept_of(a, "KTNB kiểm tra", "Kiểm tra", passage=2)]}), a))
    assert "CHI" not in out and "KTNB" in out                                                # `chi` is written normally 3 times
    allowed = by_title(run(extractor([a], found={"a": [concept_of(a, "CHI PHÍ TIẾP KHÁCH", "Chi phí tiếp khách")]}, concepts={"lowercase_words": 99}), a))
    assert "CHI" in allowed


def test_a_code_with_no_meaning_needs_enough_passages_but_one_with_a_meaning_does_not():
    a = doc("a", [p(DEFS, "Từ viết tắt"), p("GDV ghi."), p("Có GDV.")])
    found = {"a": [concept_of(a, "Có GDV", "Giao dịch viên", passage=2), concept_of(a, "a) TKTT", "TKTT", passage=0)]}
    few = by_title(run(extractor([a], found=found, concepts={"min_passages_unresolved": 3}), a))
    assert "GDV" not in few and "TKTT" in few and "KTNB" in few                   # 2 passages is too few for GDV; meanings need no count


def test_a_kind_can_opt_out_of_concepts():
    text = CONFIG.replace("    label: Form codes\n", "    label: Form codes\n    concept: false\n")
    a = doc("a", [p(DEFS, "Từ viết tắt"), p("Mẫu MB02 / QĐ.AA.007 và TKTT.")], metadata={"policy_code": "MB02 / QĐ.AA.007"})
    engine = make(text=text)
    ext = LexiconExtractor(Inner(), engine, engine.build([a]), clock=lambda: NOW)
    assert "MB02 / QĐ.AA.007" not in by_title(run(ext, a)) and "TKTT" in by_title(run(ext, a))


# ---------- the links ----------

def linking_doc():
    filler = "Kính gửi Phòng Kế toán, đề nghị xem xét và xử lý. " * 3                    # pushes what follows past the heading
    heading = "GIẤY ĐỀ NGHỊ TẠM ỨNG. " + filler + "Mã NV: ... Mã CIF: ... Tại NH: ..."   # a form: three codes after its heading
    row = "Khác. " + filler + "| Chủ tịch HĐQT: > 3 tỷ | Tổng Giám Đốc: ≤ 3 tỷ | Giám đốc Khối QTTC: < 1 tỷ | "
    crowded = "PHIẾU GỬI. Mã NV, CIF, NH, QTTC, GDV, KTNB đều có ở đây."
    return doc("a", [p(heading), p(row), p(crowded), p(DEFS, "Từ viết tắt")])


def refs(k: Concept) -> list[str]:
    return [r.target for r in k.relations if r.type == "REFERS_TO"]


def test_a_concept_that_is_the_heading_of_its_passage_links_to_the_codes_in_it():
    d = linking_doc()
    form = concept_of(d, "GIẤY ĐỀ NGHỊ TẠM ỨNG", "Giấy đề nghị tạm ứng")
    out = run(extractor([d], found={"a": [form]}), d)
    ids = {k.title: k.id for k in out.concepts}
    k = by_title(out)["Giấy đề nghị tạm ứng"]
    assert sorted(refs(k)) == sorted([ids["NV"], ids["CIF"], ids["NH"]])
    r = k.relations[0]
    assert r.unit == "a" and r.evidence_ids == [k.evidence[0].id] and r.weight == 1.0


def test_a_concept_in_the_middle_of_a_long_passage_is_not_linked_to_its_neighbours_unless_the_code_is_in_its_own_words():
    d = linking_doc()
    boss = concept_of(d, "Tổng Giám Đốc", "Tổng Giám đốc", passage=1)
    named = concept_of(d, "Giám đốc Khối QTTC", "Giám đốc Khối QTTC", passage=1)
    out = run(extractor([d], found={"a": [boss, named]}), d)
    ids = {k.title: k.id for k in out.concepts}
    assert refs(by_title(out)["Tổng Giám đốc"]) == []
    assert refs(by_title(out)["Giám đốc Khối QTTC"]) == [ids["QTTC"]]                  # QTTC is in the concept's own title


def test_a_crowded_passage_links_nothing_by_position_and_the_number_of_links_is_capped():
    d = linking_doc()
    head = concept_of(d, "PHIẾU GỬI", "Phiếu gửi", passage=2)
    out = run(extractor([d], found={"a": [head]}), d)
    assert refs(by_title(out)["Phiếu gửi"]) == []                                       # six codes: more than 4
    loose = run(extractor([d], found={"a": [head]}, concepts={"max_codes_in_passage": 9, "max_links": 2}), d)
    assert len(refs(by_title(loose)["Phiếu gửi"])) == 2


def test_the_thresholds_of_the_heading_rule_are_configurable():
    d = linking_doc()
    form = concept_of(d, "Mã NV", "Mã nhân viên")                                       # not at the start of the passage
    assert refs(by_title(run(extractor([d], found={"a": [form]}), d))["Mã nhân viên"]) == []
    wide = run(extractor([d], found={"a": [form]}, concepts={"heading_chars": 400}), d)
    assert len(refs(by_title(wide)["Mã nhân viên"])) == 3


def test_a_code_with_no_meaning_and_no_link_is_dropped_but_one_with_a_meaning_stays():
    d = linking_doc()
    out = by_title(run(extractor([d], found={"a": [concept_of(d, "GIẤY ĐỀ NGHỊ TẠM ỨNG", "Giấy đề nghị tạm ứng")]}), d))
    assert {"NV", "CIF", "NH"} <= set(out)                                              # linked
    assert "QTTC" not in out and "GDV" not in out                                       # mentioned, no meaning, no link
    assert "TKTT" in out and "KTNB" in out                                              # meanings, no link needed


def test_the_inner_concepts_and_their_own_relations_are_left_as_they_were():
    d = linking_doc()
    own = concept_of(d, "GIẤY ĐỀ NGHỊ TẠM ỨNG", "Giấy đề nghị tạm ứng")
    from core.model import Relation
    own.relations.append(Relation(type="APPLIES_TO", target="cpt_other", unit="a"))
    k = by_title(run(extractor([d], found={"a": [own]}), d))["Giấy đề nghị tạm ứng"]
    assert [r.type for r in k.relations][:1] == ["APPLIES_TO"] and k.id == own.id and k.generated.by == "llm-okf/x/p1"


def test_only_changed_passages_are_read():
    d = linking_doc()
    changed = {d.passages[3].fingerprint}                                                 # only the definition passage
    out = by_title(run(extractor([d]), d, changed=changed))
    assert set(out) == {"TKTT", "KTNB"} and all(e.resource.endswith("#3") for k in out.values() for e in k.evidence)


# ---------- the contribution is valid ----------

def test_a_contribution_with_lexicon_concepts_validates_with_no_error_and_no_warning_about_the_relation():
    d = linking_doc()
    out = run(extractor([d], found={"a": [concept_of(d, "GIẤY ĐỀ NGHỊ TẠM ỨNG", "Giấy đề nghị tạm ứng")]}), d)
    clean, report_ = validate_contribution(out, ONTOLOGY, {})
    assert report_.errors == [] and not [w for w in report_.warnings if "REFERS_TO" in w]
    assert len(clean.concepts) == len(out.concepts)


def test_without_a_concepts_section_there_is_nothing_to_make():
    engine = EntityEngine(EntityConfig.model_validate({**yaml.safe_load(CONFIG), "concepts": None}))
    with pytest.raises(ValueError, match="no `concepts:` section"):
        LexiconExtractor(Inner(), engine, engine.build([]))


def test_the_concepts_section_is_validated():
    with pytest.raises(ValueError):
        ConceptRules(max_share=0)
    with pytest.raises(ValueError, match="only {code}, {meaning} and {count}"):
        ConceptRules(describe_resolved="{code} ({name})")
    with pytest.raises(ValueError):
        ConceptRules(unknown=1)


# ---------- through the update loop ----------

class ListSource:
    def __init__(self, docs): self.docs = {d.unit: d for d in docs}
    def manifest(self, scope, now): return {u: d.version for u, d in self.docs.items()}
    def read(self, scope, unit): return self.docs[unit]
    def next_boundary(self, scope, now): return None


def test_one_code_is_one_concept_that_collects_evidence_from_every_document():
    a = doc("a", [p(DEFS, "Từ viết tắt"), p("Mở TKTT tại quầy.")])
    b = doc("b", [p("Số dư TKTT được kiểm tra.")])
    ext = extractor([a, b])
    store = InMemoryStore()
    result = run_update(SCOPE, ListSource([a, b]), ext, store, ONTOLOGY, NOW)
    assert not result.rejected and len(result.applied) == 2
    tktt = [c for c in store.concepts_in(SCOPE) if c.title == "TKTT"]
    assert len(tktt) == 1 and {e.unit for e in tktt[0].evidence} == {"a", "b"}
    assert run_update(SCOPE, ListSource([a, b]), ext, store, ONTOLOGY, NOW).applied == {}      # unchanged: nothing to do


def test_changing_one_document_replaces_its_evidence_and_keeps_the_other_documents():
    a = doc("a", [p(DEFS, "Từ viết tắt"), p("Mở TKTT tại quầy.")])
    b = doc("b", [p("Số dư TKTT được kiểm tra.")])
    store = InMemoryStore()
    run_update(SCOPE, ListSource([a, b]), extractor([a, b]), store, ONTOLOGY, NOW)
    b2 = doc("b", [p("Sổ phụ TKTT gửi khách.")])
    run_update(SCOPE, ListSource([a, b2]), extractor([a, b2]), store, ONTOLOGY, NOW)
    tktt = next(c for c in store.concepts_in(SCOPE) if c.title == "TKTT")
    by_unit = {u: [e for e in tktt.evidence if e.unit == u] for u in ("a", "b")}
    assert by_unit["a"] and len(by_unit["b"]) == 1
    e = by_unit["b"][0]
    assert faithful(b2.passages[0].text)[e.start:e.start + e.length] == "TKTT" and e.passage == b2.passages[0].fingerprint


def test_the_llm_is_never_offered_a_relation_made_by_the_lexicon():
    d = doc("a", [p("Quy định chung về thanh toán.")])
    fake = FakeLlmClient([lambda s, pr, schema: schema.model_validate({"candidates": []})])
    LlmOkfExtractor(fake, clock=lambda: NOW).extract(d, {x.fingerprint for x in d.passages}, ONTOLOGY, ContextRegistry(SCOPE, []), [], False)
    assert "Relations:" not in fake.requests[0]["system"]
    other = Ontology.from_yaml(ONTOLOGY_TEXT_WITH_LLM_RELATION)
    fake2 = FakeLlmClient([lambda s, pr, schema: schema.model_validate({"candidates": [], "relations": []})])
    LlmOkfExtractor(fake2, clock=lambda: NOW).extract(d, {x.fingerprint for x in d.passages}, other, ContextRegistry(SCOPE, []), [], False)
    assert "Relations:" in fake2.requests[0]["system"]                               # an LLM relation still is


ONTOLOGY_TEXT_WITH_LLM_RELATION = """
types:
  term: { description: A word }
  rule: { description: An obligation }
relations:
  REFERS_TO: { description: A passage mentions a code, to: [term], origin: entities }
  APPLIES_TO: { description: A rule covers a term, from: [rule], to: [term], origin: llm }
"""


# ---------- the report ----------

def test_the_report_says_how_many_entries_become_concepts():
    a = doc("a", [p(DEFS, "Từ viết tắt")] + [p("EXB nói GDV.")] * 4)
    engine = make(concepts={"max_share": 0.5})
    text = report(engine.build([a]), engine.config)
    assert "as concepts" in text and "abbreviation 2" in text                        # KTNB and TKTT; EXB and GDV are in too many passages
