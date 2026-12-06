"""The JSON, pydantic and markdown sources: flattening, normalizing, versions, validity, the Resolver, and the update loop."""
import json
from datetime import datetime
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from core.model import Evidence
from core.normalize import faithful, fingerprint
from core.ontology import Ontology
from core.pipeline import classify, plan_update, run_update
from core.validity import DEFAULT_TZ
from extractors.llm_okf import ContextPick, LlmOkfExtractor
from llm import FakeLlmClient
from sources.factory import load_sources
from sources.flatten import clean, describe_markers, lines_for, pointer_tokens, walk
from sources.json import JsonSource, JsonSourceConfig
from sources.markdown import MarkdownSource, MarkdownSourceConfig
from sources.pydantic import PydanticSource, PydanticSourceConfig
from sources.resolver import SourceResolver
from stores.memory import InMemoryStore

NOW = datetime(2026, 6, 1, tzinfo=DEFAULT_TZ)

BLUEPRINT = {
    "retrieval_mode": "mixed",
    "query_route_rules": [
        {"id": "expense", "label": "Chi phí tiếp khách", "markers": ["tiếp khách & chi phí & !hội nghị", "quà tặng"],
         "route": "direct_rag", "topic_ids": ["expenses", "approval"], "metadata_filters": {}, "top_k": None},
        {"id": "stats", "label": "Thống kê", "markers": ["thống kê"], "route": "agent_v2", "topic_ids": []},
    ],
    "glossary": [{"term": "máy tính", "aliases": ["laptop", "máy tính xách tay"], "note": ""}],
    "escalation": {"default_contact": {"label": "Hotline", "channel": "phone"}, "rules": []},
}
RULES = [
    {"pointer": "/query_route_rules/*", "kind": "routing rule", "id": "id", "title": "label",
     "render": {"markers": "dnf"}, "labels": {"markers": "Applies when the question"}, "metadata": {"topics": "topic_ids"}},
    {"pointer": "/glossary/*", "kind": "glossary", "id": "term", "title": "term"},
]


def json_source(tmp_path: Path, blueprint=BLUEPRINT, **overrides) -> JsonSource:
    (tmp_path / "bp.json").write_text(json.dumps(blueprint, ensure_ascii=False), encoding="utf-8")
    entry = {"name": "blueprint", "kind": "json", "scheme": "bp", "path": "bp.json", "rules": RULES, **overrides}
    return JsonSource(JsonSourceConfig.model_validate(entry), tmp_path)


def rewrite(tmp_path: Path, blueprint: dict) -> None:
    (tmp_path / "bp.json").write_text(json.dumps(blueprint, ensure_ascii=False), encoding="utf-8")


# ---------- normalizing ----------

def test_clean_normalizes_scalars():
    decomposed = "ti" + "e\u0302\u0301" + "p kh" + "a\u0301" + "ch"          # the same words as base letters plus accents
    assert clean(f"  {decomposed} ") == "tiếp khách"                          # NFC and trimmed
    assert (clean(True), clean(False), clean(None), clean(70), clean(0.5)) == ("yes", "no", "", "70", "0.5")


def test_lines_for_flattens_and_drops_empty_values():
    assert lines_for({"a": 1, "b": {"c": "x", "d": ""}, "e": [], "f": ["p", "q", None]}, "rule") == [
        "rule.a: 1", "rule.b.c: x", "rule.f: p; q"]
    assert lines_for([{"k": "v"}, {"k": "w"}], "items") == ["items[1].k: v", "items[2].k: w"]
    assert lines_for({"a": None, "b": [], "c": {}}, "x") == []


def test_describe_markers_reads_the_dnf_syntax():
    assert describe_markers(["tiếp khách & chi phí & !hội nghị", "quà tặng"]) == (
        'mentions "tiếp khách" and "chi phí" but not "hội nghị"; or mentions "quà tặng"')
    assert describe_markers(["!only negative", "", "  &  "]) == ""      # a clause with no positive term never matches


def test_json_pointer_with_wildcard():
    data = {"a": [{"x": 1}, {"x": 2}], "b": {"c": 3}}
    assert [(p, v) for p, v in walk(data, pointer_tokens("/a/*/x"))] == [(("a", "0", "x"), 1), (("a", "1", "x"), 2)]
    assert list(walk(data, pointer_tokens("/missing/*"))) == []
    assert [p for p, _ in walk(data, pointer_tokens("/b/*"))] == [("b", "c")]
    with pytest.raises(ValueError):
        pointer_tokens("a/b")


# ---------- JSON source ----------

def test_route_rules_become_documents(tmp_path):
    source = json_source(tmp_path)
    manifest = source.manifest("finance", NOW)
    assert sorted(manifest) == ["glossary~may-tinh", "query_route_rules~expense", "query_route_rules~stats"]

    doc = source.read("finance", "query_route_rules~expense")
    assert doc.title == "Chi phí tiếp khách" and doc.shape == "map"
    assert doc.address == "bp://finance/query_route_rules~expense"
    assert doc.metadata == {"kind": "routing rule", "topics": ["expenses", "approval"]}
    texts = {p.address.split("#")[1]: p.text for p in doc.passages}
    assert texts["markers"] == ('Applies when the question: mentions "tiếp khách" and "chi phí" but not "hội nghị"; '
                                'or mentions "quà tặng"')
    assert texts["topic_ids"] == "topic_ids: expenses; approval"
    assert "route: direct_rag" in texts.values()
    assert not any("top_k" in t or "metadata_filters" in t for t in texts.values())      # empty values never reach the extractor
    assert not any("id: expense" in t for t in texts.values())                           # a slug id next to a title names the unit only
    glossary = source.read("finance", "glossary~may-tinh")
    assert glossary.passages[0].text == "term: máy tính"                                 # an id that is the title stays quotable
    assert [p.text for p in glossary.passages[1:]] == ["aliases: laptop; máy tính xách tay"]
    assert {p.section for p in doc.passages} == {"routing rule"}
    assert manifest["query_route_rules~expense"] == doc.version                          # manifest and read agree


def test_missing_rules_read_every_top_level_member(tmp_path):
    source = json_source(tmp_path, {"escalation": {"rules": [{"id": "r1", "markers": ["khiếu nại"]}]}, "note": "x"},
                         rules=[])
    assert sorted(source.manifest("finance", NOW)) == ["escalation", "note"]
    assert "rules[1].markers: khiếu nại" in source.read("finance", "escalation").passages[0].text


def test_a_changed_rule_is_classified_by_what_changed(tmp_path):
    source = json_source(tmp_path)
    stored = source.manifest("finance", NOW)

    changed = json.loads(json.dumps(BLUEPRINT))
    changed["query_route_rules"][1]["route"] = "direct_rag"                             # text changed
    rewrite(tmp_path, changed)
    plan = plan_update(source.manifest("finance", NOW), stored)
    assert plan == {"query_route_rules~stats": "file"}

    changed = json.loads(json.dumps(BLUEPRINT))
    changed["query_route_rules"][0]["topic_ids"] = ["expenses", "approval", "travel"]   # metadata and text both hold topics
    rewrite(tmp_path, changed)
    assert plan_update(source.manifest("finance", NOW), stored) == {"query_route_rules~expense": "file"}

    changed = json.loads(json.dumps(BLUEPRINT))
    changed["query_route_rules"].reverse()                                               # order is not meaning
    rewrite(tmp_path, changed)
    assert plan_update(source.manifest("finance", NOW), stored) == {}

    changed["query_route_rules"].pop()                                                  # a rule is deleted
    rewrite(tmp_path, changed)
    assert list(plan_update(source.manifest("finance", NOW), stored).values()) == ["drop"]


def test_metadata_only_change_does_not_replace_the_unit(tmp_path):
    rules = [{"pointer": "/query_route_rules/*", "id": "id", "title": "label", "exclude": ["topic_ids"],
              "metadata": {"topics": "topic_ids"}}]
    source = json_source(tmp_path, rules=rules)
    stored = source.manifest("finance", NOW)
    changed = json.loads(json.dumps(BLUEPRINT))
    changed["query_route_rules"][0]["topic_ids"] = ["travel"]
    rewrite(tmp_path, changed)
    assert plan_update(source.manifest("finance", NOW), stored) == {"query_route_rules~expense": "metadata"}


def test_passage_entry_joins_the_fields_into_one_passage(tmp_path):
    rules = [{**RULES[0], "passage": "entry"}]
    source = json_source(tmp_path, rules=rules)
    doc = source.read("finance", "query_route_rules~expense")
    assert [p.address.split("#")[1] for p in doc.passages] == ["entry"]
    assert doc.passages[0].text.splitlines()[0] == "label: Chi phí tiếp khách"
    assert 'mentions "quà tặng"' in doc.passages[0].text and "route: direct_rag" in doc.passages[0].text
    resolver = SourceResolver(source)
    ev = evidence_for(source, "finance", "query_route_rules~expense", "route: direct_rag")
    assert resolver.resolve_many([ev], 5)["ev1"].status == "confirmed"          # a quote inside the joined passage resolves


def test_where_leaves_out_switched_off_entries(tmp_path):
    bp = {"data_tool_rules": [{"id": "a", "enabled": True, "op": "x"}, {"id": "b", "enabled": False, "op": "y"},
                              {"id": "c", "op": "z"}]}
    source = json_source(tmp_path, bp, rules=[{"pointer": "/data_tool_rules/*", "id": "id", "where": {"enabled": True}}])
    assert sorted(source.manifest("finance", NOW)) == ["data_tool_rules~a", "data_tool_rules~c"]   # b is off; c has no flag


def test_duplicate_ids_keep_both_entries(tmp_path):
    bp = {"glossary": [{"term": "a", "note": "first"}, {"term": "a", "note": "second"}]}
    source = json_source(tmp_path, bp, rules=[{"pointer": "/glossary/*", "id": "term"}])
    assert sorted(source.manifest("finance", NOW)) == ["glossary~a", "glossary~a-2"]


def test_validity_dates_and_next_boundary(tmp_path):
    bp = {"rules": [{"id": "old", "text": "x", "until": "2026-01-01"},
                    {"id": "now", "text": "y", "from": "2026-01-01", "until": "2027-01-01"},
                    {"id": "later", "text": "z", "from": "2026-09-01"}]}
    rules = [{"pointer": "/rules/*", "id": "id", "valid_from": "from", "valid_until": "until"}]
    source = json_source(tmp_path, bp, rules=rules)
    assert sorted(source.manifest("finance", NOW)) == ["rules~now"]
    assert source.next_boundary("finance", NOW) == datetime(2026, 9, 1, tzinfo=DEFAULT_TZ)
    assert source.read("finance", "rules~now").valid_until == datetime(2027, 1, 1, tzinfo=DEFAULT_TZ)


def test_access_labels_travel_with_the_document(tmp_path):
    bp = {"rules": [{"id": "r", "text": "x", "access": ["internal", "hr"]}]}
    source = json_source(tmp_path, bp, rules=[{"pointer": "/rules/*", "id": "id", "access_labels": ["access"]}])
    assert source.read("finance", "rules~r").access_labels == ["internal", "hr"]


def test_a_fixed_scope_serves_only_that_scope(tmp_path):
    source = json_source(tmp_path, scope="finance")
    assert source.manifest("finance", NOW) and source.manifest("hr", NOW) == {}


def test_missing_unit_and_missing_file_are_loud(tmp_path):
    source = json_source(tmp_path)
    with pytest.raises(KeyError):
        source.read("finance", "nope")
    (tmp_path / "bp.json").unlink()
    with pytest.raises(FileNotFoundError):
        source.manifest("finance", NOW)


def test_yaml_files_and_scope_in_path(tmp_path):
    (tmp_path / "finance.yaml").write_text(yaml.safe_dump({"glossary": [{"term": "TSCĐ", "note": "tài sản cố định"}]},
                                                          allow_unicode=True), encoding="utf-8")
    source = JsonSource(JsonSourceConfig(name="g", scheme="bp", path="{scope}.yaml",
                                         rules=[{"pointer": "/glossary/*", "id": "term"}]), tmp_path)
    assert list(source.manifest("finance", NOW)) == ["glossary~tscd"]


# ---------- pydantic source ----------

class Rule(BaseModel):
    id: str
    label: str
    markers: list[str] = []
    route: str = "direct_rag"


class Blueprint(BaseModel):
    query_route_rules: list[Rule] = []
    note: str = ""


def provider(scope: str) -> Blueprint:
    return Blueprint(query_route_rules=[Rule(id="expense", label="Chi phí", markers=["tiếp khách & !hội nghị"])])


def test_pydantic_source_matches_the_json_source():
    config = PydanticSourceConfig(name="bp", scheme="bp", provider=f"{__name__}:provider",
                                  rules=[{"pointer": "/query_route_rules/*", "id": "id", "title": "label",
                                          "render": {"markers": "dnf"}}])
    source = PydanticSource(config)
    doc = source.read("finance", "query_route_rules~expense")
    assert doc.title == "Chi phí"
    assert any('mentions "tiếp khách" but not "hội nghị"' in p.text for p in doc.passages)
    assert any(p.text == "route: direct_rag" for p in doc.passages)                     # a default is still a setting
    assert source.manifest("finance", NOW)["query_route_rules~expense"] == doc.version


def test_pydantic_exclude_defaults_is_opt_in():
    rules = [{"pointer": "/query_route_rules/*", "id": "id"}]
    on = PydanticSource(PydanticSourceConfig(name="bp", scheme="bp", provider=f"{__name__}:provider",
                                             exclude_defaults=True, rules=rules))
    assert not any(p.text == "route: direct_rag" for p in on.read("finance", "query_route_rules~expense").passages)


def test_pydantic_provider_errors_are_clear():
    with pytest.raises(ValueError, match="package.module:function"):
        PydanticSource(PydanticSourceConfig(name="bp", scheme="bp", provider="no_colon"))


# ---------- markdown source ----------

DOC = """---
title: Chính sách chi phí
tags: [chi phí, tiếp khách]
confidentiality: internal
effective_date: 2026-01-01
owner: Ban Tài chính
---
Lời mở đầu ngắn.

# Chính sách chi phí

## Định mức
Chi phí tiếp khách tối đa là 70% ngân sách đã duyệt.

Chi phí hội nghị do Ban Tài chính phê duyệt.

### Ngoại lệ
```
# not a heading, inside a fence

still the same block
```

## Phê duyệt
Cấp 1 phê duyệt tới 10 triệu.

| Cấp | Hạn mức |
|---|---|
| 2 | 50 triệu |

## Định mức
Heading lặp lại.
"""


def md_source(tmp_path: Path, text=DOC, **overrides) -> MarkdownSource:
    (tmp_path / "kb").mkdir(exist_ok=True)
    (tmp_path / "kb" / "chi-phi.md").write_text(text, encoding="utf-8")
    entry = {"name": "notes", "kind": "markdown", "scheme": "md", "path": "kb", **overrides}
    return MarkdownSource(MarkdownSourceConfig.model_validate(entry), tmp_path)


def test_markdown_splits_by_heading_and_reads_front_matter(tmp_path):
    source = md_source(tmp_path)
    manifest = source.manifest("finance", NOW)
    assert sorted(manifest) == ["chi-phi~dinh-muc", "chi-phi~dinh-muc-2", "chi-phi~intro", "chi-phi~phe-duyet"]
    # the H1 has no text of its own, so it is not a Document; its title is the start of the section paths below it

    doc = source.read("finance", "chi-phi~dinh-muc")
    assert doc.shape == "decompose"
    assert doc.title == "Chính sách chi phí > Định mức"                                  # the front matter title is not repeated
    assert doc.access_labels == ["internal"]
    assert doc.metadata == {"tags": ["chi phí", "tiếp khách"], "owner": "Ban Tài chính"}
    assert doc.valid_from == datetime(2026, 1, 1, tzinfo=DEFAULT_TZ)
    assert [p.section for p in doc.passages] == ["Chính sách chi phí > Định mức", "Chính sách chi phí > Định mức > Ngoại lệ"]
    assert [p.address.split("#")[1] for p in doc.passages] == ["dinh-muc/p1", "ngoai-le/p1"]
    assert doc.passages[0].text == ("Chi phí tiếp khách tối đa là 70% ngân sách đã duyệt.\n\n"
                                    "Chi phí hội nghị do Ban Tài chính phê duyệt.")        # small blocks are joined
    assert "# not a heading, inside a fence\n\nstill the same block" in doc.passages[1].text   # a fence is one block
    assert source.read("finance", "chi-phi~intro").title == "Chính sách chi phí"
    assert manifest["chi-phi~dinh-muc"] == doc.version


def test_markdown_keeps_a_table_in_one_block(tmp_path):
    text = source_text = md_source(tmp_path).read("finance", "chi-phi~phe-duyet").passages[0].text
    assert text.endswith("| 2 | 50 triệu |") and "| Cấp | Hạn mức |" in source_text


def test_markdown_target_chars_cuts_passages(tmp_path):
    source = md_source(tmp_path, target_chars=40)
    assert len(source.read("finance", "chi-phi~dinh-muc").passages) == 3                 # two blocks no longer fit together


def test_markdown_editing_one_section_replaces_only_that_unit(tmp_path):
    source = md_source(tmp_path)
    stored = source.manifest("finance", NOW)
    (tmp_path / "kb" / "chi-phi.md").write_text(DOC.replace("tới 10 triệu", "tới 20 triệu"), encoding="utf-8")
    assert plan_update(source.manifest("finance", NOW), stored) == {"chi-phi~phe-duyet": "file"}
    (tmp_path / "kb" / "chi-phi.md").write_text(DOC.replace("owner: Ban Tài chính", "owner: Ban Kế toán"), encoding="utf-8")
    assert set(plan_update(source.manifest("finance", NOW), stored).values()) == {"metadata"}   # front matter only guides context


def test_markdown_status_and_expiry(tmp_path):
    source = md_source(tmp_path, text="---\nstatus: draft\n---\n## A\ntext\n")
    assert source.manifest("finance", NOW) == {}
    source = md_source(tmp_path, text="---\nexpiry_date: 2026-03-01\n---\n## A\ntext\n")
    assert source.manifest("finance", NOW) == {}
    source = md_source(tmp_path, text="---\nstatus: draft\n---\n## A\ntext\n", skip_status=[])
    assert list(source.manifest("finance", NOW)) == ["chi-phi~a"]


def test_markdown_file_without_headings_or_front_matter(tmp_path):
    source = md_source(tmp_path, text="Just a note.\r\nTwo lines.\r\n")
    doc = source.read("finance", "chi-phi~intro")
    assert doc.title == "chi-phi" and doc.passages[0].text == "Just a note.\nTwo lines."   # line endings normalized, words kept


def test_markdown_bad_front_matter_is_loud(tmp_path):
    source = md_source(tmp_path, text="---\n: [unclosed\n---\n## A\ntext\n")
    with pytest.raises(ValueError, match="front matter"):
        source.manifest("finance", NOW)


def test_markdown_path_forms(tmp_path):
    md_source(tmp_path)
    (tmp_path / "kb" / ".hidden").mkdir()
    (tmp_path / "kb" / ".hidden" / "x.md").write_text("## H\nhidden\n", encoding="utf-8")
    (tmp_path / "kb" / "finance").mkdir()
    (tmp_path / "kb" / "finance" / "b.md").write_text("## B\nbody\n", encoding="utf-8")
    scoped = MarkdownSource(MarkdownSourceConfig(name="n", scheme="md", path="kb/{scope}"), tmp_path)
    assert list(scoped.manifest("finance", NOW)) == ["b~b"]
    one = MarkdownSource(MarkdownSourceConfig(name="n", scheme="md", path="kb/finance/b.md"), tmp_path)
    assert list(one.manifest("x", NOW)) == ["b~b"]
    globbed = MarkdownSource(MarkdownSourceConfig(name="n", scheme="md", path="kb/**/*.md"), tmp_path)
    assert "finance/b~b" in globbed.manifest("x", NOW)
    with pytest.raises(FileNotFoundError):
        MarkdownSource(MarkdownSourceConfig(name="n", scheme="md", path="nope"), tmp_path).manifest("x", NOW)


# ---------- the Resolver and the factory ----------

def evidence_for(source, scope, unit, quote) -> Evidence:
    doc = source.read(scope, unit)
    p = next(p for p in doc.passages if quote in faithful(p.text))
    start = faithful(p.text).index(quote)
    return Evidence(id="ev1", resource=p.address, passage=p.fingerprint, start=start, length=len(quote),
                    fingerprint=fingerprint(quote), unit=unit)


@pytest.mark.parametrize("make", ["json", "markdown"])
def test_resolver_confirms_then_marks_edited_text_stale(tmp_path, make):
    if make == "json":
        source, unit, quote = json_source(tmp_path), "query_route_rules~stats", "route: agent_v2"
    else:
        source, unit, quote = md_source(tmp_path), "chi-phi~phe-duyet", "Cấp 1 phê duyệt tới 10 triệu."
    ev = evidence_for(source, "finance", unit, quote)
    resolver = SourceResolver(source)
    assert resolver.resolve_many([ev], 5, with_content=True)["ev1"].status == "confirmed"
    assert resolver.resolve_many([ev], 5, with_content=True)["ev1"].content == quote
    if make == "json":
        rewrite(tmp_path, {**BLUEPRINT, "query_route_rules": [BLUEPRINT["query_route_rules"][0]]})     # the rule is gone
    else:
        (tmp_path / "kb" / "chi-phi.md").write_text(DOC.replace("tới 10 triệu", "tới 20 triệu"), encoding="utf-8")
    assert resolver.resolve_many([ev], 5)["ev1"].status == "stale"


def test_factory_builds_all_three_and_resolves_paths_next_to_the_config(tmp_path):
    (tmp_path / "bp.json").write_text(json.dumps(BLUEPRINT), encoding="utf-8")
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "a.md").write_text("## A\ntext\n", encoding="utf-8")
    (tmp_path / "ladygraph.yaml").write_text(yaml.safe_dump({"sources": [
        {"name": "j", "kind": "json", "scheme": "bp", "path": "bp.json", "rules": RULES},
        {"name": "m", "kind": "markdown", "scheme": "md", "path": "kb"},
        {"name": "p", "kind": "pydantic", "scheme": "bp", "provider": f"{__name__}:provider"},
        {"name": "x", "kind": "carrier-pigeon"}]}, allow_unicode=True), encoding="utf-8")
    sources = load_sources(tmp_path / "ladygraph.yaml")
    assert sorted(sources) == ["j", "m", "p"]                                              # the unknown kind is skipped
    assert sources["j"].manifest("finance", NOW) and list(sources["m"].manifest("finance", NOW)) == ["a~a"]


# ---------- the update loop, with the real extractor and a scripted LLM ----------

def test_run_update_over_a_json_source_extracts_a_routing_rule(tmp_path):
    ontology = Ontology.from_yaml("""
types:
  rule: { description: A business rule }
relations: {}
""")
    source = json_source(tmp_path, {"query_route_rules": [BLUEPRINT["query_route_rules"][1]]})
    quote = "route: agent_v2"
    fake = FakeLlmClient([
        lambda system, prompt, schema: schema.model_validate({"candidates": [
            {"word": "thống kê routing", "type": "rule", "description": "Statistics questions go to the agent.",
             "quote": quote}]}),
        ContextPick(choice=None, new_label="Routing rules", new_description="How questions are routed"),
    ])
    store = InMemoryStore()
    extractor = LlmOkfExtractor(fake, clock=lambda: NOW)

    result = run_update("finance", source, extractor, store, ontology, NOW)
    assert result.applied == {"query_route_rules~stats": "add"} and not result.rejected
    concept = next(iter(store.concepts.values()))
    assert concept.evidence[0].resource == "bp://finance/query_route_rules~stats#route"
    assert "Applies when" not in json.dumps(concept.model_dump(mode="json"))                # the index holds no source text

    again = run_update("finance", source, extractor, store, ontology, NOW)
    assert again.applied == {} and fake.usage.calls == 2                                    # nothing changed, no LLM call
    assert classify(None, None) == "drop"
