"""CombinedSource: two sources in one scope must not drop each other's documents."""
import json
from datetime import datetime

import pytest

from core.ontology import Ontology
from core.pipeline import plan_update, run_update
from core.validity import DEFAULT_TZ
from extractors.llm_okf import ContextPick, LlmOkfExtractor
from llm import FakeLlmClient
from sources.combined import CombinedSource
from sources.json import JsonSource, JsonSourceConfig
from sources.markdown import MarkdownSource, MarkdownSourceConfig
from stores.memory import InMemoryStore

NOW = datetime(2026, 6, 1, tzinfo=DEFAULT_TZ)


@pytest.fixture
def two(tmp_path):
    (tmp_path / "bp.json").write_text(json.dumps({"glossary": [{"term": "TSCĐ", "note": "fixed assets"}]}), encoding="utf-8")
    (tmp_path / "kb").mkdir()
    (tmp_path / "kb" / "a.md").write_text("## Limit\nThe cap is 70%.\n", encoding="utf-8")
    j = JsonSource(JsonSourceConfig(name="bp", scheme="bp", path="bp.json", rules=[{"pointer": "/glossary/*", "id": "term"}]), tmp_path)
    m = MarkdownSource(MarkdownSourceConfig(name="kb", scheme="md", path="kb"), tmp_path)
    return j, m


def test_one_source_after_another_in_one_scope_drops_the_first(two):
    """The reason CombinedSource exists."""
    j, m = two
    stored = j.manifest("finance", NOW)
    assert set(plan_update(m.manifest("finance", NOW), stored).values()) == {"add", "drop"}     # the glossary entry is dropped


def test_combined_manifest_is_the_union_and_read_goes_to_the_owner(two):
    j, m = two
    combined = CombinedSource(j, m)
    manifest = combined.manifest("finance", NOW)
    assert sorted(manifest) == ["a~limit", "glossary~tscd"]
    assert plan_update(manifest, manifest) == {}                                                 # nothing is dropped
    assert combined.read("finance", "glossary~tscd").address.startswith("bp://")
    assert combined.read("finance", "a~limit").address.startswith("md://")
    fresh = CombinedSource(j, m)                                                                 # read before any manifest
    assert fresh.read("finance", "a~limit").title == "Limit"
    with pytest.raises(KeyError):
        fresh.read("finance", "nope")


def test_duplicate_units_are_an_error(two, tmp_path):
    j, _ = two
    twin = JsonSource(JsonSourceConfig(name="bp2", scheme="bp2", path="bp.json", rules=[{"pointer": "/glossary/*", "id": "term"}]), tmp_path)
    with pytest.raises(ValueError, match="comes from two sources"):
        CombinedSource(j, twin).manifest("finance", NOW)


def test_next_boundary_is_the_earliest(two):
    j, m = two
    assert CombinedSource(j, m).next_boundary("finance", NOW) is None
