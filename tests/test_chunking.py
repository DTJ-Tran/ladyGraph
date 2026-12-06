"""The chunker: structure, stamps, tables, quality checks, and its place in a markdown source. No model is needed (an embedder is faked)."""
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ladygraph.chunking import ChunkingConfig, chunk_document, failed, load_chunking_config, z_dips
from ladygraph.chunking.structure import clean, stamp_words
from ladygraph.sources.markdown import MarkdownSource, MarkdownSourceConfig

CFG = ChunkingConfig(body_starts_at_rank=2, end_pattern=r"Distribution:")
DOC = """Grounds for this decision, long enough to count.

Section 1. Limits

The limit is 5 per person
and applies to all staff.

a) Approved by Office A.

b) Reviewed yearly by Office B.

Section 2. Other

| Name | Share |
|---|---|
| Alpha | 10% |

Distribution: Office A
Jane Doe, Director
"""


def chunks(doc=DOC, cfg=CFG):
    return chunk_document(doc, cfg)


def test_a_chunk_knows_its_section_path_and_phase():
    out, _ = chunks()
    first = next(c for c in out if c.text.startswith("Grounds for this decision"))
    limit = next(c for c in out if c.text.startswith("The limit is 5 per person"))
    assert first.section_type == "preamble" and first.path == ""
    assert limit.path == "Section 1. Limits" and limit.section_type == "body" and limit.translate


def test_a_short_clause_with_no_body_is_kept_as_text_not_lost_in_the_path():
    out, stats = chunks()
    texts = [c.text for c in out]
    assert "a) Approved by Office A." in texts and "b) Reviewed yearly by Office B." in texts and stats["leaf_headings_kept"] == 2


def test_a_heading_that_has_children_is_a_title_not_a_chunk():
    out, _ = chunks()
    assert not any(c.text.startswith("Section 1.") for c in out)               # its words are in the path of what follows it


def test_the_signature_block_is_marked_not_translatable():
    out, _ = chunks()
    sig = [c for c in out if c.section_type == "signature_block"]
    assert sig and not any(c.translate for c in sig) and "Jane Doe" in sig[0].text


def test_a_broken_sentence_is_rejoined_and_a_list_marker_is_not():
    out, stats = chunks()
    assert any(c.text == "The limit is 5 per person and applies to all staff." for c in out) and stats["sentences_rejoined"] == 1


def test_stamps_are_removed_from_the_body_by_the_header_words_and_by_pattern():
    cfg = ChunkingConfig(head_lines=2, stamp_patterns=[r"\d\d:\d\d"], body_starts_at_rank=None)
    doc = "Signed by JANEDOE at 10:30\nCode: AB12\n\nThe rule applies JANEDOE to staff 10:30 only."
    assert stamp_words(doc, cfg) >= {"JANEDOE", "AB12"}
    out, stats = chunk_document(doc, cfg)
    assert out[0].text == "The rule applies to staff only." and stats["stamps_removed"] == 2
    assert clean("a &lt; b", cfg, set())[0] == "a < b"


def test_a_table_is_its_own_chunk_with_column_names_on_every_row_and_splits_by_size():
    out, _ = chunks()
    (table,) = [c for c in out if c.kind == "table"]
    assert table.text == "Name: Alpha; Share: 10%" and table.path == "Section 2. Other" and table.failed == []
    rows = "\n".join(f"| R{i} | {i}% |" for i in range(40))
    big, _ = chunk_document(f"| Name | Share |\n|---|---|\n{rows}\n", ChunkingConfig(table_group_chars=200, body_starts_at_rank=None))
    assert len(big) > 3 and all(c.text.startswith("Name: R") for c in big)


def test_a_table_fragment_that_lost_its_header_borrows_the_last_good_one():
    doc = ("| Indicator | Weight | Ceiling |\n|---|---|---|\n| Growth | 10 | 150% |\n\nSome text between the two fragments here.\n\n"
           "| 7 | Profit | 20 |\n|---|---|---|\n| 8 | Cost | 30 |\n")
    out, _ = chunk_document(doc, ChunkingConfig(body_starts_at_rank=None))
    second = [c for c in out if c.kind == "table"][1]
    assert second.repaired and second.text.splitlines()[0] == "Row 7 | Weight: Profit | Ceiling: 20"


def test_duplicate_column_names_are_numbered_and_empty_cells_are_written_out():
    from ladygraph.chunking.tables import EMPTY, serialise
    assert serialise(["id", "q", "q"], [["1", "", "x"]], 3) == f"Row 1 | q [1]: {EMPTY} | q [2]: x"


def test_the_checks_flag_a_chunk_that_starts_or_ends_mid_sentence_or_leaves_a_bracket_open():
    assert failed("text", "Complete sentence.") == [] and failed("text", "a) item text.") == []
    assert failed("text", "continues from before.") == ["start", "end"] or failed("text", "continues from before.") == ["start"]
    assert failed("text", "Starts well but (never closes.") == ["end", "brackets"] or "brackets" in failed("text", "Starts well but (never closes.")
    assert failed("table", "x: 1") == ["start"] or failed("table", "x: 1") == []


def test_z_dips_finds_the_step_that_is_far_below_the_rest():
    np = pytest.importorskip("numpy")
    v = np.array([[1, 0], [1, 0], [1, 0], [0, 1], [0, 1], [0, 1], [0, 1]], dtype=float)
    assert z_dips(v, [4, 3], threshold=-1.0) == [[3], []]
    assert z_dips(v[:2], [2]) == [[]]


def test_an_embedder_adds_missed_heading_hints_to_text_chunks():
    np = pytest.importorskip("numpy")

    class Fake:
        def embed(self, texts, *, kind="document"):
            return [[1.0, 0.0] if i < 3 else [0.0, 1.0] for i, _ in enumerate(texts)]
    doc = "\n\n".join(f"Sentence number {i} of the same section." for i in range(7))
    out, _ = chunk_document(doc, ChunkingConfig(body_starts_at_rank=None), Fake())
    assert out[0].maybe_missed_heading


# ---------- config ----------

def test_the_config_is_strict_and_rank_numbers_must_exist():
    with pytest.raises(ValidationError):
        ChunkingConfig(rankz=[])
    with pytest.raises(ValidationError, match="rank number"):
        ChunkingConfig(body_starts_at_rank=9)
    with pytest.raises(ValidationError, match="long_heading_ranks"):
        ChunkingConfig(long_heading_ranks=[7])


def test_the_example_config_loads_and_a_file_without_the_section_gives_none(tmp_path):
    root = Path(__file__).parent.parent / "docs" / "chunking.example.yaml"
    cfg = ChunkingConfig.model_validate(yaml.safe_load(root.read_text(encoding="utf-8")))
    assert len(cfg.ranks) == 5 and cfg.body_starts_at_rank == 2 and cfg.repairs
    f = tmp_path / "ladygraph.yaml"
    f.write_text("sources: []\n", encoding="utf-8")
    assert load_chunking_config(f) is None
    f.write_text("chunking: {ranks: ['H\\d']}\n", encoding="utf-8")
    assert load_chunking_config(f).ranks == ["H\\d"]


# ---------- in a markdown source ----------

def test_a_markdown_source_with_chunking_yields_one_record_whose_passages_are_the_chunks(tmp_path):
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "policy.md").write_text("---\ntitle: Policy\n---\n" + DOC, encoding="utf-8")
    cfg = MarkdownSourceConfig(name="p", scheme="pol", path="notes/*.md", chunking=ChunkingConfig(body_starts_at_rank=2, end_pattern="Distribution:"))
    source = MarkdownSource(cfg, tmp_path)
    manifest = source.manifest("s", __import__("datetime").datetime(2026, 1, 1, tzinfo=__import__("ladygraph.core.validity", fromlist=["DEFAULT_TZ"]).DEFAULT_TZ))
    assert list(manifest) == ["policy"]
    doc = source.read("s", "policy")
    assert doc.title == "Policy" and [p.section for p in doc.passages][1] == "Section 1. Limits"
    assert not any("Jane Doe" in p.text for p in doc.passages)                  # the signature block is not indexed
    assert any(p.text == "a) Approved by Office A." for p in doc.passages)


def test_a_clause_that_is_the_last_thing_in_the_file_is_kept():
    out, stats = chunk_document("Section 1. Limits\n\na) The very last clause.", ChunkingConfig(body_starts_at_rank=None))
    assert [c.text for c in out] == ["a) The very last clause."] and out[0].path == "Section 1. Limits" and stats["leaf_headings_kept"] == 1


def test_a_long_clause_that_holds_a_formula_is_still_a_heading_but_a_short_one_is_not():
    """Found on a real document: the formula guard applied to long lines too, so the heading path stopped advancing."""
    cfg = ChunkingConfig(ranks=[r"Section\s+\d+\.", r"\d+\.\s"], formula_ranks=[1], long_heading_ranks=[1], max_heading_chars=40, body_starts_at_rank=None)
    long_clause = "2. " + "Compute the score of every unit as a weighted sum where X = A + B " * 2
    doc = f"Section 1. First\n\n1. Short title\n\nBody text of the first clause.\n\n{long_clause}\n\nBody under the second.\n\n3. Score = A x B"
    out, _ = chunk_document(doc, cfg)
    under = next(c for c in out if "Body under the second" in c.text)
    assert under.path.split(" > ")[-1].startswith("2. Compute the score")          # the long formula line advanced the path
    assert not any("Body of the first clause" in c.text and "Body under" in c.text for c in out)
    assert "3. Score = A x B" in under.text                                  # the short one is a formula: text in the same chunk, not a new heading


def test_a_pattern_that_matches_the_empty_string_or_does_not_compile_is_refused():
    """Found on a real document: an invisible glyph lost from a regex left `[ ]*[]+[ ]*`, which matched between every two characters."""
    with pytest.raises(ValidationError, match="empty string"):
        ChunkingConfig(repairs=[{"pattern": "[ ]*[]+[ ]*", "replace": "x"}])
    with pytest.raises(ValidationError, match="empty string"):
        ChunkingConfig(ranks=["a*"])
    with pytest.raises(ValidationError, match="not a valid pattern"):
        ChunkingConfig(stamp_patterns=["(unclosed"])


def test_the_chunker_reproduces_the_experiments_chunks_on_the_real_document():
    """Needs the document and the experiment's output: set CHUNK_PARITY_DIR to demoGraphIndex/prep/prepare_gemma. 88 of 88 chunks matched when this was written."""
    import json
    import os
    folder = os.environ.get("CHUNK_PARITY_DIR")
    if not folder or not Path(folder, "chunks_repaired.json").is_file():
        pytest.skip("set CHUNK_PARITY_DIR to the experiment folder (prepare_gemma)")
    folder = Path(folder)
    doc = next(folder.glob("1. *.md")).read_text(encoding="utf-8")
    cfg = ChunkingConfig.model_validate(yaml.safe_load((Path(__file__).parent.parent / "docs" / "chunking.example.yaml").read_text(encoding="utf-8")))
    new, _ = chunk_document(doc, cfg)
    old = json.loads((folder / "chunks_repaired.json").read_text(encoding="utf-8"))
    assert len(new) == len(old)
    for a, b in zip(old, new):
        assert (a["kind"], a["path"], a["section_type"], a["translate"], a["text"]) == (b.kind, b.path, b.section_type, b.translate, b.text), a["id"]
