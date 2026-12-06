"""ladygraph.yaml names the ontology and the glossary, and relative paths are taken from the file's folder, not the working directory."""
import os
from pathlib import Path

import pytest

from ladygraph.extractors.build import build_extractor
from ladygraph.extractors.config import load_extractor_config
from ladygraph.llm.fake import FakeLlmClient
from ladygraph.ner import FakeSpanTagger
from ladygraph.project import load_glossary, load_ontology, project_paths

ONTOLOGY = "types:\n  rule: {description: A limit}\nrelations: {}\n"
GLOSSARY = "terms:\n  - {vi: [hội thảo], en: seminar}\n"


def project(tmp_path, body):
    folder = tmp_path / "deploy"
    (folder / "data").mkdir(parents=True)
    (folder / "data" / "ontology.yaml").write_text(ONTOLOGY, encoding="utf-8")
    (folder / "data" / "glossary.yaml").write_text(GLOSSARY, encoding="utf-8")
    (folder / "ladygraph.yaml").write_text(body, encoding="utf-8")
    return folder / "ladygraph.yaml"


def test_keys_are_resolved_from_the_files_folder_whatever_the_working_directory(tmp_path, monkeypatch):
    cfg = project(tmp_path, "ontology: data/ontology.yaml\nglossary: data/glossary.yaml\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    paths = project_paths(cfg)
    assert paths.ontology == (cfg.parent / "data" / "ontology.yaml").resolve() and paths.glossary.name == "glossary.yaml"
    assert list(load_ontology(cfg).types) == ["rule"]
    assert load_glossary(cfg).terms[0].en == "seminar"


def test_no_keys_means_none_and_an_absolute_path_is_kept(tmp_path):
    cfg = project(tmp_path, "scope: x\n")
    paths = project_paths(cfg)
    assert paths.ontology is None and paths.glossary is None and load_ontology(cfg) is None and load_glossary(cfg) is None
    absolute = (cfg.parent / "data" / "ontology.yaml").resolve()
    cfg.write_text(f"ontology: {absolute}\n", encoding="utf-8")
    assert project_paths(cfg).ontology == absolute


def test_a_key_naming_a_missing_file_says_which_key_and_where_it_looked(tmp_path):
    cfg = project(tmp_path, "glossary: data/nope.yaml\n")
    with pytest.raises(FileNotFoundError, match=r"`glossary: data/nope.yaml`.*nope.yaml"):
        project_paths(cfg)


def test_model_and_checkpoint_paths_of_the_extractor_section_are_taken_from_the_files_folder(tmp_path, monkeypatch):
    cfg = project(tmp_path, "extractor:\n  kind: ner\n  llm: {backend: litert, model: models/e2b.litertlm}\n  ner:\n"
                            "    tagger: {tflite: models/g.tflite, tokenizer: models/ckpt, cache_dir: cache}\n    labels: {a: rule}\n")
    (cfg.parent / "models" / "ckpt").mkdir(parents=True)
    monkeypatch.chdir(tmp_path)
    c = load_extractor_config(cfg)
    base = cfg.parent.resolve()
    assert c.llm.model == str(base / "models" / "e2b.litertlm") and c.ner.tagger.tflite == str(base / "models" / "g.tflite")
    assert c.ner.tagger.tokenizer == str(base / "models" / "ckpt") and c.ner.tagger.cache_dir == str(base / "cache")
    ex = build_extractor(cfg, tagger=FakeSpanTagger({}), env={})
    assert ex.llm.model == "e2b.litertlm"


def test_a_hugging_face_name_and_a_hosted_model_are_left_alone(tmp_path):
    cfg = project(tmp_path, "extractor:\n  kind: ner\n  llm: {backend: litellm, model: gemini/gemini-2.5-flash}\n  ner:\n"
                            "    tagger: {tflite: g.tflite, tokenizer: gliner-community/gliner_small-v2.5}\n    labels: {a: rule}\n")
    c = load_extractor_config(cfg)
    assert c.llm.model == "gemini/gemini-2.5-flash" and c.ner.tagger.tokenizer == "gliner-community/gliner_small-v2.5"
    assert Path(c.ner.tagger.tflite).is_absolute()


def test_the_minimal_file_in_config_md_loads(tmp_path):
    """docs/CONFIG.md shows a minimal ladygraph.yaml and ontology.yaml. If the page and the loaders drift apart, this fails."""
    import re
    from ladygraph.extractors.prompt import load_prompt
    from ladygraph.sources.factory import load_sources
    text = (Path(__file__).parent.parent / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```yaml\n# (ladygraph|ontology)\.yaml[^\n]*\n(.*?)```", text, re.S)
    files = dict(blocks)
    assert set(files) == {"ladygraph", "ontology"}
    (tmp_path / "ladygraph.yaml").write_text(files["ladygraph"], encoding="utf-8")
    (tmp_path / "ontology.yaml").write_text(files["ontology"], encoding="utf-8")
    (tmp_path / "glossary.yaml").write_text(GLOSSARY, encoding="utf-8")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "a.md").write_text("---\ntitle: A\n---\n## S\nText.\n", encoding="utf-8")
    cfg = tmp_path / "ladygraph.yaml"
    assert list(load_ontology(cfg).types) == ["rule", "unit"] and load_glossary(cfg).terms
    assert list(load_sources(cfg)) == ["notes"] and load_prompt(cfg).domain == "company HR policy notes"
    assert load_extractor_config(cfg).kind == "llm_okf"
    from ladygraph.extractors.build import build_extractor
    extractor = build_extractor(cfg, env={})                                  # the model comes from `extractor.llm`: no llm= argument
    assert extractor.llm.model and extractor.prompt.domain == "company HR policy notes"


def test_the_gliner_section_in_config_md_loads_and_its_paths_are_resolved(tmp_path):
    import re
    from ladygraph.extractors.config import ExtractorConfig, resolve_paths
    text = (Path(__file__).parent.parent / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    (block,) = re.findall(r"```yaml\n# extractor-ner\.yaml[^\n]*\n(.*?)```", text, re.S)
    import yaml
    cfg = resolve_paths(ExtractorConfig.model_validate(yaml.safe_load(block)), tmp_path)
    assert cfg.kind == "ner" and cfg.ner.tagger.tflite == str(tmp_path / "models" / "gliner_gpu.tflite")
    assert cfg.ner.tagger.tokenizer == "models/gliner_small-v2.5"          # not a folder here, so it is a name and is left alone
    assert cfg.llm.model == str(tmp_path / "models" / "gemma-4-E2B-it-gpu.litertlm") and set(cfg.ner.labels.values()) == {"unit", "rule"}
    ex = build_extractor(cfg, tagger=FakeSpanTagger({}), env={})
    assert type(ex).__name__ == "NerExtractor"


def test_the_example_project_folder_loads_and_its_model_paths_point_inside_it():
    from ladygraph.extractors.prompt import load_prompt
    from ladygraph.sources.factory import load_sources
    root = Path(__file__).parent.parent / "docs" / "example_project"
    cfg = root / "ladygraph.yaml"
    paths = project_paths(cfg)
    assert paths.ontology == (root / "ontology.yaml").resolve() and paths.glossary == (root / "glossary.yaml").resolve()
    assert list(load_ontology(cfg).types) == ["rule", "unit"] and load_glossary(cfg).terms
    assert list(load_sources(cfg)) == ["notes"] and load_prompt(cfg).domain
    c = load_extractor_config(cfg)
    base = root.resolve()
    assert c.llm.model == str(base / "models" / "gemma-4-E2B-it-gpu.litertlm") and c.ner.tagger.tflite == str(base / "models" / "gliner_gpu.tflite")
    assert set(c.ner.labels.values()) <= set(load_ontology(cfg).types)                       # every label maps to a type that exists
    for name in ("leave.md",):
        assert (root / "notes" / name).is_file()


def test_every_source_kind_in_config_md_loads(tmp_path, monkeypatch):
    """One example of each kind (markdown, json, pydantic, sql) is shown in docs/CONFIG.md; each must build."""
    import re
    import sys
    import types
    stand_in = types.ModuleType("my_package.config")                         # the pydantic source imports its provider when it is built
    stand_in.build_settings = lambda scope: None
    monkeypatch.setitem(sys.modules, "my_package", types.ModuleType("my_package"))
    monkeypatch.setitem(sys.modules, "my_package.config", stand_in)
    from ladygraph.sources.factory import load_sources
    text = (Path(__file__).parent.parent / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    (block,) = re.findall(r"```yaml\n# sources\.yaml[^\n]*\n(.*?)```", text, re.S)
    cfg = tmp_path / "ladygraph.yaml"
    cfg.write_text("sources:\n" + "".join(("  " + line if line.strip() else line) + "\n" for line in block.splitlines()), encoding="utf-8")
    sources = load_sources(cfg)
    assert list(sources) == ["notes", "blueprint", "settings", "documents"]
    assert [type(s).__name__ for s in sources.values()] == ["MarkdownSource", "JsonSource", "PydanticSource", "SqlSource"]


def test_the_translate_section_in_config_md_loads():
    import re
    import yaml
    from ladygraph.extractors.config import ExtractorConfig
    text = (Path(__file__).parent.parent / "docs" / "CONFIG.md").read_text(encoding="utf-8")
    (block,) = re.findall(r"```yaml\n# extractor-translate\.yaml[^\n]*\n(.*?)```", text, re.S)
    cfg = ExtractorConfig.model_validate(yaml.safe_load(block))
    assert cfg.kind == "translate_ner" and cfg.translate.translation.source_language == "Spanish"
    assert cfg.translate.escalate_llm.api_key_env == "GATEWAY_KEY" and cfg.translate.verify_llm.model == "checker" and cfg.translate.ignore
