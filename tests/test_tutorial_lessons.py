"""The tutorial: lessons that need no service keep running, keep to the lesson standard, and every brief names files that exist.

The standard for a new lesson: a hello-world script under 100 lines, and a BRIEF.md in its folder. The older lessons were moved in as they were
and are longer, so the line limit applies to the lessons that were written to it."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parent.parent / "ladygraph"
TUTORIAL = PACKAGE / "tutorial"
NEW_LESSONS = ["03_llm", "05_chunking", "06_ner", "07_translation", "09_extractor_modes", "13_authoring"]
RUNS = {                                                   # script -> a line its output must contain
    "03_llm/hello_llm.py": "caught: endpoint down",
    "03_llm/hello_llm_config.py": "first call: model file not found",
    "05_chunking/hello_chunking.py": "signature block",
    "05_chunking/hello_chunking_source.py": "with 2 passages",
    "06_ner/hello_ner.py": "'type': 'unit'",
    "07_translation/hello_aligned.py": "lines translated again one by one: 1",
    "07_translation/hello_escalate.py": "route: escalated  text: 'The limit is 5 per person.'   problems: none",
    "07_translation/hello_verify.py": "c2: unchecked",
    "07_translation/hello_compare.py": "the two DIFFER: read both against the original",
    "09_extractor_modes/hello_modes.py": "2 x find the original words behind a concept",
    "09_extractor_modes/hello_compare.py": "agreement 0%",
    "13_authoring/hello_candidates.py": "['Hội Đồng Rủi Ro']",
    "13_authoring/hello_proposals.py": "Confidence capped on 1 term(s)",
    "13_authoring/hello_search_guard.py": "REFUSED: the query must be the term only",
    "13_authoring/hello_build.py": "the gate enforces approved terms: [\"translate 'kpi' as 'key performance indicator'\"]",
}


def lessons():
    return sorted(d for d in TUTORIAL.iterdir() if d.is_dir() and d.name[:2].isdigit())


@pytest.mark.parametrize("script", sorted(RUNS))
def test_a_lesson_that_needs_no_service_runs_on_its_stand_ins_and_prints_what_its_brief_says(script):
    env = {k: v for k, v in os.environ.items() if k not in {"LITERT_LLM_MODEL", "GLINER_TFLITE", "GLINER_TOKENIZER"}}   # the stand-ins, not real models
    env["PYTHONPATH"] = os.pathsep.join([str(PACKAGE.parent), str(PACKAGE)])
    done = subprocess.run([sys.executable, str(TUTORIAL / script)], cwd=PACKAGE, env=env, capture_output=True, text=True, timeout=180)
    assert done.returncode == 0, done.stderr[-600:]
    assert RUNS[script] in done.stdout, done.stdout[-600:]


def test_the_modes_lesson_shows_each_mode_doing_what_its_brief_claims():
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(PACKAGE.parent), str(PACKAGE)])}
    out = subprocess.run([sys.executable, str(TUTORIAL / "09_extractor_modes/hello_modes.py")], cwd=PACKAGE, env=env, capture_output=True, text=True, timeout=180).stdout
    blocks = dict(re.findall(r"== kind: (\w+)\n(.*?)(?=\n== kind|\Z)", out, re.S))
    assert set(blocks) == {"llm_okf", "ner", "translate_ner"}
    assert "no concepts" in blocks["ner"] and "concept 'Office A'" in blocks["translate_ner"] and "concept 'Oficina A'" in blocks["llm_okf"]
    assert "1 x read the document" in blocks["llm_okf"] and "translate the passage" not in blocks["llm_okf"]


@pytest.mark.parametrize("lesson", NEW_LESSONS)
def test_the_new_lessons_are_hello_world_sized(lesson):
    scripts = sorted((TUTORIAL / lesson).glob("*.py"))
    assert scripts, lesson
    for script in scripts:
        assert len(script.read_text(encoding="utf-8").splitlines()) < 100, script.name


def test_every_lesson_has_a_brief_and_every_file_a_brief_names_exists_and_every_link_works():
    for lesson in lessons():
        brief = lesson / "BRIEF.md"
        assert brief.is_file(), lesson.name
        text = brief.read_text(encoding="utf-8")
        for name in set(re.findall(r"`([\w.]+\.(?:py|sh|yaml|ipynb|md))`", text)) - {"ladygraph.yaml"}:
            assert (lesson / name).exists(), f"{lesson.name}/BRIEF.md names {name}, which is not in the folder"
        for link in re.findall(r"\]\((?!http|#)([^)#\s]+)", text):
            assert (lesson / link).exists(), f"{lesson.name}/BRIEF.md links to {link}"
    index = (TUTORIAL / "README.md").read_text(encoding="utf-8")
    for lesson in lessons():
        assert f"({lesson.name}/BRIEF.md)" in index, f"{lesson.name} is missing from tutorial/README.md"


def test_each_mode_has_its_own_config_file_with_exactly_the_sections_that_mode_needs():
    from ladygraph.extractors.config import load_extractor_config
    folder = TUTORIAL / "09_extractor_modes"
    cfg = {kind: load_extractor_config(folder / f"{kind}.yaml") for kind in ("llm_okf", "ner", "translate_ner")}
    assert {k: c.kind for k, c in cfg.items()} == {"llm_okf": "llm_okf", "ner": "ner", "translate_ner": "translate_ner"}
    assert cfg["llm_okf"].ner is None and cfg["llm_okf"].translate is None
    assert cfg["ner"].ner is not None and cfg["ner"].translate is None
    assert cfg["translate_ner"].ner is not None and cfg["translate_ner"].translate.translation.source_language == "Spanish"
    assert cfg["ner"].ner.labels == cfg["translate_ner"].ner.labels == {"rule": "rule", "unit": "unit"}
