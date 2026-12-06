"""Hello world: build a proposed term list end to end, approve it, and watch the translator's gate start to enforce it.

    PYTHONPATH=. python tutorial/13_authoring/hello_build.py                          # a scripted stand-in plays the agent: offline
    LADYGRAPH_REAL_AGENT=1 PYTHONPATH=. python tutorial/13_authoring/hello_build.py   # the real agent: Claude Code CLI -> your gateway
    LITELLM_MASTER_KEY=sk-anything # to align with the gateway config
Both runs use the same config (ladygraph.yaml here), the same passages (sample_passages.md) and the same builder code: candidates,
repair, capping, output, approve, gate. Only the agent differs. The real one is headless Claude Code (`claude --bare`, tools Read and
Edit, plus the guarded search tool if search is on) whose model is served by the gateway in the config. It needs the gateway running
and the `claude` CLI: check with `bash tutorial/13_authoring/run.sh doctor`. It calls the gateway and spends tokens.
"""
import json
import os
from pathlib import Path

from ladygraph.authoring.build import build_glossary
from ladygraph.authoring.cli import main as authoring
from ladygraph.authoring.config import load_builder_config
from ladygraph.authoring.runner import ClaudeCodeRunner, RunResult
from ladygraph.authoring.trace import Tracer, work_folder_intro
from ladygraph.extractors.prompt import load_prompt
from ladygraph.llm.translate import Glossary, gate
from ladygraph.translation import term_hint

HERE = Path(__file__).parent
# Output stays in this lesson folder (not the current directory, not a temp folder): a stand-in run and a real run get their own folder.
OUT_DIR = HERE / "_out" / ("real" if os.environ.get("LADYGRAPH_REAL_AGENT") else "stand_in")
CONFIG = HERE / "ladygraph.yaml"                      # the gateway, engine, languages and candidate rules
PASSAGES = [p for p in (HERE / "sample_passages.md").read_text(encoding="utf-8").split("\n\n") if p.strip()]
ANSWER = """terms:
  KPI:
    en: key performance indicator
    kind: public
    source: web search: standard term
    confidence: high
  KHKD:
    en: business plan
    kind: internal
    source: documents
    confidence: high
  Phòng Kế Toán:
    en: Accounting Department
    kind: internal
    source: own knowledge
    confidence: high
  Hội Đồng Rủi Ro:
    en: Risk Board
    kind: internal
    source: own knowledge
    confidence: high
# END
"""


class ScriptedAgent:
    """Stands in for Claude Code: writes its answer into the work folder, and logs the one search it 'made'."""
    def run(self, workdir: Path) -> RunResult:
        (workdir / "lexicon_out.yaml").write_text(ANSWER, encoding="utf-8")
        (workdir / "search_queries.jsonl").write_text(json.dumps({"query": "kpi"}) + "\n", encoding="utf-8")
        return RunResult(returncode=0, turns=5, seconds=1.0, timed_out=False, log=workdir / "harness.jsonl")


real = bool(os.environ.get("LADYGRAPH_REAL_AGENT"))
config = load_builder_config(CONFIG)
print(f"Agent: {'REAL: claude CLI -> ' + config.gateway.base_url + ', engine ' + config.engine if real else 'a scripted stand-in (offline)'}")
OUT_DIR.mkdir(parents=True, exist_ok=True)
out = OUT_DIR / "glossary.proposed.yaml"
domain = load_prompt(CONFIG).domain
tracer = Tracer("actions", workdir=OUT_DIR / "work")
if real:
    for line in work_folder_intro(OUT_DIR / "work"):          # say where the agent works and what each file is, before its calls scroll by
        tracer.note(line)
report = build_glossary(config, PASSAGES, workdir=OUT_DIR / "work", out=out, domain=domain,
                        runner=ClaudeCodeRunner(config, domain, on_event=tracer) if real else ScriptedAgent())   # real: shows the agent's calls live
print(f"\n1. Built: {report.candidates} candidates, {report.proposed} proposed, {report.searches} search logged, "
      f"{report.capped_high} high claim(s) capped to medium")

glossary = Glossary.load(out)
print("\n2. Every entry is only PROPOSED:", {t.vi[0]: (t.status, t.confidence) for t in glossary.terms})
text, bad = "Gửi báo cáo KPI.", "Send the report."          # the translation lost the term
print("   the gate ignores proposed terms:", gate(text, bad, glossary), "| the model is shown them as hints:", repr(term_hint(text, glossary)))

print("\n3. A person reads the file and approves what they trust (here: every entry with confidence high):")
authoring(["approve", "--in", str(out), "--confidence", "high"])
glossary = Glossary.load(out)
print("   statuses now:", {t.vi[0]: t.status for t in glossary.terms})
print("   the gate enforces approved terms:", gate(text, bad, glossary))
print(f"\nFiles stay in {OUT_DIR}: glossary.proposed.yaml (the result, now with approved entries) and work/ (the agent's folder).")
