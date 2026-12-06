"""The authoring tool: config, candidates, proposals, the guarded search, the runner's command, the build, the CLI. No network, no `claude` CLI."""
import json
import textwrap
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ladygraph.authoring import cli, search_guard
from ladygraph.authoring.build import build_glossary
from ladygraph.authoring.candidates import find_candidates
from ladygraph.authoring.config import Candidates, GlossaryBuilderConfig, load_builder_config
from ladygraph.authoring.proposals import (Proposal, cap_confidence, explicit_expansion, parse_proposals, repair_yaml,
                                           to_glossary_yaml)
from ladygraph.authoring.runner import ClaudeCodeRunner, RunnerError, RunResult
from ladygraph.llm.translate import Glossary, gate

TEXTS = ["Điểm thực hiện kế hoạch (THKH) của Hub KHUT và CASA.", "THKH theo CASA. NPL cao.", "Chỉ tiêu CASA tăng; NPL giảm."]
CFG = GlossaryBuilderConfig(engine="nim-fast")


def test_the_config_validates_and_a_typo_is_an_error(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("glossary_builder:\n  engine: nim-fast\n  search: {provider: tavily}\n", encoding="utf-8")
    cfg = load_builder_config(f)
    assert cfg.engine == "nim-fast" and cfg.search.provider == "tavily" and cfg.search.max_words == 4 and cfg.output == "glossary.proposed.yaml"
    with pytest.raises(ValidationError):
        GlossaryBuilderConfig.model_validate({"engine": "x", "serch": {}})
    f.write_text("sources: []\n", encoding="utf-8")
    with pytest.raises(ValueError, match="glossary_builder"):
        load_builder_config(f)


def test_candidates_are_counted_per_passage_filtered_and_given_a_context():
    got = {c.term: c for c in find_candidates(TEXTS, Candidates(min_count=2))}
    assert set(got) >= {"THKH", "CASA", "NPL"} and got["CASA"].count == 3 and got["THKH"].count == 2
    assert "Điểm thực hiện kế hoạch (THKH)" in got["THKH"].context
    assert "KHUT" not in got                                                              # once only: under min_count
    assert "CASA" not in {c.term for c in find_candidates(TEXTS, Candidates(), known=["casa"])}
    assert "NPL" not in {c.term for c in find_candidates(TEXTS, Candidates(ignore=["^NPL$"]))}
    assert len(find_candidates(TEXTS, Candidates(max_terms=1))) == 1


def test_the_agents_unquoted_colons_are_repaired():
    raw = "terms:\n  CASA:\n    en: Current account\n    source: web search: tavily result\n    confidence: high\n"
    fixed, n = repair_yaml(raw)
    assert n == 1 and yaml.safe_load(fixed)["terms"]["CASA"]["source"] == "web search: tavily result"
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(raw)


def test_proposals_drop_unknown_terms_normalise_null_and_default_bad_fields():
    raw = textwrap.dedent("""
        terms:
          CASA: {en: Current account savings account, kind: public, confidence: high, source: own knowledge}
          KH: {en: "null", confidence: certain}
          GHOST: {en: x}
    """)
    props, stats = parse_proposals(raw, ["CASA", "KH"])
    assert set(props) == {"CASA", "KH"} and stats["dropped_not_asked"] == 1
    assert props["KH"].en is None and props["KH"].confidence == "low"


def test_an_explicit_expansion_is_found_by_the_initials():
    assert explicit_expansion("THKH", ["điểm thực hiện kế hoạch (THKH) như sau"])
    assert not explicit_expansion("NPL", ["điểm thực hiện kế hoạch (THKH)"])
    assert not explicit_expansion("THKH", ["THKH alone"])


def test_high_confidence_must_be_earned_by_a_search_or_an_expansion():
    props = {t: Proposal(en="x", confidence="high") for t in ("CASA", "THKH", "NPL")}
    capped = cap_confidence(props, queries=["casa ngân hàng"], texts=TEXTS)
    assert props["CASA"].confidence == "high" and props["THKH"].confidence == "high"      # searched / spelled out in the texts
    assert props["NPL"].confidence == "medium" and capped == 1
    unknown = {"KH": Proposal(en=None, confidence="high")}
    cap_confidence(unknown, [], [])
    assert unknown["KH"].confidence == "low"


def test_the_output_is_a_proposed_glossary_the_translator_can_load_and_its_gate_ignores(tmp_path):
    props = {"HĐTG": Proposal(en="term deposit contract", kind="public", confidence="high", source="web"), "KH": Proposal(en=None)}
    text, unresolved = to_glossary_yaml(props, "test")
    f = tmp_path / "g.yaml"
    f.write_text(text, encoding="utf-8")
    g = Glossary.load(f)
    assert unresolved == ["KH"] and [t.status for t in g.terms] == ["proposed"] and g.terms[0].expect == ("term deposit contract",)
    assert not gate("Hợp đồng HĐTG đã ký.", "The contract was signed.", g)               # proposed: not enforced


def test_the_search_guard_refuses_a_sentence_and_logs_only_what_it_sends(tmp_path, monkeypatch):
    log, calls = tmp_path / "q.jsonl", []

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return b""

    def fake_urlopen(req, timeout=0):
        calls.append(json.loads(req.data)["query"])
        return Resp()

    monkeypatch.setattr(search_guard.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(search_guard.json, "load", lambda r: {"answer": "ok", "results": []})
    sentence = "Tỷ lệ hoàn thành kế hoạch lợi nhuận trước thuế thấp hơn 90 phần trăm"
    assert search_guard.search(sentence, "k", log).startswith("REFUSED")
    assert calls == [] and not log.exists()                                              # a refused query is neither sent nor logged
    assert search_guard.search("CASA ngân hàng", "k", log).startswith("answer: ok")
    assert calls == ["CASA ngân hàng"] and json.loads(log.read_text().splitlines()[0])["query"] == "CASA ngân hàng"


def test_the_runner_builds_a_sealed_command_and_keeps_keys_off_it(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_GATEWAY_KEY", "s3cret-gateway")
    monkeypatch.setenv("TAVILY_SEARCH_API", "s3cret-search")
    cfg = GlossaryBuilderConfig.model_validate({"engine": "nim-fast", "gateway": {"api_key_env": "MY_GATEWAY_KEY"}, "search": {"provider": "tavily"}})
    cmd, env = ClaudeCodeRunner(cfg, "bank policy text").command(tmp_path)
    assert cmd[:3] == ["claude", "--bare", "-p"] and cmd[cmd.index("--tools") + 1] == "Read,Edit" and "Bash" not in " ".join(cmd)
    assert cmd[cmd.index("--allowedTools") + 1] == "mcp__search_guard__search_term" and "--strict-mcp-config" in cmd
    assert "s3cret" not in " ".join(cmd) and env["ANTHROPIC_API_KEY"] == "s3cret-gateway" and env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "nim-fast"
    mcp = (tmp_path / "mcp.json").read_text(encoding="utf-8")
    assert "s3cret" not in mcp and "${TAVILY_SEARCH_API}" in mcp                          # the key is passed by reference, never written
    assert "bank policy text" in cmd[3] and "search_term" in cmd[3]
    cmd, env = ClaudeCodeRunner(CFG).command(tmp_path / "x")
    assert "--mcp-config" not in cmd and "no web search" in cmd[3] and env["ANTHROPIC_API_KEY"] == "sk-ladygraph-local"


def test_a_missing_claude_cli_is_a_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr("ladygraph.authoring.runner.shutil.which", lambda name: None)
    with pytest.raises(RunnerError, match="claude"):
        ClaudeCodeRunner(CFG).run(tmp_path)


def _fake_claude(tmp_path, monkeypatch, body: str) -> None:
    """Puts an executable `claude` first on PATH: a Python script that prints stream-json lines, as the real CLI does."""
    exe = tmp_path / "bin" / "claude"
    exe.parent.mkdir()
    exe.write_text("#!/usr/bin/env python3\nimport json, sys, time\n" + textwrap.dedent(body), encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", f"{exe.parent}:{__import__('os').environ['PATH']}")


def test_the_runner_hands_each_agent_event_over_as_it_arrives_and_keeps_the_raw_log(tmp_path, monkeypatch):
    _fake_claude(tmp_path, monkeypatch, """
        def emit(e): print(json.dumps(e), flush=True)
        emit({"type": "system", "subtype": "init", "model": "m", "tools": ["Read"]})
        emit({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "/w/candidates.txt"}}]}})
        print("not json at all", flush=True)
        emit({"type": "result", "num_turns": 3, "duration_ms": 1200})
    """)
    events = []
    result = ClaudeCodeRunner(CFG, on_event=events.append).run(tmp_path / "work")
    assert [e["type"] for e in events] == ["system", "assistant", "result"] and result.turns == 3 and not result.timed_out
    assert "not json at all" in result.log.read_text(encoding="utf-8")                      # the raw log keeps every line


def test_a_stuck_agent_is_killed_at_the_timeout_and_what_it_wrote_is_kept(tmp_path, monkeypatch):
    _fake_claude(tmp_path, monkeypatch, """
        print(json.dumps({"type": "system", "subtype": "init", "model": "m", "tools": []}), flush=True)
        time.sleep(60)
    """)
    cfg = GlossaryBuilderConfig.model_validate({"engine": "m", "limits": {"timeout_s": 1}})
    started = __import__("time").time()
    result = ClaudeCodeRunner(cfg).run(tmp_path / "work")
    assert result.timed_out and result.returncode == -1 and __import__("time").time() - started < 15
    assert '"init"' in result.log.read_text(encoding="utf-8")


def test_the_trace_shows_tool_calls_and_words_by_default_and_thinking_only_in_full():
    from ladygraph.authoring.trace import Tracer, lines_for
    think = {"type": "assistant", "message": {"content": [{"type": "thinking", "thinking": "plan it"}]}}
    call = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "mcp__search_guard__search_term", "input": {"term": "KPI"}}]}}
    edit = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Edit", "input": {"file_path": "/a/lexicon_out.yaml",
            "new_string": "  KPI:\n    en: x\n  KHKD:\n    en: y\n# END"}}]}}
    result = {"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}}
    assert lines_for(think) == [] and lines_for(think, "full") == ["   thinks: plan it"]
    assert lines_for(call) == ["-> search the web for 'KPI'"] and lines_for(edit) == ["-> edit lexicon_out.yaml (+2 entries)"]
    assert lines_for(result) == [] and lines_for(result, "full") == ["   result: ok"]
    import io
    quiet, out = io.StringIO(), io.StringIO()
    Tracer("quiet", quiet)(call)
    Tracer("actions", out)(call)
    assert quiet.getvalue() == "" and "search the web for 'KPI'" in out.getvalue()
    with pytest.raises(ValueError):
        Tracer("loud")


def test_the_trace_shows_files_in_the_work_folder_relative_to_it_and_other_files_in_full(tmp_path):
    from ladygraph.authoring.trace import lines_for, work_folder_intro
    work = tmp_path / "work"
    inside = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": str(work / "candidates.txt")}}]}}
    outside = {"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "/etc/hosts"}}]}}
    assert lines_for(inside, workdir=work) == ["-> read candidates.txt"] and lines_for(outside, workdir=work) == ["-> read /etc/hosts"]
    intro = work_folder_intro(work)
    assert str(work.resolve()) in intro[0] and any("lexicon_out.yaml" in line and "answer" in line for line in intro)


class FakeRunner:
    """Writes what an agent would: valid entries, an unquoted colon, an over-confident claim, an unknown term and an unresolved one."""
    def run(self, workdir: Path) -> RunResult:
        (workdir / "lexicon_out.yaml").write_text(textwrap.dedent("""
            terms:
              CASA:
                en: Current account savings account
                kind: public
                source: web search: tavily
                confidence: high
              NPL:
                en: Non-performing loan
                kind: public
                source: own knowledge
                confidence: high
              THKH:
                en: plan implementation score
                kind: internal
                source: documents
                confidence: high
              GHOST:
                en: not asked
              # END
        """), encoding="utf-8")
        with (workdir / "search_queries.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"query": "CASA ngân hàng"}) + "\n")
        return RunResult(0, 12, 3.0, False, workdir / "harness.jsonl")


def test_build_runs_the_whole_flow_and_reports_what_it_repaired_and_capped(tmp_path):
    out = tmp_path / "glossary.proposed.yaml"
    r = build_glossary(CFG, TEXTS, workdir=tmp_path / "work", out=out, runner=FakeRunner())
    assert (r.candidates, r.proposed, r.dropped_not_asked, r.searches, r.turns) == (3, 3, 1, 1, 12)
    assert r.quoted_values == 1 and r.capped_high == 1                                    # NPL: no search, no expansion in the texts
    by = {e["vi"][0]: e for e in yaml.safe_load(out.read_text(encoding="utf-8"))["terms"]}
    assert by["CASA"]["confidence"] == "high" and by["THKH"]["confidence"] == "high" and by["NPL"]["confidence"] == "medium"
    assert all(e["status"] == "proposed" for e in by.values())
    assert (tmp_path / "work" / "candidates.txt").read_text(encoding="utf-8").count("\n") == 2
    assert [t.status for t in Glossary.load(out).terms] == ["proposed"] * 3


def test_build_refuses_when_there_is_nothing_to_ask(tmp_path):
    with pytest.raises(ValueError, match="no candidate"):
        build_glossary(CFG, ["plain lowercase text"], workdir=tmp_path / "w", out=tmp_path / "o.yaml", runner=FakeRunner())


def _config(tmp_path) -> Path:
    f = tmp_path / "ladygraph.yaml"
    f.write_text("prompt: {domain: bank policy text}\nglossary_builder: {engine: nim-fast, candidates: {min_count: 2}}\n", encoding="utf-8")
    return f


def test_the_cli_dry_run_shows_candidates_and_runs_nothing(tmp_path, capsys):
    texts = tmp_path / "t.md"
    texts.write_text("\n\n".join(TEXTS), encoding="utf-8")
    assert cli.main(["build", "--config", str(_config(tmp_path)), "--texts", str(texts), "--workdir", str(tmp_path / "w"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "3 passages" in out and "CASA" in out and "claude --bare -p" in out


def test_the_cli_approves_by_term_and_by_confidence(tmp_path, capsys):
    f = tmp_path / "p.yaml"
    f.write_text(yaml.safe_dump({"terms": [{"vi": ["A"], "en": "a", "status": "proposed", "confidence": "high"},
                                           {"vi": ["B"], "en": "b", "status": "proposed", "confidence": "medium"},
                                           {"vi": ["C"], "en": "c", "status": "proposed", "confidence": "low"}]}), encoding="utf-8")
    assert cli.main(["approve", "--in", str(f), "--terms", "C", "--confidence", "high"]) == 0
    status = {e["vi"][0]: e["status"] for e in yaml.safe_load(f.read_text(encoding="utf-8"))["terms"]}
    assert status == {"A": "approved", "B": "proposed", "C": "approved"}


def test_doctor_reports_an_unreachable_gateway_without_crashing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(cli.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("refused")))
    assert cli.main(["doctor", "--config", str(_config(tmp_path))]) == 1
    out = capsys.readouterr().out
    assert "ok   `claude` CLI on PATH" in out and "FAIL gateway reachable" in out


def test_the_dry_run_works_when_the_work_folder_does_not_exist_yet(tmp_path, capsys):
    f = tmp_path / "ladygraph.yaml"
    f.write_text("glossary_builder: {engine: nim-fast, search: {provider: tavily}}\n", encoding="utf-8")
    texts = tmp_path / "t.md"
    texts.write_text("\n\n".join(TEXTS), encoding="utf-8")
    assert cli.main(["build", "--config", str(f), "--texts", str(texts), "--workdir", str(tmp_path / "not" / "yet"), "--dry-run"]) == 0
    assert (tmp_path / "not" / "yet" / "mcp.json").exists()


def test_doctor_sends_the_configured_gateway_key_and_checks_the_engine_is_served(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MY_GATEWAY_KEY", "the-configured-key")
    seen = {}

    class Resp:
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        seen["auth"] = req.headers.get("Authorization")
        return Resp()

    f = tmp_path / "ladygraph.yaml"
    f.write_text("glossary_builder: {engine: nim-fast, gateway: {api_key_env: MY_GATEWAY_KEY}}\n", encoding="utf-8")
    monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(cli.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(cli.json, "load", lambda r: {"data": [{"id": "nim-big"}]})
    assert cli.main(["doctor", "--config", str(f)]) == 1                                    # nim-fast is not among the served models
    out = capsys.readouterr().out
    assert seen["auth"] == "Bearer the-configured-key" and "FAIL gateway serves the engine 'nim-fast'" in out


def test_a_relative_work_folder_gives_absolute_paths_because_the_agent_runs_inside_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = GlossaryBuilderConfig.model_validate({"engine": "nim-fast", "search": {"provider": "tavily"}})
    cmd, _ = ClaudeCodeRunner(cfg).command(Path("work"))
    mcp = Path(cmd[cmd.index("--mcp-config") + 1])
    assert mcp.is_absolute() and mcp.exists() and mcp == (tmp_path / "work" / "mcp.json").resolve()
    assert str(tmp_path.resolve() / "work" / "search_queries.jsonl") in mcp.read_text(encoding="utf-8")


class FailingRunner:
    def run(self, workdir: Path) -> RunResult:
        (workdir / "harness.err").write_text("Error: Invalid MCP configuration", encoding="utf-8")
        return RunResult(1, None, 0.1, False, workdir / "harness.jsonl")


class SilentRunner:
    def run(self, workdir: Path) -> RunResult:
        return RunResult(0, 3, 1.0, False, workdir / "harness.jsonl")           # exits cleanly but writes nothing


def test_a_failed_or_empty_agent_run_is_an_error_not_zero_proposals(tmp_path):
    with pytest.raises(RunnerError, match="Invalid MCP configuration"):
        build_glossary(CFG, TEXTS, workdir=tmp_path / "a", out=tmp_path / "a.yaml", runner=FailingRunner())
    with pytest.raises(RunnerError, match="no entries"):
        build_glossary(CFG, TEXTS, workdir=tmp_path / "b", out=tmp_path / "b.yaml", runner=SilentRunner())
    assert not (tmp_path / "a.yaml").exists() and not (tmp_path / "b.yaml").exists()
