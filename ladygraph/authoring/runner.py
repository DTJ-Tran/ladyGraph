"""The agent runner: Claude Code (headless, `--bare`) whose ENGINE is a model served by a gateway (LiteLLM or any
Anthropic-compatible endpoint). The harness is the sandbox: `--bare` skips user settings and hooks, `--tools Read,Edit` leaves it
no shell, no write-anywhere and no web, and the only extra tool is the guarded `search_term` (authoring/search_guard.py).
It reads a work folder and appends entries to `lexicon_out.yaml` by editing the `# END` marker. The turn log goes to `harness.jsonl`.

Needs the `claude` CLI on PATH and the endpoint running (docs/gateway_contract.md); `python -m ladygraph.authoring doctor` checks both."""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ladygraph.authoring.config import GlossaryBuilderConfig
from ladygraph.authoring.trace import Callback, parse_line

LOCAL_KEY = "sk-ladygraph-local"      # a placeholder: Claude Code insists on some key; an endpoint that does not check keys ignores it

PROMPT = """You build a {source} -> {target} term list for translating {domain} with a small model. Files in this folder: document_chunks.txt (the documents, passages headed "## pN"), candidates.txt (term | passages | one context line) and lexicon_out.yaml (already exists: the line "terms:" and a final line "# END").
First Read document_chunks.txt and candidates.txt. For EVERY term in candidates.txt decide: kind = public (a real-world name or standard term) or internal (defined only by these documents); the {target} rendering; confidence. Rules: internal terms take their {target} ONLY from how the documents use or expand them; public terms may use your own knowledge{search_clause}. If the meaning is unclear or the abbreviation is ambiguous, set en: null and confidence: low. Never invent. Confidence: high = a search result or an explicit expansion in the documents confirms it; medium = the documents clearly show the meaning; low = a guess.
Add entries in batches of about 12 with the Edit tool: old_string "# END", new_string = the new entries followed by "# END". Entry format, indented two spaces under terms:
  TERM:
    en: {target} text or null
    keep_original: true or false
    kind: public or internal
    source: documents or own knowledge{source_hint}
    confidence: high, medium or low
Do NOT reply until lexicon_out.yaml has an entry for every candidate (as many as lines in candidates.txt). Then reply with one line of counts."""


@dataclass
class RunResult:
    returncode: int
    turns: int | None
    seconds: float
    timed_out: bool
    log: Path


class RunnerError(RuntimeError):
    pass


def gateway_key(cfg: GlossaryBuilderConfig) -> str:
    """The key sent to the gateway: the environment variable the config names, else the local default (a localhost gateway)."""
    g = cfg.gateway
    return os.environ.get(g.api_key_env, LOCAL_KEY) if g.api_key_env else LOCAL_KEY


class ClaudeCodeRunner:
    def __init__(self, cfg: GlossaryBuilderConfig, domain: str = "documents", on_event: Callback | None = None):
        self.cfg, self.domain, self.on_event = cfg, domain, on_event      # on_event: called with each parsed stream-json event

    def prompt(self) -> str:
        searching = self.cfg.search.provider != "none"
        return PROMPT.format(
            source=self.cfg.source_language, target=self.cfg.target_language, domain=self.domain,
            search_clause=(f"; you also have the tool search_term (web search): for PUBLIC terms call it with the term only ({self.cfg.search.max_words} "
                           "words at most, never a sentence) and use the result") if searching else "; you have no web search",
            source_hint=" or a search" if searching else "")

    def command(self, workdir: Path) -> tuple[list[str], dict[str, str]]:
        """The command line and the environment. The gateway key goes in the environment only, never on the command line."""
        cfg, g = self.cfg, self.cfg.gateway
        workdir = workdir.resolve()            # the agent runs INSIDE the work folder: a relative path here would resolve twice
        workdir.mkdir(parents=True, exist_ok=True)
        cmd = ["claude", "--bare", "-p", self.prompt(), "--model", cfg.engine, "--tools", "Read,Edit", "--permission-mode", "acceptEdits",
               "--max-turns", str(cfg.limits.max_turns), "--output-format", "stream-json", "--verbose"]
        if cfg.search.provider != "none":
            mcp = workdir / "mcp.json"
            guard = ["-m", "ladygraph.authoring.search_guard", "--env", cfg.search.api_key_env, "--log", str(workdir / "search_queries.jsonl"),
                     "--max-words", str(cfg.search.max_words), "--max-chars", str(cfg.search.max_chars)]
            mcp.write_text(json.dumps({"mcpServers": {"search_guard": {"command": sys.executable, "args": guard,
                                       "env": {cfg.search.api_key_env: "${%s}" % cfg.search.api_key_env}}}}), encoding="utf-8")
            cmd += ["--mcp-config", str(mcp), "--strict-mcp-config", "--allowedTools", "mcp__search_guard__search_term"]
        env = {**os.environ, "ANTHROPIC_BASE_URL": g.base_url, "ANTHROPIC_API_KEY": gateway_key(cfg),
               **{f"ANTHROPIC_DEFAULT_{slot}_MODEL": cfg.engine for slot in ("SONNET", "OPUS", "HAIKU")}}
        return cmd, env

    def run(self, workdir: Path) -> RunResult:
        """Start the agent and read its `stream-json` output as it arrives: each line goes to harness.jsonl and, parsed, to `on_event`
        (a live view, see authoring/trace.py). The timeout kills the process; what the agent wrote so far is still usable."""
        if shutil.which("claude") is None:
            raise RunnerError("the `claude` CLI is not on PATH (install Claude Code; it runs on your gateway, not on Anthropic's API)")
        workdir = workdir.resolve()
        cmd, env = self.command(workdir)
        log = workdir / "harness.jsonl"
        started, turns = time.time(), None
        with log.open("w", encoding="utf-8") as out, (workdir / "harness.err").open("w", encoding="utf-8") as err:
            proc = subprocess.Popen(cmd, cwd=workdir, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
            timer = threading.Timer(self.cfg.limits.timeout_s, proc.kill)
            timer.start()
            try:
                for line in proc.stdout:
                    out.write(line)
                    out.flush()
                    event = parse_line(line.strip())
                    if event is None:
                        continue
                    if event.get("type") == "result":
                        turns = event.get("num_turns")
                    if self.on_event:
                        self.on_event(event)
                code = proc.wait()
            finally:
                timer.cancel()
                if proc.poll() is None:
                    proc.kill()
            timed_out = time.time() - started >= self.cfg.limits.timeout_s and code < 0
        code = -1 if timed_out else code
        return RunResult(code, turns, time.time() - started, timed_out, log)
