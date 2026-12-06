"""python -m ladygraph.authoring <build | doctor | approve> ...   (see docs/glossary_builder.example.yaml)"""
import argparse
import json
import shutil
import urllib.request
from datetime import datetime
from pathlib import Path

import yaml

from ladygraph.authoring.build import build_glossary
from ladygraph.authoring.candidates import find_candidates
from ladygraph.authoring.config import load_builder_config
from ladygraph.authoring.runner import ClaudeCodeRunner, gateway_key
from ladygraph.authoring.trace import Tracer, work_folder_intro
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.prompt import load_prompt

RANK = {"low": 0, "medium": 1, "high": 2}


def _texts(args, config: Path) -> list[str]:
    if args.texts:
        return [block for f in args.texts for block in Path(f).read_text(encoding="utf-8").split("\n\n") if block.strip()]
    if not args.source:
        raise SystemExit("give --source NAME (a source in the config) or --texts FILE...")
    from ladygraph.sources.factory import load_sources
    raw = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    source, scope, now, texts = load_sources(config)[args.source], args.scope or raw.get("scope"), datetime.now(DEFAULT_TZ), []
    for unit in source.manifest(scope, now):
        texts += [p.text for p in source.read(scope, unit).passages]
    return texts


def _build(args) -> int:
    config = Path(args.config)
    cfg, domain = load_builder_config(config), load_prompt(config).domain
    texts = _texts(args, config)
    known: list[str] = []
    if args.glossary and Path(args.glossary).exists():
        from ladygraph.llm.translate import Glossary
        known = [v for t in Glossary.load(args.glossary).terms for v in t.vi]
    if args.dry_run:
        found = find_candidates(texts, cfg.candidates, known)
        print(f"{len(texts)} passages, {len(found)} candidate terms; first: " + ", ".join(c.term for c in found[:15]))
        cmd, _ = ClaudeCodeRunner(cfg, domain).command(Path(args.workdir))
        print("command:", " ".join(cmd[:3]), "...", " ".join(cmd[4:]))
        return 0
    tracer = Tracer("quiet" if args.quiet else "full" if args.trace else "actions", workdir=Path(args.workdir))
    tracer.note(f"build: {len(texts)} passages, engine {cfg.engine!r} via {cfg.gateway.base_url}, search {cfg.search.provider}")
    for line in work_folder_intro(Path(args.workdir)):
        tracer.note(line)
    r = build_glossary(cfg, texts, workdir=Path(args.workdir), out=Path(args.out or cfg.output), domain=domain, known=known,
                       runner=ClaudeCodeRunner(cfg, domain, on_event=tracer))
    print(f"{r.candidates} candidates -> {r.proposed} proposed, {r.unresolved} unresolved | searches {r.searches}, 'high' lowered {r.capped_high}, "
          f"yaml values quoted {r.quoted_values} | {r.seconds:.0f} s, turns {r.turns}{', TIMED OUT (partial)' if r.timed_out else ''} -> {r.output}")
    return 0


def _doctor(args) -> int:
    cfg, bad = load_builder_config(args.config), 0
    checks = [("`claude` CLI on PATH", shutil.which("claude") is not None)]
    try:
        req = urllib.request.Request(cfg.gateway.base_url.rstrip("/") + "/v1/models", headers={"Authorization": "Bearer " + gateway_key(cfg)})
        with urllib.request.urlopen(req, timeout=5) as r:
            models = [m["id"] for m in json.load(r)["data"]]
        checks += [("gateway reachable", True), (f"gateway serves the engine {cfg.engine!r}", cfg.engine in models)]
    except Exception as e:
        checks.append((f"gateway reachable at {cfg.gateway.base_url} ({type(e).__name__}; if it needs a key, name it in gateway.api_key_env)", False))
    if cfg.search.provider != "none":
        import os
        checks.append((f"search key in the environment ({cfg.search.api_key_env})", bool(os.environ.get(cfg.search.api_key_env))))
    for label, ok in checks:
        print(("ok   " if ok else "FAIL ") + label)
        bad += not ok
    return 1 if bad else 0


def _approve(args) -> int:
    data = yaml.safe_load(Path(args.input).read_text(encoding="utf-8")) or {}
    wanted, n = set(args.terms or []), 0
    for entry in data.get("terms", []):
        by_term = entry["vi"][0] in wanted
        by_confidence = args.confidence and RANK.get(entry.get("confidence", "low"), 0) >= RANK[args.confidence]
        if entry.get("status") == "proposed" and (by_term or by_confidence):
            entry["status"], n = "approved", n + 1
    Path(args.out or args.input).write_text("# status: approved entries are enforced by the translator's gate; proposed ones are hints.\n" +
                                            yaml.safe_dump(data, allow_unicode=True, sort_keys=False, width=140), encoding="utf-8")
    print(f"approved {n} entries -> {args.out or args.input}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m ladygraph.authoring")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build a proposed glossary")
    b.add_argument("--config", required=True)
    b.add_argument("--source", help="a source name in the config; its passages are the texts")
    b.add_argument("--scope")
    b.add_argument("--texts", nargs="+", help="plain text or markdown files instead of a source (blank lines separate passages)")
    b.add_argument("--workdir", default="glossary_work")
    b.add_argument("--out")
    b.add_argument("--glossary", help="an existing glossary; its terms are not asked about again")
    b.add_argument("--dry-run", action="store_true", help="show the candidates and the command; run nothing")
    b.add_argument("--trace", action="store_true", help="also show the agent's thinking and each tool result (default: tool calls and its words)")
    b.add_argument("--quiet", action="store_true", help="show nothing while the agent runs, only the final summary")
    d = sub.add_parser("doctor", help="check the claude CLI, the gateway and the search key")
    d.add_argument("--config", required=True)
    a = sub.add_parser("approve", help="mark proposed entries approved, by term or by minimum confidence")
    a.add_argument("--in", dest="input", required=True)
    a.add_argument("--out")
    a.add_argument("--terms", nargs="*")
    a.add_argument("--confidence", choices=list(RANK))
    args = ap.parse_args(argv)
    return {"build": _build, "doctor": _doctor, "approve": _approve}[args.cmd](args)
