"""Build a proposed glossary: texts -> candidate terms -> agent -> repaired, validated, confidence-capped proposals -> glossary.proposed.yaml."""
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from ladygraph.authoring.candidates import find_candidates
from ladygraph.authoring.config import GlossaryBuilderConfig
from ladygraph.authoring.proposals import cap_confidence, parse_proposals, searched_terms, to_glossary_yaml
from ladygraph.authoring.runner import ClaudeCodeRunner, RunnerError

STUB = "terms:\n# END\n"


@dataclass
class BuildReport:
    candidates: int
    proposed: int
    unresolved: int
    quoted_values: int          # field values the agent wrote with an unquoted colon, quoted before parsing
    dropped_not_asked: int      # entries for terms that were not candidates
    capped_high: int            # `high` claims lowered to `medium` for want of a search or an expansion
    searches: int
    turns: int | None
    seconds: float
    timed_out: bool
    output: Path


def build_glossary(cfg: GlossaryBuilderConfig, texts: Iterable[str], *, workdir: Path, out: Path, domain: str = "documents",
                   known: Iterable[str] = (), runner=None) -> BuildReport:
    texts = list(texts)
    found = find_candidates(texts, cfg.candidates, known)
    if not found:
        raise ValueError("no candidate terms: lower candidates.min_count or add patterns")
    workdir.mkdir(parents=True, exist_ok=True)
    body, size = [], 0
    for n, text in enumerate(texts, 1):
        if size + len(text) > cfg.limits.max_document_chars:
            break
        body.append(f"## p{n}\n{text}")
        size += len(text)
    (workdir / "document_chunks.txt").write_text("\n\n".join(body), encoding="utf-8")
    (workdir / "candidates.txt").write_text("\n".join(f"{c.term} | in {c.count} passages | {c.context}" for c in found), encoding="utf-8")
    (workdir / "lexicon_out.yaml").write_text(STUB, encoding="utf-8")
    (workdir / "search_queries.jsonl").write_text("", encoding="utf-8")
    result = (runner or ClaudeCodeRunner(cfg, domain)).run(workdir)
    if result.returncode != 0 and not result.timed_out:           # never report "0 proposed" for a run that did not happen
        err = workdir / "harness.err"
        raise RunnerError(f"the agent exited with code {result.returncode}: {err.read_text(encoding='utf-8').strip()[-400:] if err.exists() else 'no error output'}")
    props, stats = parse_proposals((workdir / "lexicon_out.yaml").read_text(encoding="utf-8"), [c.term for c in found])
    queries = searched_terms(workdir / "search_queries.jsonl")
    capped = cap_confidence(props, queries, texts)
    if not props:
        raise RunnerError("the agent wrote no entries (see harness.jsonl in the work folder)" + ("; it timed out" if result.timed_out else ""))
    text, unresolved = to_glossary_yaml(props, f"Built by ladygraph.authoring (engine {cfg.engine}). status: proposed until a person approves it.")
    out.write_text(text, encoding="utf-8")
    return BuildReport(len(found), len(props) - len(unresolved), len(unresolved), stats["quoted_values"], stats["dropped_not_asked"], capped,
                       len(queries), result.turns, result.seconds, result.timed_out, out)
