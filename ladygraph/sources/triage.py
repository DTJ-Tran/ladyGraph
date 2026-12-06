"""Let a Decider judge which fields of a config entry are knowledge, so nobody has to list `exclude:` by hand.

A blueprint mixes business meaning (a rule's markers, a glossary note) with settings nobody asks about (a switch, a
channel, an e-mail address to notify). `FieldTriage` asks a Decider one question per kind of field:

    Field "notify" of a escalation rule: it holds an e-mail address.   knowledge, or a setting?

Three decisions keep this fast and safe:

  * One decision per (entry kind, field name, kind of value), never per value. A blueprint has dozens of field
    kinds and thousands of values, so the model runs dozens of times, and only the first time.
  * The answer is saved in a JSON file (`cache`). Later runs only read it, with no model. The file is meant to be
    read and edited: change `keep` to override a decision, delete an entry to decide it again.
    This matters for correctness too. Flattened text is fingerprinted and read again by the Resolver at search time,
    so a model that answered differently on a later run would make valid evidence look stale.
  * It fails open. A field is dropped only when the Decider confidently says "setting" (probability of at least
    `drop_threshold`). An uncertain answer or a model error keeps the field, because losing knowledge costs more
    than keeping noise. A failed call is not saved, so it is tried again next time.

The caller never sends fields the rule author already chose (see `EntryFlattener`): `fields`, `render`, `labels`,
`metadata` and the title are kept without asking. The Decider reads English, so it is asked about the field's name and
the kind of value ("an e-mail address", "a yes or no switch"), not about the value itself.

Fill the cache once, with a real model, and review it:

    PYTHONPATH=. python -m sources.triage --config <ladygraph.yaml> --scope <scope> --decider lite|clef|vertex
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path
from typing import Any

from ladygraph.core.normalize import faithful, fingerprint
from ladygraph.decision.base import Decider, Option, PickSpec, Preparable

KNOWLEDGE = Option("knowledge", "A fact, rule, definition, condition, limit, synonym or meaning that a staff member "
                                "could ask a question about, or a description of what a domain covers and who owns it",
                   label="Knowledge")
SETTING = Option("setting", "A technical setting that holds no business meaning (an on or off switch, an identifier, "
                            "a contact address, a channel, a display format, a count limit), or an instruction on how an "
                            "assistant should answer (tone, language, layout, refusals, confidentiality)",
                 label="Setting")
INSTRUCTIONS = ("Decide whether the field carries business knowledge or is only a technical setting. "
                "Answer none of these if you cannot tell.")
TEXT_INSTRUCTIONS = ("Decide whether this text describes the domain (what it covers, who owns it, what terms mean) or "
                     "only tells an assistant how to behave. Answer none of these if you cannot tell.")
SPEC = PickSpec(options=(KNOWLEDGE, SETTING), allow_other=True, instructions=INSTRUCTIONS)

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_URL = re.compile(r"^https?://\S+$", re.I)
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}")
_IDENTIFIER = re.compile(r"^[A-Za-z0-9_.:/-]{1,40}$")


def value_type(value: Any) -> str:
    """A stable English phrase for the kind of value. It is part of the cache key, so it must not depend on the value."""
    if isinstance(value, bool):
        return "a yes or no switch"
    if isinstance(value, (int, float)):
        return "a number"
    if isinstance(value, dict):
        return "a group of fields"
    if isinstance(value, (list, tuple)):
        inner = {value_type(v) for v in value if v not in (None, "")}
        if not inner:
            return "an empty list"
        return f"a list where each item is {inner.pop()}" if len(inner) == 1 else "a list of mixed values"
    text = str(value).strip()
    if _EMAIL.match(text):
        return "an e-mail address"
    if _URL.match(text):
        return "a web address"
    if _DATE.match(text):
        return "a date"
    if _IDENTIFIER.match(text):
        return "a short identifier"
    return "a short phrase" if len(text.split()) <= 6 else "a sentence"


class FieldTriage:
    def __init__(self, decider: Decider | None, cache: Path | str, *, drop_threshold: float = 0.7):
        """`decider=None` reads the cache only: an unknown field is kept. This is the normal runtime mode."""
        self.decider = decider
        self.cache = Path(cache)
        self.drop_threshold = drop_threshold
        self.decisions: dict[str, dict[str, Any]] = self._load()
        self._lock = threading.Lock()
        self._prepared = False

    def keep(self, kind: str, field: str, value: Any) -> bool:
        kind = kind or "entry"
        kind_of_value = value_type(value)
        key = f"{kind} | {field} | {kind_of_value}"
        with self._lock:
            known = self.decisions.get(key)
            if known is not None:
                return bool(known["keep"])
            if self.decider is None:
                return True
            decided = self._decide(f'Field "{field}" of a {kind}: it holds {kind_of_value}.')
            if decided is None:                                   # the model failed: keep, and ask again next time
                return True
            self.decisions[key] = decided
            self._save()
            return bool(decided["keep"])

    def keep_text(self, title: str, text: str) -> bool:
        """Is this long text knowledge, or only an instruction to an assistant? Decided by what it says, once per text.

        The answer is saved under a fingerprint of the text, never the text itself, so the cache file holds no
        business wording. Text the Decider cannot judge is kept (fail open), and a failed call is not saved."""
        key = "text | " + fingerprint(faithful(text))[:16]
        with self._lock:
            known = self.decisions.get(key)
            if known is not None:
                return bool(known["keep"])
            if self.decider is None:
                return True
            decided = self._decide(f'A block titled "{title}" says: "{text[:500]}"', TEXT_INSTRUCTIONS, store_text=False)
            if decided is None:
                return True
            self.decisions[key] = decided
            self._save()
            return bool(decided["keep"])

    # --- internals ---

    def _decide(self, text: str, instructions: str = INSTRUCTIONS, store_text: bool = True) -> dict[str, Any] | None:
        try:
            if not self._prepared and isinstance(self.decider, Preparable):
                self.decider.prepare([SPEC])                      # DecisionLite learns its option set once
            self._prepared = True
            pick = self.decider.pick(text, SPEC.options, allow_other=True, instructions=instructions)
        except Exception:                                         # any model or network error: fail open
            return None
        p_setting = pick.probabilities.get(SETTING.key, 0.0)
        drop = pick.key == SETTING.key and p_setting >= self.drop_threshold
        return {"keep": not drop, "p_setting": round(p_setting, 3), "decided_by": self.decider.model,
                "asked": text if store_text else "(text not stored)"}

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.cache.is_file():
            return {}
        data = json.loads(self.cache.read_text(encoding="utf-8"))
        return dict(data.get("decisions", {}))

    def _save(self) -> None:
        self.cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache.with_suffix(self.cache.suffix + ".tmp")
        tmp.write_text(json.dumps({"format": "ladygraph/field-triage/v1", "decisions": self.decisions},
                                  ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.cache)                               # never leave a half-written file


# ---------- command line: fill the cache once, then review it ----------

def build_decider(name: str) -> Decider:
    from envcheck import require_env
    if name == "clef":
        from decision import SystemOneDecider
        return SystemOneDecider(require_env("CLEF_URL", "the base URL of your Clef endpoint"))
    if name == "vertex":
        from decision import LlmJudgeDecider
        from llm import LlmConfig
        from llm.adk import create_client
        project = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")
        return LlmJudgeDecider(create_client(LlmConfig(backend="gemini", model="gemini-3.8-flash", project=project,
                                                       location="global", temperature=0.0)))
    from decision import DecisionLiteDecider
    model = Path(os.environ.get("EMBEDDING_MODEL_PATH") or Path(__file__).resolve().parents[2] / "embedding_model"
                 / "embeddinggemma-2-text-270m.litertlm")
    if not model.is_file():
        raise SystemExit(f"embedding model not found at {model}; set EMBEDDING_MODEL_PATH to override")
    return DecisionLiteDecider(str(model))


def main(argv: list[str] | None = None) -> None:
    import argparse
    from datetime import datetime

    from core.validity import DEFAULT_TZ
    from sources.factory import load_sources

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scope", required=True)
    parser.add_argument("--decider", choices=["lite", "clef", "vertex"], default="lite")
    args = parser.parse_args(argv)

    decider = build_decider(args.decider)
    now = datetime.now(DEFAULT_TZ)
    for name, source in load_sources(args.config, decider=decider).items():
        triage = getattr(source, "triage", None)
        if triage is None:
            print(f"{name}: no `triage:` in its config, skipped")
            continue
        source.manifest(args.scope, now)                          # reads every entry, so every field kind is decided
        print(f"\n{name}: {len(triage.decisions)} field kinds, saved to {triage.cache}")
        for key, d in sorted(triage.decisions.items()):
            print(f"  {'keep' if d['keep'] else 'DROP'}  p(setting)={d['p_setting']:.2f}  {key}")


if __name__ == "__main__":
    main()
