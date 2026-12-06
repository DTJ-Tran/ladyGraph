"""A decider backed by the DecisionLite SDK (EmbeddingGemma through the MediaPipe Decision Maker).

How it maps onto the SDK. DecisionLite fixes its questions when it loads a config. So each option set (a `PickSpec`)
becomes one `choice` decision, named by a hash of its content, and 'none of the options' becomes the SDK's
`uncertain` label. The text is English, so every call passes `source_lang="en"` and no translator is loaded.

Cost, measured with the real model: `reload` takes about 0.4 s per decision in the config, because the SDK
prewarms every question again on each reload (100 decisions: 34 s, 200: 80 s). A single decision is about 115 ms
whatever the config size. So:
  * register option sets in batches with `prepare`, once per tree update, and never one by one during a search;
  * a `pick` on an unknown option set registers it first (one reload) unless `auto_prepare=False`, which raises
    `DecisionError` instead. Use that in production so a surprise cannot cost seconds;
  * `score` is not supported: it would need a new question, and so a reload, for every query.

Install the SDK where this runs, for example `pip install -e <utils>/decision_lite`, and note that it needs
`mediapipe` and `litert-lm-api`.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from ladygraph.decision.base import OTHER, DecisionError, Option, Pick, PickSpec

OTHER_DESCRIPTION = "None of the other options fit this text"
DEFAULT_INSTRUCTIONS = "Choose the option that fits the text best."


def spec_name(spec: PickSpec) -> str:
    """The decision name for a spec. It ignores the order of the options, so the same set never reloads twice."""
    content = [spec.instructions, spec.allow_other, sorted((o.key, o.description) for o in spec.options)]
    return "pick_" + hashlib.sha1(json.dumps(content, ensure_ascii=False).encode()).hexdigest()[:16]


def build_config_text(model_path: str, specs: Sequence[PickSpec], *, backend: str = "cpu", workers: int = 1) -> str:
    """A DecisionLite config, as YAML text, with one choice decision per spec and no translator."""
    decisions: dict[str, dict] = {}
    for spec in specs:
        criteria = {o.key: {"description": o.description} for o in sorted(spec.options, key=lambda o: o.key)}
        if spec.allow_other:
            criteria[OTHER] = {"description": OTHER_DESCRIPTION, "uncertain": True}
        decisions[spec_name(spec)] = {"kind": "choice", "instructions": spec.instructions or DEFAULT_INSTRUCTIONS,
                                      "criteria": criteria}
    config = {"schema_version": "1", "models": {"decision": model_path},
              "backends": {"decision": backend, "language_detector": backend},
              "concurrency": {"decision_workers": workers, "serial": workers == 1},
              "decisions": decisions}
    return yaml.safe_dump(config, allow_unicode=True, sort_keys=False)


class DecisionLiteDecider:
    """`Decider` over a DecisionLite SDK instance.

    The SDK lends its model instances from a fixed pool, whichever thread calls (decision_sdk/pool.py). A search
    sends its calls concurrently from asyncio threads, and an earlier SDK that kept one instance per thread loaded
    the model once per thread (about 160 MB and several seconds each) until the process was killed. With the pool
    the model loads once for `workers=1`. Calls then run one at a time, which is no slower on a CPU: eight threads
    sharing one MediaPipe instance gave correct answers but were slower than a serial run. `workers` above 1 creates
    that many instances, each with its own copy of the model in memory, so raise it only after measuring a gain.
    """

    def __init__(self, decision_model: str | Path, *, backend: str = "cpu", workers: int = 1,
                 auto_prepare: bool = True):
        self._model_path = str(decision_model)
        self._backend, self._workers, self.auto_prepare = backend, workers, auto_prepare
        self.model = f"decision-lite/{Path(self._model_path).name}"
        self.reloads = 0                                  # how many times the SDK config was loaded or reloaded
        self._specs: dict[str, PickSpec] = {}
        self._sdk: Any = None
        self._lock = threading.RLock()

    # ---- setup
    def _load(self, config_text: str) -> None:
        """Build the SDK on first use, reload it afterwards."""
        try:
            from decision_sdk import DecisionLite, load_config_from_string
        except ImportError as exc:
            raise DecisionError("decision_sdk is not installed here; install the decision_lite package") from exc
        config = load_config_from_string(config_text)
        if self._sdk is None:
            self._sdk = DecisionLite(config)
        else:
            self._sdk.reload(config)

    def prepare(self, specs: Sequence[PickSpec], *, replace: bool = False) -> None:
        """Register option sets with one reload. With `replace=True` only these sets are kept (prunes old ones)."""
        with self._lock:
            wanted = {spec_name(s): s for s in specs}
            merged = wanted if replace else {**self._specs, **wanted}
            if set(merged) == set(self._specs):
                return                                    # nothing new and nothing pruned: no reload
            text = build_config_text(self._model_path, list(merged.values()),
                                     backend=self._backend, workers=self._workers)
            try:
                self._load(text)
            except DecisionError:
                raise
            except Exception as exc:                      # the SDK raises its own typed errors
                raise DecisionError(f"DecisionLite could not load {len(merged)} option sets: {exc}") from exc
            self._specs = merged
            self.reloads += 1

    def close(self) -> None:
        with self._lock:
            if self._sdk is not None:
                self._sdk.close()
                self._sdk, self._specs = None, {}

    def __enter__(self) -> "DecisionLiteDecider":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- pick
    def pick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
             instructions: str = "") -> Pick:
        spec = PickSpec(tuple(options), allow_other, instructions)       # validates the options
        name = spec_name(spec)
        with self._lock:
            if name not in self._specs:
                if not self.auto_prepare:
                    raise DecisionError("this option set was not prepared and auto_prepare is off")
                self.prepare([spec])
            sdk = self._sdk
        output = sdk.decide(text, decisions=[name], source_lang="en").decisions[name]
        if output.error:
            raise DecisionError(f"DecisionLite failed: {output.error}")
        return self._to_pick(output.result, spec)

    async def apick(self, text: str, options: Sequence[Option], *, allow_other: bool = True,
                    instructions: str = "") -> Pick:
        return await asyncio.to_thread(self.pick, text, options, allow_other=allow_other, instructions=instructions)

    @staticmethod
    def _to_pick(choice, spec: PickSpec) -> Pick:
        expected = {o.key for o in spec.options} | ({OTHER} if spec.allow_other else set())
        if set(choice.probabilities) != expected:
            raise DecisionError(f"DecisionLite returned unexpected labels: {sorted(choice.probabilities)}")
        total = sum(choice.probabilities.values()) or 1.0
        probabilities = {k: v / total for k, v in choice.probabilities.items()}
        key = None if choice.selected_key == OTHER else choice.selected_key
        return Pick(key=key, probabilities=probabilities, confidence=float(choice.confidence))

    # ---- score
    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        raise DecisionError("DecisionLiteDecider cannot score (a new question per query would need a reload "
                            "each time); wrap it in CompositeDecider with a decider that can")

    async def ascore(self, query: str, texts: Sequence[str]) -> list[float]:
        return self.score(query, texts)
