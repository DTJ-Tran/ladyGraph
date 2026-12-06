"""Build the extractor a deployment asked for: the `extractor:` section of ladygraph.yaml, and the LADYGRAPH_EXTRACTOR switch."""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path

from ladygraph.core.pipeline import Embedder
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.extractors.config import KINDS, TranslateSettings, ExtractorConfig, NerConfig, TaggerConfig, load_extractor_config
from ladygraph.extractors.llm_okf import LlmOkfExtractor
from ladygraph.extractors.translate_ner import TranslateNerExtractor
from ladygraph.extractors.ner_extractor import NerExtractor
from ladygraph.extractors.prompt import PromptConfig, load_prompt
from ladygraph.llm.base import LlmClient, LlmConfig
from ladygraph.ner.base import SpanTagger

ENV_FLAG = "LADYGRAPH_EXTRACTOR"


def effective_kind(config: ExtractorConfig, env: Mapping[str, str] | None = None) -> str:
    """`extractor.kind`, unless LADYGRAPH_EXTRACTOR is set: then that. An unknown value is an error, not a silent default."""
    value = (os.environ if env is None else env).get(ENV_FLAG, "").strip()
    if not value:
        return config.kind
    if value not in KINDS:
        raise ValueError(f"{ENV_FLAG}={value!r}: expected one of {', '.join(KINDS)}")
    return value


def build_tagger(config: TaggerConfig) -> SpanTagger:
    from ladygraph.ner.litert_gliner import LiteRtGliner
    return LiteRtGliner(config.tflite, tokenizer=config.tokenizer, cache_dir=config.cache_dir, device=config.device,
                        local_files_only=config.local_files_only, encoder_kind=config.encoder_kind)


def build_llm(config: LlmConfig) -> LlmClient:
    if config.backend == "litert":                        # without importing ADK, which a local model does not need
        from ladygraph.llm.litert import LiteRtLlmClient
        return LiteRtLlmClient.from_config(config)
    from ladygraph.llm.adk import create_client
    return create_client(config)


def build_extractor(config: ExtractorConfig | Path | str, *, llm: LlmClient | None = None, embedder: Embedder | None = None,
                    prompt: PromptConfig | None = None, tagger: SpanTagger | None = None, env: Mapping[str, str] | None = None,
                    hints: Callable[[str], str] | None = None, check: Callable[[str, str], list[str]] | None = None,
                    clock: Callable[[], datetime] = lambda: datetime.now(DEFAULT_TZ)) -> LlmOkfExtractor:
    """The extractor for `config` (a config object, or the path of a ladygraph.yaml: its `prompt:` section is read too).
    `llm`, `tagger` and `embedder` passed in win over the config. Every kind places concepts with a model, so one is needed."""
    if not isinstance(config, ExtractorConfig):
        path = Path(config)
        config, prompt = load_extractor_config(path), prompt or load_prompt(path)
    kind = effective_kind(config, env)
    if llm is None:
        if config.llm is None:
            raise ValueError("no model: pass llm=... or set `extractor.llm:` (every kind places concepts with a model)")
        llm = build_llm(config.llm)
    if kind == "llm_okf":
        return LlmOkfExtractor(llm, embedder=embedder, prompt=prompt, clock=clock)
    ner: NerConfig | None = config.ner
    if ner is None:
        raise ValueError(f"{ENV_FLAG}={kind} needs an `extractor.ner:` section with labels")
    if tagger is None:
        if ner.tagger is None:
            raise ValueError("no tagger: pass tagger=... or set `extractor.ner.tagger:`")
        tagger = build_tagger(ner.tagger)
    rel = dict(relations=config.relations, relations_llm=build_llm(config.relations_llm) if config.relations_llm else None)
    if kind == "translate_ner":
        return _translate_kind(config, llm, tagger, ner, embedder, prompt, clock, hints, check, rel)
    return NerExtractor(llm, tagger, ner, embedder=embedder, prompt=prompt, clock=clock, **rel)


def _translate_kind(config, llm, tagger, ner, embedder, prompt, clock, hints, check, rel) -> TranslateNerExtractor:
    """Each optional model of `extractor.translate` is built from its own `LlmConfig`; one that is absent falls back to `extractor.llm`."""
    s = config.translate or TranslateSettings()
    translate, escalation, backquote = (build_llm(c) if c is not None else None for c in (s.translate_llm, s.escalate_llm, s.backquote_llm))
    if s.verify_llm is not None:
        from ladygraph.translation import LlmVerifier, make_check, verifier_check
        t = s.translation
        verifier = LlmVerifier(build_llm(s.verify_llm), source_language=t.source_language, target_language=t.target_language, domain=t.domain)
        check = make_check(extra=[verifier_check(verifier), *([check] if check else [])])
    return TranslateNerExtractor(llm, tagger, ner, s, translate_llm=translate, escalate_llm=escalation, backquote_llm=backquote, hints=hints,
                               check=check, embedder=embedder, prompt=prompt, clock=clock, **rel)
