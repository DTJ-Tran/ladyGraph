"""The `extractor:` section of ladygraph.yaml: which extractor builds the concepts, and how. This is the feature flag.

    extractor:
      kind: llm_okf        # llm_okf: the model reads the document and lists concepts (the first version, and the default)
                           # ner:     a span tagger (GLiNER on this machine) finds the concepts; a model still places them in the topic tree
      llm: {backend: litert, model: model/gemma-4-E2B-it-gpu.litertlm, device: gpu}     # optional; or pass an LlmClient in code
      ner:                 # for ner and translate_ner
        tagger: {tflite: model/tflite/gliner_gpu.tflite, tokenizer: model/gliner_small-v2.5, device: gpu}
        labels: {organization: Body, "performance indicator": Rule}     # tagger label -> ontology type
        threshold: 0.5
        window_words: 8

The environment variable LADYGRAPH_EXTRACTOR overrides `kind` (`LADYGRAPH_EXTRACTOR=ner`), so a run can be switched without editing the file.
With no `extractor:` section the first version is built, exactly as before. docs/extractor.example.yaml is a full example.
"""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ladygraph.llm.base import LlmConfig
from ladygraph.ner.base import DEFAULT_GLINER_CHECKPOINT
from ladygraph.translation.aligned import AlignedConfig

KINDS = ("llm_okf", "ner", "translate_ner")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaggerConfig(_Strict):
    """A GLiNER model on this machine (`ner.litert_gliner.LiteRtGliner`)."""
    kind: Literal["litert_gliner"] = "litert_gliner"
    tflite: str                                          # the converted model
    tokenizer: str = DEFAULT_GLINER_CHECKPOINT           # a local checkpoint folder, or a Hugging Face name
    device: Literal["cpu", "gpu"] = "gpu"
    cache_dir: str | None = None
    local_files_only: bool = False
    encoder_kind: Literal["auto", "tokenizers", "gliner"] = "auto"


class NerConfig(_Strict):
    tagger: TaggerConfig | None = None                   # or pass a tagger in code
    labels: dict[str, str] = Field(min_length=1)         # tagger label -> ontology type: only these labels are asked for
    threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    window_words: int = Field(default=8, ge=1)           # a converted model takes a few words: text is cut into windows of this many
    overlap_words: int = Field(default=2, ge=0)
    description: str = "{label}: {text}"                 # a tagger cannot say what a term means; this is the description that is embedded

    @model_validator(mode="after")
    def _check(self) -> "NerConfig":
        if self.overlap_words >= self.window_words:
            raise ValueError("overlap_words must be smaller than window_words")
        try:
            self.description.format(label="label", text="text")
        except (KeyError, IndexError, ValueError) as exc:     # a typo in a placeholder should fail here, not in the middle of an update
            raise ValueError(f"description may use only {{label}} and {{text}}: {exc!r}") from exc
        return self


class TranslateSettings(_Strict):
    """For `translate_ner`: the passage is translated, the translation is tagged, and each find is mapped back to a quote in the original."""
    translation: AlignedConfig = Field(default_factory=AlignedConfig)      # the wording: source and target language, domain
    translate_llm: LlmConfig | None = None              # default: `extractor.llm`. A small local model is enough here.
    escalate_llm: LlmConfig | None = None               # a stronger model, tried only for a line whose translation fails the check
    backquote_llm: LlmConfig | None = None              # finds the original words behind a tagged concept; default: `extractor.llm`
    verify_llm: LlmConfig | None = None                 # a checking model (for example a hosted one behind your gateway); see translation/verify.py
    min_chars: int = Field(default=3, ge=1)             # a tagged span shorter than this is dropped
    drop_bare_numbers: bool = True
    ignore: list[str] = []                              # regexes: a tagged span that matches one is dropped (stamps, form words)


class ExtractorConfig(_Strict):
    kind: Literal["llm_okf", "ner", "translate_ner"] = "llm_okf"
    llm: LlmConfig | None = None                         # the model that places concepts (and extracts, for llm_okf)
    ner: NerConfig | None = None
    translate: TranslateSettings | None = None               # translate_ner only; defaults apply when the section is absent
    relations: bool = True                               # ner and translate_ner: one model call per document for the relations a tagger cannot name
    relations_llm: LlmConfig | None = None               # that model; default: `llm`, with the relation logic of llm_okf

    @model_validator(mode="after")
    def _ner_settings_for_ner_kinds(self) -> "ExtractorConfig":
        if self.kind != "llm_okf" and self.ner is None:
            raise ValueError(f"extractor.kind {self.kind!r} needs an `ner:` section with labels")
        return self


def load_extractor_config(path: Path | str) -> ExtractorConfig:
    """The `extractor:` section of a ladygraph.yaml; the first version (llm_okf) when the file has no such section."""
    base = Path(path).resolve().parent
    with open(path, encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("extractor")
    return resolve_paths(ExtractorConfig.model_validate(section or {}), base)


def resolve_paths(config: ExtractorConfig, base: Path) -> ExtractorConfig:
    """Make the file paths of the config absolute, taken from `base` (the folder of ladygraph.yaml), so the program can start from anywhere.
    A tokenizer is a Hugging Face name unless the path exists, and a hosted model's name is not a path, so those are left alone."""
    from ladygraph.project import resolve
    llm, ner = config.llm, config.ner
    def local(c):
        return c.model_copy(update={"model": str(resolve(base, c.model))}) if c is not None and c.backend == "litert" else c
    llm, relations_llm = local(llm), local(config.relations_llm)
    settings = config.translate
    if settings is not None:
        settings = settings.model_copy(update={k: local(getattr(settings, k)) for k in ("translate_llm", "escalate_llm", "backquote_llm", "verify_llm")})
    if ner is not None and ner.tagger is not None:
        tagger = ner.tagger
        update = {"tflite": str(resolve(base, tagger.tflite))}
        if (base / tagger.tokenizer).is_dir() or Path(tagger.tokenizer).is_dir():
            update["tokenizer"] = str(resolve(base, tagger.tokenizer))
        if tagger.cache_dir:
            update["cache_dir"] = str(resolve(base, tagger.cache_dir))
        ner = ner.model_copy(update={"tagger": tagger.model_copy(update=update)})
    return config.model_copy(update={"llm": llm, "ner": ner, "translate": settings, "relations_llm": relations_llm})
