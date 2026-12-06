"""The `glossary_builder:` section of ladygraph.yaml: how the term-list builder runs (docs/glossary_builder.example.yaml)."""
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

# Acronyms and runs of capitalized words: the terms a small translator most often gets wrong. A deployment adds its own.
DEFAULT_PATTERNS = [r"\b[A-ZĐ]{2,8}(?:&[A-ZĐ]{2,8})?\b", r"\b[A-ZĐ]\w+(?: [A-ZĐ]\w+)+"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Gateway(_Strict):
    """The model endpoint the agent talks to: an Anthropic-compatible gateway you run yourself (LiteLLM is one). docs/gateway_contract.md."""
    base_url: str = "http://127.0.0.1:4000"
    api_key_env: str | None = None            # the NAME of an environment variable; None: the local default key (a localhost gateway)


class Search(_Strict):
    """Web search for PUBLIC terms. The query is the term only: longer queries are refused in code, so no sentence leaves."""
    provider: Literal["none", "tavily"] = "none"
    api_key_env: str = "TAVILY_SEARCH_API"
    max_words: int = Field(default=4, ge=1, le=8)
    max_chars: int = Field(default=40, ge=5, le=120)


class Candidates(_Strict):
    patterns: list[str] = Field(default_factory=lambda: list(DEFAULT_PATTERNS))
    ignore: list[str] = []                    # a term that matches one of these regexes is not a candidate (stamps, form codes)
    min_count: int = Field(default=2, ge=1)
    max_terms: int = Field(default=90, ge=1)


class Limits(_Strict):
    max_turns: int = Field(default=160, ge=1)
    timeout_s: int = Field(default=3600, ge=1)
    max_document_chars: int = Field(default=120_000, ge=1000)


class GlossaryBuilderConfig(_Strict):
    runner: Literal["claude_code"] = "claude_code"
    engine: str                               # the model alias the gateway serves; thinking off is faster for this job
    gateway: Gateway = Field(default_factory=Gateway)
    source_language: str = "the documents' language"
    target_language: str = "English"
    search: Search = Field(default_factory=Search)
    candidates: Candidates = Field(default_factory=Candidates)
    limits: Limits = Field(default_factory=Limits)
    output: str = "glossary.proposed.yaml"


def load_builder_config(path: Path | str) -> GlossaryBuilderConfig:
    with open(path, encoding="utf-8") as f:
        section = (yaml.safe_load(f) or {}).get("glossary_builder")
    if not section:
        raise ValueError(f"{path} has no `glossary_builder:` section (see docs/glossary_builder.example.yaml)")
    return GlossaryBuilderConfig.model_validate(section)
