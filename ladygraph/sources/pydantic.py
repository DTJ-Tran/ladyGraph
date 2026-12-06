"""Pydantic source: configuration that already lives in code as pydantic models (INTERFACE §7).

The backend keeps its business configuration in one model (for the host project, `DomainBlueprint`). A provider function
returns the model for a scope. The model is dumped to plain data and read with the same `rules` as the JSON source,
so one rule set works whether the config comes from a file or from the model.

    - name: blueprint
      kind: pydantic
      scheme: bp
      provider: host_app.services.settings:load_settings     # module:function, called with the scope
      rules:
        - pointer: /glossary/*
          kind: glossary
          id: term
          title: term

This module is named `pydantic.py` inside the `sources` package. Its `from pydantic import ...` still finds the real
library, as long as nothing puts the `sources/` folder itself on `sys.path` (see `sources/json.py`).
"""
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from ladygraph.core.model import Shape
from ladygraph.decision.base import Decider
from ladygraph.sources.auto import AutoConfig
from ladygraph.sources.flatten import EntryRule, FlatSource
from ladygraph.sources.json import TriageConfig, make_flattener, make_triage


class PydanticSourceConfig(BaseModel):
    kind: Literal["pydantic"] = "pydantic"
    name: str
    scheme: str
    document_scheme: str | None = None
    shape: Shape = "map"
    scope: str | None = None
    provider: str                                 # "package.module:function"; called as function(scope)
    exclude_defaults: bool = False                # True leaves out values equal to their default (often a real setting)
    rules: list[EntryRule] = Field(default_factory=list)
    auto: AutoConfig | None = None                # find the knowledge by shape, with no rules (sources/auto.py)
    triage: TriageConfig | None = None            # see sources/triage.py


def dump(value: Any, *, exclude_defaults: bool = False) -> Any:
    """Plain data from a model, or from dicts and lists that contain models."""
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", exclude_defaults=exclude_defaults)
    if isinstance(value, dict):
        return {k: dump(v, exclude_defaults=exclude_defaults) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [dump(v, exclude_defaults=exclude_defaults) for v in value]
    return value


def import_provider(spec: str) -> Callable[[str], Any]:
    module_name, _, attr = spec.partition(":")
    if not module_name or not attr:
        raise ValueError(f"provider must look like 'package.module:function', got {spec!r}")
    provider = getattr(importlib.import_module(module_name), attr)
    return provider if callable(provider) else (lambda scope: provider)


class PydanticSource(FlatSource):
    def __init__(self, config: PydanticSourceConfig, provider: Callable[[str], Any] | None = None,
                 base_dir: Path | None = None, decider: Decider | None = None):
        self.config = config
        self.triage = make_triage(config.triage, base_dir, decider)
        provider = provider or import_provider(config.provider)
        super().__init__(
            name=config.name, scheme=config.scheme, shape=config.shape, document_scheme=config.document_scheme,
            scope=config.scope, flattener=make_flattener(config, self.triage),
            load=lambda scope: dump(provider(scope), exclude_defaults=config.exclude_defaults),
        )
