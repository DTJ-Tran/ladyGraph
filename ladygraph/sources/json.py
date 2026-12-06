"""JSON source: business configuration kept in a JSON (or YAML) file, one Document per entry (INTERFACE §7).

Typical input is unstructured config such as a domain blueprint: routing rules, escalation rules, a glossary,
skill routing. `rules` say which entries to ingest and how to read them; `sources/flatten.py` does the flattening.

    - name: blueprint
      kind: json
      scheme: bp
      path: config/{scope}.json            # {scope} is replaced by the scope being indexed; relative to this file
      rules:
        - pointer: /query_route_rules/*
          kind: routing rule
          id: id
          title: label
          render: {markers: dnf}
          metadata: {topics: topic_ids}

`rules` may be left out. Then every top-level member of the file is one entry and all of its fields are read.
This module is named `json.py` inside the `sources` package. Run code as `python -m sources.<module>` from the
ladyGraph folder. Starting a script from inside `sources/` would put that folder first on `sys.path` and hide the
standard `json` module.
"""
import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from ladygraph.core.model import Shape
from ladygraph.decision.base import Decider
from ladygraph.sources.auto import AutoConfig, AutoFlattener
from ladygraph.sources.flatten import EntryFlattener, EntryRule, FlatSource
from ladygraph.sources.triage import FieldTriage


class TriageConfig(BaseModel):
    cache: str                                    # JSON file of saved decisions; relative to the config file
    drop_threshold: float = Field(default=0.7, ge=0, le=1)    # drop a field only when p(setting) is at least this


class JsonSourceConfig(BaseModel):
    kind: Literal["json"] = "json"
    name: str
    scheme: str                                   # passage addresses: <scheme>://<scope>/<unit>#<field>
    document_scheme: str | None = None
    shape: Shape = "map"
    scope: str | None = None                      # serve only this scope; default: any scope
    path: str                                     # a .json, .yaml or .yml file; {scope} is replaced
    rules: list[EntryRule] = Field(default_factory=list)
    auto: AutoConfig | None = None                # find the knowledge in any file with no rules (sources/auto.py); `rules` are then unused
    triage: TriageConfig | None = None          # let a Decider judge which fields are knowledge (sources/triage.py)


def make_triage(config: TriageConfig | None, base_dir: Path | None, decider: Decider | None) -> FieldTriage | None:
    if config is None:
        return None
    cache = Path(config.cache).expanduser()
    cache = cache if cache.is_absolute() or base_dir is None else base_dir / cache
    return FieldTriage(decider, cache, drop_threshold=config.drop_threshold)


def make_flattener(config: "JsonSourceConfig | Any", triage: FieldTriage | None):
    """`auto` reads any file by its shape. `rules` read the entries you name."""
    return AutoFlattener(config.auto, triage) if config.auto is not None else EntryFlattener(config.rules, triage)


def read_structured(path: Path) -> Any:
    """Parse a JSON or YAML file. A missing or malformed file raises, because an empty index would hide the mistake."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() in (".yaml", ".yml"):
        return yaml.safe_load(text)
    return json.loads(text)


def resolve_path(template: str, scope: str, base_dir: Path | None) -> Path:
    path = Path(template.replace("{scope}", scope)).expanduser()
    return path if path.is_absolute() or base_dir is None else base_dir / path


class JsonSource(FlatSource):
    def __init__(self, config: JsonSourceConfig, base_dir: Path | None = None, decider: Decider | None = None):
        self.config = config
        self.triage = make_triage(config.triage, base_dir, decider)     # no decider: saved decisions only
        super().__init__(
            name=config.name, scheme=config.scheme, shape=config.shape, document_scheme=config.document_scheme,
            scope=config.scope, flattener=make_flattener(config, self.triage),
            load=lambda scope: read_structured(resolve_path(config.path, scope, base_dir)),
        )
