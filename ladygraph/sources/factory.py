"""Build Sources from the `sources:` list of ladygraph.yaml."""
import logging
from pathlib import Path

import yaml

from ladygraph.core.pipeline import Source
from ladygraph.decision.base import Decider
from ladygraph.sources.json import JsonSource, JsonSourceConfig
from ladygraph.sources.markdown import MarkdownSource, MarkdownSourceConfig
from ladygraph.sources.pydantic import PydanticSource, PydanticSourceConfig
from ladygraph.sources.sql import SqlSource, SqlSourceConfig

log = logging.getLogger("ladygraph.sources")


def load_sources(path: Path | str, decider: Decider | None = None) -> dict[str, Source]:
    """Name -> Source for every entry that has an adapter. Others are skipped with a warning.

    A relative `path:` in a json or markdown entry is read relative to the folder of this config file.
    `decider` lets a json or pydantic source with a `triage:` section decide new field kinds. Without it, such a source
    only reads the decisions already saved."""
    base_dir = Path(path).resolve().parent
    with open(path, encoding="utf-8") as f:
        entries = (yaml.safe_load(f) or {}).get("sources", [])
    sources: dict[str, Source] = {}
    for entry in entries:
        kind = entry.get("kind")
        if kind == "sql":
            sources[entry["name"]] = SqlSource(SqlSourceConfig.model_validate(entry))
        elif kind == "json":
            sources[entry["name"]] = JsonSource(JsonSourceConfig.model_validate(entry), base_dir, decider)
        elif kind == "markdown":
            sources[entry["name"]] = MarkdownSource(MarkdownSourceConfig.model_validate(entry), base_dir)
        elif kind == "pydantic":
            sources[entry["name"]] = PydanticSource(PydanticSourceConfig.model_validate(entry), None, base_dir, decider)
        else:
            log.warning("skipping source %r: no adapter for kind %r yet", entry.get("name"), kind)
    return sources
