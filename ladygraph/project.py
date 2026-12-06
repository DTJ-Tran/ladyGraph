"""Where a deployment's files are, as `ladygraph.yaml` names them: the one file to point at, with the ontology and the glossary referenced from it.

    ontology: ontology.yaml          # the types and relations (data, not config)
    glossary: glossary.yaml          # the term list the translator uses (data: it is written by the builder and reviewed by people)

A relative path in the file is relative to the folder of the file, never to the folder the program was started from. That rule holds for these
two keys, for the `sources:` entries, and for the model and checkpoint paths of the `extractor:` section. Both keys are optional; a key that is
set but names a missing file is an error that says which key and where it looked. Paths passed in code win over the file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ladygraph.core.ontology import Ontology


@dataclass(frozen=True)
class ProjectPaths:
    base_dir: Path
    ontology: Path | None = None
    glossary: Path | None = None


def resolve(base_dir: Path, value: str | Path) -> Path:
    """`value` as an absolute path: a relative one is taken from `base_dir`."""
    p = Path(value).expanduser()
    return p if p.is_absolute() else (base_dir / p).resolve()


def project_paths(path: Path | str) -> ProjectPaths:
    config = Path(path).resolve()
    with open(config, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    found: dict[str, Path | None] = {}
    for key in ("ontology", "glossary"):
        value = raw.get(key)
        found[key] = None
        if value:
            target = resolve(config.parent, value)
            if not target.is_file():
                raise FileNotFoundError(f"{config.name}: `{key}: {value}` is not a file (looked for {target})")
            found[key] = target
    return ProjectPaths(config.parent, found["ontology"], found["glossary"])


def load_ontology(path: Path | str) -> Ontology | None:
    """The ontology the file names, in the core format; None when the file has no `ontology:` key."""
    target = project_paths(path).ontology
    return Ontology.load(target) if target else None


def load_glossary(path: Path | str):
    """The translator's Glossary the file names; None when the file has no `glossary:` key."""
    from ladygraph.llm.translate import Glossary
    target = project_paths(path).glossary
    return Glossary.load(target) if target else None
