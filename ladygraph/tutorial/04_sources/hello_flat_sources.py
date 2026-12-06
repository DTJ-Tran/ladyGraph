"""Hello world: feed unstructured config and markdown to LadyGraph, without a database.

    PYTHONPATH=. python tutorial/04_sources/hello_flat_sources.py [--unit <unit>]

Each source flattens its input into Documents. The extractor reads those Documents exactly as it reads SQL ones.
Nothing here calls a model.
"""
import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

from ladygraph.core.pipeline import plan_update
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.sources.factory import load_sources

SCOPE = "finance"
parser = argparse.ArgumentParser()
parser.add_argument("--unit", help="print only this unit")
args = parser.parse_args()

now = datetime.now(DEFAULT_TZ)
sources = load_sources(Path(__file__).parent / "flat" / "ladygraph.yaml")

for name, source in sources.items():
    manifest = source.manifest(SCOPE, now)                         # cheap: units and versions only
    plan = plan_update(manifest, {})                               # an empty index, so every unit is new
    print(f"\n== {name}: {len(manifest)} units, shape={source.shape}, plan={dict(Counter(plan.values()))}")
    for unit in manifest:
        if args.unit and unit != args.unit:
            continue
        doc = source.read(SCOPE, unit)                             # the Document the extractor receives
        print(f"\n-- {unit}")
        print(f"   title: {doc.title}   metadata: {doc.metadata}   access: {doc.access_labels}")
        for p in doc.passages:
            print(f"   [{p.address.split('#')[-1]}] ({p.section or '-'})  " + p.text.replace("\n", " | ")[:110])
