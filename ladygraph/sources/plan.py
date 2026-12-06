"""Show what an update would do, without extracting or writing anything.

    PG_DB_URL=... PYTHONPATH=. python -m sources.plan --config <ladygraph.yaml> --scope finance
"""
import argparse
from collections import Counter
from datetime import datetime

from ladygraph.core.pipeline import plan_update
from ladygraph.core.validity import DEFAULT_TZ
from ladygraph.sources.factory import load_sources


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--scope", action="append", required=True)
    args = parser.parse_args(argv)

    now = datetime.now(DEFAULT_TZ)
    for name, source in load_sources(args.config).items():
        for scope in args.scope:
            plan = plan_update(source.manifest(scope, now), {})       # an empty index: every unit is new
            print(f"{name}/{scope}: {dict(Counter(plan.values()))}  next boundary: {source.next_boundary(scope, now)}")


if __name__ == "__main__":
    main()
