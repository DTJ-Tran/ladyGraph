"""Read a required setting from the environment, or stop with a one-line message before any network call."""
import os
import sys


def require_env(name: str, hint: str, *, fallback: str | None = None) -> str:
    """Return the variable `name` (or the variable `fallback`). If neither is set, print how to set it and exit 2."""
    value = os.environ.get(name) or (os.environ.get(fallback) if fallback else None)
    if not value:
        print(f"Set {name} to {hint} (see .env.example and the README)", file=sys.stderr)
        raise SystemExit(2)
    return value.rstrip("/") if name.endswith("_URL") and not value.startswith("postgres") else value


def skip_unless_env(name: str, hint: str, *, fallback: str | None = None) -> str:
    """Same as require_env for tests: skip the test instead of exiting."""
    import pytest
    value = os.environ.get(name) or (os.environ.get(fallback) if fallback else None)
    if not value:
        pytest.skip(f"Set {name} to {hint}")
    return value.rstrip("/") if name.endswith("_URL") else value
