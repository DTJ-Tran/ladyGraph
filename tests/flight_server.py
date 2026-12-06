"""Start a real `ladybug-flight-server` for a test. Used by tests/test_ladybug_flight.py and by the store contract tests.

The binary is found through `LADYBUG_FLIGHT_SERVER`, then the PATH, then the release build in the sibling
`ladybug-adbc-rs` folder (utils/ladybug-adbc-rs/target/release). It must be built on the same Ladybug engine version as the installed `ladybug`
package, or it cannot open the files the tests write (a storage-version mismatch): then the test is skipped, with the
engine's own message. Writing needs our build, which has the `transaction` action (ladygraph.rs); `start_server(...,
needs_transaction=True)` skips when the binary is the stock one.
"""
from __future__ import annotations

import os
import shutil
import socket
import subprocess
import time
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")
import pyarrow.flight as flight  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def find_server() -> str | None:
    candidates = [os.environ.get("LADYBUG_FLIGHT_SERVER"), shutil.which("ladybug-flight-server"),
                  str(ROOT.parent / "ladybug-adbc-rs/target/release/ladybug-flight-server")]
    return next((c for c in candidates if c and os.path.isfile(c) and os.access(c, os.X_OK)), None)


SERVER = find_server()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def actions(uri: str, headers: dict[str, str] | None = None) -> list[str]:
    options = flight.FlightCallOptions(headers=[(k.lower().encode(), v.encode()) for k, v in (headers or {}).items()])
    return [a.type for a in flight.FlightClient(uri).list_actions(options)]


def start_server(database: Path, *args: str, needs_transaction: bool = False, headers: dict[str, str] | None = None):
    """Start the server on `database`; returns (process, uri). Skips the test when the binary is missing, was built on
    another engine version than the installed package, or (when `needs_transaction`) lacks the `transaction` action.
    `args` are extra command-line options, for example `--write-token`, `T`. `headers` are used only to probe."""
    if SERVER is None:
        pytest.skip("ladybug-flight-server not found (set LADYBUG_FLIGHT_SERVER)")
    port = free_port()
    process = subprocess.Popen([SERVER, "--db", str(database), "--port", str(port), "--no-demo", *args],
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    uri = f"grpc://127.0.0.1:{port}"
    for _ in range(150):
        if process.poll() is not None:
            reason = (process.stderr.read() or "").strip().splitlines()
            message = next((line for line in reason if "version" in line), reason[0] if reason else "no message")
            if "unexpected argument" in message:
                pytest.skip(f"this ladybug-flight-server is the stock build and does not know our options ({message}): "
                            "build it from ladybug-adbc-rs with ladygraph.rs")
            if "different version" in message:
                pytest.skip(f"the server binary and the installed ladybug package are different engine versions: {message}")
            pytest.fail(f"the server stopped at start: {message}")
        try:
            have = actions(uri, headers)
            break
        except flight.FlightUnavailableError:
            time.sleep(0.1)
    else:
        process.terminate()
        pytest.fail("the server did not start")
    if needs_transaction and "transaction" not in have:
        stop_server(process)
        pytest.skip("this ladybug-flight-server has no `transaction` action: build it from ladybug-adbc-rs with ladygraph.rs")
    return process, uri


def stop_server(process) -> None:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
