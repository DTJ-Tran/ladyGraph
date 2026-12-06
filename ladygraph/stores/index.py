"""One way to open an index: a Ladybug server, an index file, or a whole build folder.

    open_index("grpc://index-host:50051")                       a Ladybug Flight server (read-only, remote)
    open_index("grpc://index-host:50051", read_only=False, headers={"authorization": "Bearer ..."})   the same, to save into
    open_index("tutorial/12_retrieval/.cache/builds/2026...-vertex")   a build folder: its index.lbdb (or the older index.db)
    open_index("path/to/index.lbdb")                            one index file, here in this process
    open_index("path/to/index.lbdb", read_only=False)           the same file, to carry on building it (an update)

Reusing a prior index means pointing at its file. A client cannot read a file: an engine has to. So a file is opened by
the embedded engine here, or served by `ladybug-flight-server --db <file>` and opened by its address. Files are opened
read-only by default: many processes can read one file at once, and the file stays exactly as it was.

If the file was written by a newer Ladybug engine than the one installed here (a storage version this engine cannot
read), opening it fails with a message that says to serve it and use the grpc:// address.
"""
from __future__ import annotations

import re
from pathlib import Path

from ladygraph.stores.reads import StoreError

_ADDRESS = re.compile(r"^grpc(\+tcp|\+tls|\+unix)?://", re.IGNORECASE)
FILE_NAMES = ("index.lbdb", "index.db")             # a build folder holds one of these; `.lbdb` is the current name


def open_index(target: str | Path, *, read_only: bool = True, headers: dict[str, str] | None = None,
               tls_root_certs: bytes | None = None, timeout_s: float = 30.0):
    """The store for `target`: a `grpc://` address, an index file, or a folder that holds one."""
    text = str(target)
    if _ADDRESS.match(text):
        from stores.ladybug_flight import LadybugFlightStore
        return LadybugFlightStore(text, read_only=read_only, headers=headers, tls_root_certs=tls_root_certs, timeout_s=timeout_s)
    path = Path(text).expanduser()
    if path.is_dir():
        found = next((path / name for name in FILE_NAMES if (path / name).is_file()), None)
        if found is None:
            raise StoreError(f"no index file in {path} (looked for {', '.join(FILE_NAMES)})")
        path = found
    if not path.is_file():
        raise StoreError(f"no index file at {path}")
    from stores.ladybug import LadybugStore
    return LadybugStore(path, read_only=read_only)
