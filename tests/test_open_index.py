"""`open_index`: one call that opens a server address, an index file, or a build folder."""
import pytest

pytest.importorskip("ladybug", reason="ladybug is not installed in this environment")

from stores.index import open_index  # noqa: E402
from stores.ladybug import LadybugStore, StoreError  # noqa: E402
from test_store_contract import SCOPE, contribution, cpt, ev  # noqa: E402


def make_index(path, cid="c1"):
    store = LadybugStore(path)
    store.apply(contribution(cpt(cid, ev("e1"))))
    store.close()
    return path


def test_a_file_is_opened_here_and_read_only_by_default(tmp_path):
    path = make_index(tmp_path / "index.lbdb")
    with open_index(path) as store:
        assert isinstance(store, LadybugStore) and store.read_only and [c.id for c in store.concepts_in(SCOPE)] == ["c1"]
    with open_index(str(path), read_only=False) as store:                 # carry on building a prior index
        store.apply(contribution(cpt("c2", ev("e2", unit="D2")), unit="D2"))       # another document of the same index
        assert {c.id for c in store.concepts_in(SCOPE)} == {"c1", "c2"}


def test_a_build_folder_is_opened_by_the_file_inside_it(tmp_path):
    both = tmp_path / "both"
    both.mkdir()
    make_index(both / "index.db", "old")
    make_index(both / "index.lbdb", "new")
    only_old = tmp_path / "only_old"
    only_old.mkdir()
    make_index(only_old / "index.db", "old")
    with open_index(both) as store:
        assert [c.id for c in store.concepts_in(SCOPE)] == ["new"]        # the current name wins
    with open_index(only_old) as store:
        assert [c.id for c in store.concepts_in(SCOPE)] == ["old"]        # builds made before the rename still open


def test_what_is_not_there_is_a_clear_error(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(StoreError, match="no index file in .*index.lbdb, index.db"):
        open_index(tmp_path / "empty")
    with pytest.raises(StoreError, match="no index file at"):
        open_index(tmp_path / "missing.lbdb")


@pytest.mark.parametrize("address", ["grpc://host:50051", "grpc+tls://host:443", "GRPC://host:50051", "grpc+tcp://127.0.0.1:2"])
def test_an_address_opens_the_store_on_the_server_read_only_unless_asked_otherwise(address, monkeypatch):
    seen = []

    class Fake:
        def __init__(self, uri, **options):
            seen.append({"uri": uri, **options})
    monkeypatch.setattr("stores.ladybug_flight.LadybugFlightStore", Fake)
    open_index(address, headers={"authorization": "x"}, timeout_s=5)
    open_index(address, read_only=False)
    assert seen[0] == {"uri": address, "read_only": True, "headers": {"authorization": "x"}, "tls_root_certs": None, "timeout_s": 5}
    assert seen[1]["read_only"] is False
