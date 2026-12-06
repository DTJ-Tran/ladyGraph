"""SqlSource against two in-memory-style SQLite files (portal + chunks)."""
import sqlite3
from datetime import datetime

import pytest

from core.pipeline import classify, plan_update
from core.validity import DEFAULT_TZ
from sources.sql import SqlSource, SqlSourceConfig

NOW = datetime(2025, 6, 1, tzinfo=DEFAULT_TZ)

MANIFEST = """
SELECT d.document_id AS unit, d.domain_id AS scope, v.version_number, v.checksum,
       d.doc_type, d.confidentiality, d.sub_category, d.tags, d.effective_date, d.expiry_date, d.status
FROM documents d JOIN document_versions v ON v.document_id = d.document_id
WHERE d.domain_id = :scope AND d.status = 'active'
"""
DOCUMENT = MANIFEST.replace("d.domain_id = :scope", "d.document_id = :unit").replace(
    "d.document_id AS unit", "d.file_name, d.document_id AS unit")


@pytest.fixture
def db(tmp_path):
    portal, chunks = tmp_path / "portal.db", tmp_path / "chunks.db"
    p = sqlite3.connect(portal)
    p.executescript("""
        CREATE TABLE documents (document_id, domain_id, file_name, doc_type, confidentiality,
                                sub_category, tags, effective_date, expiry_date, status);
        CREATE TABLE document_versions (document_id, version_number, checksum);
        CREATE TABLE document_amendments (document_id, amendment_type, effective_date);
        INSERT INTO documents VALUES
          ('D1','finance','qd211.pdf','Quyết định','internal','Tài chính','chi phí','2025-01-01','2026-12-31','active'),
          ('D2','finance','future.pdf','Quyết định','internal','Tài chính','x','2026-01-01',NULL,'active'),
          ('D3','finance','archived.pdf','Quyết định','internal','Tài chính','x','2025-01-01',NULL,'archived');
        INSERT INTO document_versions VALUES ('D1',2,'abc'),('D2',1,'def'),('D3',1,'ghi');
    """)
    p.commit()
    c = sqlite3.connect(chunks)
    c.executescript("""
        CREATE TABLE rag_chunks (chunk_id, document_id, text, node_path, breadcrumbs);
        INSERT INTO rag_chunks VALUES
          (1,'D1','Điều 5.  Định mức chi phí tiếp khách tối đa ≤ 70%','Điều 5','Chương II > Điều 5'),
          (2,'D1','Điều 6. Chi phí hội nghị','Điều 6','Chương II > Điều 6');
    """)
    c.commit()
    return portal, chunks, p, c


def make_source(db, **overrides) -> SqlSource:
    portal, chunks, *_ = db
    entry = {
        "name": "policies", "kind": "sql", "scheme": "pg", "document_scheme": "pgdoc", "shape": "assemble",
        "connections": {"portal": {"dsn": f"sqlite:///{portal}"}, "chunks": {"dsn": f"sqlite:///{chunks}"}},
        "tables": {"documents": {"connection": "portal", "columns": ["document_id"]}},
        "queries": {
            "manifest": MANIFEST,
            "document": DOCUMENT,
            "passages": {"connection": "chunks",
                         "sql": "SELECT text, node_path, breadcrumbs FROM rag_chunks "
                                "WHERE document_id = :unit ORDER BY node_path"},
            "replacements": "SELECT document_id AS unit, effective_date FROM document_amendments "
                            "WHERE amendment_type = 'replacement'",
        },
        "map": {
            "title": "file_name",
            "metadata": {"topics": "tags", "doc_type": "doc_type"},
            "access_labels": ["confidentiality"],
            "valid_from": "effective_date", "valid_until": "expiry_date",
            "version": {"file": ["version_number", "checksum"],
                        "metadata": ["doc_type", "confidentiality", "sub_category", "tags",
                                     "effective_date", "expiry_date", "status"]},
            "passage": {"text": "text", "anchor": "node_path", "section": "breadcrumbs"},
        },
    }
    entry.update(overrides)
    return SqlSource(SqlSourceConfig.model_validate(entry))


def test_manifest_lists_only_valid_units(db):
    versions = make_source(db).manifest("finance", NOW)
    assert list(versions) == ["D1"]            # D2 not yet effective, D3 archived
    assert versions["D1"].file == "2|abc"


def test_read_builds_document(db):
    doc = make_source(db).read("finance", "D1")
    assert doc.address == "pgdoc://finance/D1"
    assert doc.title == "qd211.pdf" and doc.shape == "assemble"
    assert doc.access_labels == ["internal"]
    assert doc.metadata == {"topics": "chi phí", "doc_type": "Quyết định"}
    assert [p.section for p in doc.passages] == ["Chương II > Điều 5", "Chương II > Điều 6"]
    assert doc.passages[0].address.startswith("pg://finance/D1#")
    assert doc.passages[0].text.startswith("Điều 5.  Định mức")    # as written
    assert doc.valid_from == datetime(2025, 1, 1, tzinfo=DEFAULT_TZ)
    assert doc.valid_until == datetime(2026, 12, 31, tzinfo=DEFAULT_TZ)


def test_manifest_and_read_agree_on_version(db):
    source = make_source(db)
    stored = {"D1": source.read("finance", "D1").version}
    assert plan_update(source.manifest("finance", NOW), stored) == {}


def test_changed_chunk_is_a_passages_change(db):
    source = make_source(db)
    stored = {"D1": source.read("finance", "D1").version}
    *_, chunks = db
    chunks.execute("UPDATE rag_chunks SET text = 'Điều 6. Chi phí hội nghị 5 triệu' WHERE chunk_id = 2")
    chunks.commit()
    new = source.manifest("finance", NOW)["D1"]
    assert classify(stored["D1"], new) == "passages"


def test_changed_metadata_is_a_metadata_change(db):
    source = make_source(db)
    stored = {"D1": source.read("finance", "D1").version}
    _, _, portal, _ = db
    portal.execute("UPDATE documents SET confidentiality = 'public' WHERE document_id = 'D1'")
    portal.commit()
    assert classify(stored["D1"], source.manifest("finance", NOW)["D1"]) == "metadata"


def test_replacement_ends_validity(db):
    _, _, portal, _ = db
    portal.execute("INSERT INTO document_amendments VALUES ('D1', 'replacement', '2025-09-01')")
    portal.commit()
    source = make_source(db)
    assert "D1" in source.manifest("finance", NOW)
    assert "D1" not in source.manifest("finance", datetime(2025, 9, 1, tzinfo=DEFAULT_TZ))
    assert source.read("finance", "D1").valid_until == datetime(2025, 9, 1, tzinfo=DEFAULT_TZ)


def test_next_boundary(db):
    source = make_source(db)
    assert source.next_boundary("finance", NOW) == datetime(2026, 1, 1, tzinfo=DEFAULT_TZ)   # D2 starts


def test_single_passage_source_without_passages_query(db):
    queries = {"manifest": MANIFEST, "document": DOCUMENT}
    source = make_source(db, queries=queries, shape="map",
                         map={"title": "file_name", "version": {"file": ["checksum"]},
                              "passage": {"text": "file_name"}})
    doc = source.read("finance", "D1")
    assert len(doc.passages) == 1 and doc.passages[0].address == "pg://finance/D1"
    manifest = source.manifest("finance", NOW)     # no date columns are mapped, so D2 counts as valid too
    assert manifest["D1"] == doc.version


def test_unknown_connection_is_rejected(db):
    with pytest.raises(ValueError, match="unknown connection"):
        make_source(db, tables={"documents": {"connection": "nope", "columns": []}})


def test_missing_unit_raises(db):
    with pytest.raises(KeyError):
        make_source(db).read("finance", "NOPE")
