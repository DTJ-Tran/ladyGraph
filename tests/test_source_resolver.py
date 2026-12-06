"""SourceResolver: confirmed, moved, stale and unconfirmed, with a stub Source that has no database."""
import threading
import time
from datetime import datetime

from core.model import DocVersion, Document, Evidence, Passage
from core.normalize import faithful, fingerprint, passage_fingerprint
from sources.resolver import SourceResolver

TEXT = "Điều 5. Định mức chi phí tiếp khách tối đa là 70% ngân sách đã duyệt."
QUOTE = "Định mức chi phí tiếp khách tối đa là 70%"


def document(unit="D1", texts=(TEXT,)) -> Document:
    passages = [Passage(address=f"pg://finance/{unit}#a{i}", text=t, fingerprint=passage_fingerprint(t), section="")
                for i, t in enumerate(texts)]
    return Document(address=f"pgdoc://finance/{unit}", scope="finance", unit=unit, shape="assemble",
                    version=DocVersion(file="f", metadata="m", passages="p"), title="t", passages=passages)


def evidence(eid="e1", unit="D1", anchor="a0", quote=QUOTE, text=TEXT) -> Evidence:
    start = faithful(text).index(quote)
    return Evidence(id=eid, resource=f"pg://finance/{unit}#{anchor}", passage=passage_fingerprint(text), start=start,
                    length=len(quote), fingerprint=fingerprint(quote), unit=unit)


class StubSource:
    scheme, shape = "pg", "assemble"

    def __init__(self, documents=None, delay=0.0, error=None):
        self.documents, self.delay, self.error = documents or {}, delay, error
        self.reads: list[str] = []

    def read(self, scope, unit):
        self.reads.append(unit)
        time.sleep(self.delay)
        if self.error:
            raise self.error
        if unit not in self.documents:
            raise KeyError(unit)
        return self.documents[unit]

    def manifest(self, scope, now: datetime):
        return {}

    def next_boundary(self, scope, now):
        return None


def resolve(source, items, with_content=True, timeout_s=5.0):
    return SourceResolver(source).resolve_many(items, timeout_s, with_content)


def test_text_that_is_where_it_was_is_confirmed_and_returned_exactly():
    result = resolve(StubSource({"D1": document()}), [evidence()])
    assert result["e1"].status == "confirmed" and result["e1"].content == QUOTE
    assert result["e1"].start == faithful(TEXT).index(QUOTE)


def test_content_is_left_out_unless_asked_for():
    assert resolve(StubSource({"D1": document()}), [evidence()], with_content=False)["e1"].content is None


def test_a_passage_edited_around_the_quote_is_moved_with_its_new_start():
    edited = "Theo Quyết định mới. " + TEXT
    result = resolve(StubSource({"D1": document(texts=(edited,))}), [evidence()])
    assert result["e1"].status == "moved" and result["e1"].content == QUOTE
    assert result["e1"].start == faithful(edited).index(QUOTE) and result["e1"].start != evidence().start


def test_a_quote_that_was_rewritten_is_stale():
    rewritten = "Điều 5. Định mức chi phí tiếp khách tối đa là 80% ngân sách đã duyệt."
    assert resolve(StubSource({"D1": document(texts=(rewritten,))}), [evidence()])["e1"].status == "stale"


def test_a_missing_passage_or_a_missing_document_is_stale():
    gone = resolve(StubSource({"D1": document(texts=("other text",))}), [evidence(anchor="a7")])
    assert gone["e1"].status == "stale"
    assert resolve(StubSource({}), [evidence()])["e1"].status == "stale"          # the Source raises KeyError


def test_a_failing_source_is_unconfirmed_and_never_stale():
    result = resolve(StubSource(error=RuntimeError("database down")), [evidence()])
    assert result["e1"].status == "unconfirmed" and result["e1"].content is None


def test_a_slow_source_times_out_as_unconfirmed_without_blocking_for_long():
    started = time.perf_counter()
    result = SourceResolver(StubSource({"D1": document()}, delay=1.0)).resolve_many([evidence()], 0.1, True)
    assert result["e1"].status == "unconfirmed" and time.perf_counter() - started < 0.8


def test_each_document_is_read_once_however_many_pieces_of_evidence_point_into_it():
    second = "Điều 6. Chi phí hội nghị do Ban Tài chính phê duyệt."
    source = StubSource({"D1": document(texts=(TEXT, second)), "D2": document("D2")})
    items = [evidence("e1"), evidence("e2", anchor="a1", quote="Ban Tài chính phê duyệt", text=second),
             evidence("e3", unit="D2")]
    result = resolve(source, items)
    assert sorted(source.reads) == ["D1", "D2"] and {r.status for r in result.values()} == {"confirmed"}
    assert result["e2"].content == "Ban Tài chính phê duyệt"


def test_no_evidence_means_no_reads_and_the_scheme_is_the_sources():
    source = StubSource()
    assert resolve(source, []) == {} and source.reads == []
    resolver = SourceResolver(source)
    assert resolver.scheme == "pg" and callable(resolver.resolve_many)            # what the Resolver Protocol asks for


def test_the_threads_do_not_leak_between_calls():
    before = threading.active_count()
    for _ in range(5):
        resolve(StubSource({"D1": document()}), [evidence()])
    assert threading.active_count() <= before + 1
