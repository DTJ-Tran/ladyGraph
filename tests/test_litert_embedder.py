"""The LiteRT embedder: prompts, batching, blanks, the space name and errors, with a fake engine; then the real model."""
import asyncio
import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest

from core.pipeline import Embedder
from embedding import EmbeddingError, LiteRtEmbedder, cosine, norm
from embedding.litert import DEFAULT_DOCUMENT_PROMPT, DEFAULT_QUERY_PROMPT

MODEL = Path(os.environ.get("EMBEDDING_MODEL_PATH") or Path(__file__).resolve().parents[2] / "embedding_model/embeddinggemma-2-text-270m.litertlm")


class FakeEngine:
    """Records what it was asked to embed and returns unit vectors derived from the text length."""

    def __init__(self, dims=4, fail=None, scale=1.0):
        self.dims, self.fail, self.scale = dims, fail, scale
        self.batches: list[list[str]] = []
        self.closed = False

    def batch(self, texts):
        self.batches.append(list(texts))
        if self.fail:
            raise self.fail
        vectors = []
        for t in texts:
            angle = (len(t) % 7) / 7 * math.pi
            v = [math.cos(angle), math.sin(angle)] + [0.0] * (self.dims - 2)
            vectors.append([x * self.scale for x in v])
        return vectors

    def close(self):
        self.closed = True


def embedder(engine=None, **kwargs):
    engine = engine or FakeEngine()
    return LiteRtEmbedder("/models/embeddinggemma.litertlm", engine_factory=lambda: engine, **kwargs), engine


# --- prompts ---

def test_documents_and_queries_get_the_model_cards_prompts():
    e, engine = embedder()
    e.embed(["định mức tiếp khách"])
    e.embed(["tiếp khách tối đa bao nhiêu?"], kind="query")
    assert engine.batches == [["title: none | text: định mức tiếp khách"],
                              ["task: search result | query: tiếp khách tối đa bao nhiêu?"]]


def test_a_text_with_braces_is_not_treated_as_a_template():
    e, engine = embedder()
    e.embed(["limit {text} and {0}"])
    assert engine.batches[0] == ["title: none | text: limit {text} and {0}"]


def test_prompts_can_be_switched_off_or_changed():
    e, engine = embedder(query_prompt=None, document_prompt=None)
    e.embed(["a"], kind="query"), e.embed(["b"])
    assert engine.batches == [["a"], ["b"]]
    e2, engine2 = embedder(document_prompt="doc: {text}")
    e2.embed(["x"])
    assert engine2.batches == [["doc: x"]]
    with pytest.raises(ValueError, match="{text}"):
        embedder(query_prompt="no placeholder")


# --- the name of the vector space ---

def test_the_space_name_changes_with_the_file_size_and_prompts():
    default, _ = embedder()
    assert default.model == "litert/embeddinggemma"
    assert embedder(dimensions=256)[0].model == "litert/embeddinggemma@256"
    assert embedder(query_prompt=None, document_prompt=None)[0].model == "litert/embeddinggemma+raw"
    custom = embedder(document_prompt="doc: {text}")[0].model
    assert custom.startswith("litert/embeddinggemma+prompts-") and custom != default.model
    assert (DEFAULT_QUERY_PROMPT, DEFAULT_DOCUMENT_PROMPT) == ("task: search result | query: {text}", "title: none | text: {text}")


def test_the_model_name_does_not_change_when_the_size_is_learned():
    e, _ = embedder()
    before = e.model
    assert e.dimensions is None
    e.embed(["x"])
    assert e.dimensions == 4 and e.model == before


# --- batching, order, blanks ---

def test_texts_are_sent_in_batches_and_come_back_in_order():
    e, engine = embedder(batch_size=2)
    vectors = e.embed(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(b) for b in engine.batches] == [2, 2, 1]
    assert len(vectors) == 5 and vectors == e.embed(["a", "bb", "ccc", "dddd", "eeeee"])      # same text, same vector


def test_blank_texts_are_the_zero_vector_and_are_not_sent_to_the_engine():
    e, engine = embedder()
    vectors = e.embed(["", "ok", "   ", "fine"])
    assert vectors[0] == vectors[2] == [0.0] * 4 and norm(vectors[1]) == pytest.approx(1.0)
    assert [len(b) for b in engine.batches] == [2]


def test_an_all_blank_batch_still_learns_the_size_with_one_probe():
    e, engine = embedder()
    assert e.embed(["", " "]) == [[0.0] * 4, [0.0] * 4] and e.dimensions == 4 and len(engine.batches) == 1


def test_no_texts_means_no_engine():
    created = []
    e = LiteRtEmbedder("/m.litertlm", engine_factory=lambda: created.append(1) or FakeEngine())
    assert e.embed([]) == [] and created == []


def test_the_engine_is_created_once_and_closed_on_request():
    created = []
    engine = FakeEngine()
    e = LiteRtEmbedder("/m.litertlm", engine_factory=lambda: created.append(1) or engine)
    e.embed(["a"]), e.embed(["b"])
    assert len(created) == 1
    e.close()
    assert engine.closed
    e.embed(["c"])
    assert len(created) == 2


# --- errors ---

def test_an_engine_failure_becomes_an_embedding_error():
    e, _ = embedder(FakeEngine(fail=RuntimeError("INVALID_ARGUMENT: input too long")))
    with pytest.raises(EmbeddingError, match="LiteRT embedding failed.*too long"):
        e.embed(["x"])


def test_vectors_that_break_the_contract_are_rejected():
    with pytest.raises(EmbeddingError, match="not unit length"):
        embedder(FakeEngine(scale=3.0))[0].embed(["x"])
    wrong_size, _ = embedder(FakeEngine(dims=4), dimensions=8)
    with pytest.raises(EmbeddingError, match="expected 8"):
        wrong_size.embed(["x"])


def test_a_missing_litert_package_is_reported_clearly(monkeypatch):
    monkeypatch.setitem(sys.modules, "litert_lm", None)                 # makes `import litert_lm` raise ImportError
    with pytest.raises(EmbeddingError, match="litert_lm is not installed"):
        LiteRtEmbedder("/m.litertlm").embed(["x"])


def test_the_async_path_and_the_protocol():
    e, _ = embedder()
    assert asyncio.run(e.aembed(["a", "bb"], kind="query")) == e.embed(["a", "bb"], kind="query")
    assert isinstance(e, Embedder)


# --- the real model ---

live = pytest.mark.skipif(importlib.util.find_spec("litert_lm") is None or not MODEL.is_file(),
                          reason="needs litert_lm and the EmbeddingGemma file")


@live
def test_the_real_model_gives_768_unit_vectors_and_reads_vietnamese(tmp_path):
    with LiteRtEmbedder(MODEL, cache_dir=tmp_path) as e:
        vectors = e.embed(["Định mức chi tiếp khách tối đa 2 triệu đồng/người.", "Tạm ứng và hoàn ứng", ""])
        assert e.dimensions == 768 and [len(v) for v in vectors] == [768] * 3
        assert norm(vectors[0]) == pytest.approx(1.0, abs=1e-3) and vectors[2] == [0.0] * 768
        contexts = e.embed(["Quy định và định mức chi tiếp khách, tiếp đối tác", "Tạm ứng, hạn mức tạm ứng và hoàn ứng"])
        assert cosine(vectors[0], contexts[0]) > cosine(vectors[0], contexts[1])        # no translation needed


@live
def test_the_real_model_ranks_the_answer_first_for_a_query(tmp_path):
    with LiteRtEmbedder(MODEL, cache_dir=tmp_path) as e:
        query = e.embed(["How much can we spend on entertaining clients?"], kind="query")[0]
        texts = ["The company logo must be printed in blue.", "Entertainment spending is capped at 2 million dong per guest.",
                 "The lodging allowance does not include VAT."]
        scores = [cosine(query, v) for v in e.embed(texts)]
        assert scores.index(max(scores)) == 1 and min(scores) == scores[0]


@live
def test_the_real_model_can_cut_the_size_and_truncates_long_input(tmp_path):
    with LiteRtEmbedder(MODEL, cache_dir=tmp_path, dimensions=256) as e:
        short, long = e.embed(["định mức tiếp khách", "định mức tiếp khách " * 400])
        assert len(short) == len(long) == 256 and norm(long) == pytest.approx(1.0, abs=1e-3)
        assert e.model == "litert/embeddinggemma-2-text-270m@256"


def test_the_cache_folder_is_created_when_it_does_not_exist(tmp_path, monkeypatch):
    """The real engine refuses a cache folder that is missing; the adapter makes it."""
    import sys
    import types
    seen = {}

    class FakeEngine:
        def __init__(self, path, backend=None, cache_dir=None):
            seen["cache_exists"] = Path(cache_dir).is_dir()

    fake = types.SimpleNamespace(
        Backend=types.SimpleNamespace(CPU=lambda: "cpu", GPU=lambda: "gpu", NPU=lambda: "npu"),
        EmbeddingEngine=FakeEngine, EmbeddingOptions=lambda **kw: kw,
        InputOverflowStrategy=types.SimpleNamespace(TRUNCATE="truncate"))
    monkeypatch.setitem(sys.modules, "litert_lm", fake)
    model = tmp_path / "m.litertlm"
    model.write_bytes(b"x")
    from embedding.litert import _LiteRtEngine
    _LiteRtEngine(str(model), "cpu", str(tmp_path / "deep" / "cache"), None)
    assert seen == {"cache_exists": True}
