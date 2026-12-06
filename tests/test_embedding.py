"""The Embedder contract: helpers, the batch check, and the two test doubles."""
import asyncio
import math
import unicodedata

import pytest

from core.pipeline import Embedder
from embedding import (EmbeddingError, HashEmbedder, TableEmbedder, check_vectors, cosine, dot, norm, normalize)


# --- vector math ---

def test_normalize_gives_unit_length_and_leaves_zero_alone():
    assert norm(normalize([3.0, 4.0])) == pytest.approx(1.0) and normalize([3.0, 4.0]) == pytest.approx([0.6, 0.8])
    assert normalize([0.0, 0.0]) == [0.0, 0.0]


def test_dot_and_cosine():
    assert dot([1, 2, 3], [4, 5, 6]) == 32
    assert cosine([1, 0], [0, 1]) == 0 and cosine([2, 0], [5, 0]) == pytest.approx(1.0)
    assert cosine([0, 0], [1, 1]) == 0.0                                     # a zero vector is similar to nothing
    unit_a, unit_b = normalize([1, 2, 3]), normalize([3, 1, 2])
    assert cosine(unit_a, unit_b) == pytest.approx(dot(unit_a, unit_b))
    with pytest.raises(ValueError, match="differ in length"):
        dot([1, 2], [1, 2, 3])


# --- check_vectors ---

def test_a_good_batch_is_returned_as_lists():
    assert check_vectors([(1.0, 0.0), (0.0, 1.0)], count=2) == [[1.0, 0.0], [0.0, 1.0]]
    assert check_vectors([], count=0) == []
    assert check_vectors([[0.0, 0.0]], count=1) == [[0.0, 0.0]]              # an empty text may embed to zero


@pytest.mark.parametrize("vectors, kwargs, message", [
    ([[1.0, 0.0]], {"count": 2}, "expected 2 vectors"),
    ([[1.0, 0.0], [1.0]], {"count": 2}, "expected 2"),
    ([[1.0, 0.0]], {"count": 1, "dimensions": 3}, "expected 3"),
    ([[float("nan"), 0.0]], {"count": 1}, "NaN"),
    ([[3.0, 4.0]], {"count": 1}, "not unit length"),
])
def test_a_bad_batch_is_an_embedding_error(vectors, kwargs, message):
    with pytest.raises(EmbeddingError, match=message):
        check_vectors(vectors, **kwargs)


# --- HashEmbedder ---

def test_hash_vectors_are_unit_length_and_pass_the_contract_check():
    vectors = HashEmbedder(128).embed(["định mức tiếp khách", "hoàn ứng"])
    assert check_vectors(vectors, count=2, dimensions=128) == vectors
    assert all(norm(v) == pytest.approx(1.0) for v in vectors)


def test_hash_vectors_are_the_same_in_every_instance_and_independent_of_batching():
    a, b = HashEmbedder(64), HashEmbedder(64)
    together = a.embed(["định mức tiếp khách", "hoàn ứng"])
    assert together == b.embed(["định mức tiếp khách", "hoàn ứng"])
    assert together[1] == b.embed(["hoàn ứng"])[0]


def test_texts_that_share_words_are_closer_than_unrelated_texts():
    e = HashEmbedder(256)
    base, related, unrelated = e.embed(["Entertainment spending cap per guest",
                                        "The cap on entertainment spending for each guest",
                                        "Rent for the branch office lease"])
    assert cosine(base, related) > 0.5 > cosine(base, unrelated)
    assert cosine(base, base) == pytest.approx(1.0)


def test_a_blank_text_is_the_zero_vector_and_case_and_unicode_form_do_not_matter():
    e = HashEmbedder(64)
    assert e.embed(["   ", ""]) == [[0.0] * 64, [0.0] * 64]
    assert e.embed(["Tiếp khách"]) == e.embed([unicodedata.normalize("NFD", "TIẾP KHÁCH")])


def test_the_kind_is_recorded_and_does_not_change_a_symmetric_vector():
    e = HashEmbedder(64)
    assert e.embed(["x y"], kind="query") == e.embed(["x y"], kind="document")
    assert [kind for _, kind in e.calls] == ["query", "document"]


def test_the_async_path_gives_the_same_vectors():
    e = HashEmbedder(64)
    assert asyncio.run(e.aembed(["hoàn ứng"], kind="query")) == e.embed(["hoàn ứng"])


def test_hash_embedder_satisfies_the_protocol_and_names_its_space():
    e = HashEmbedder(32)
    assert isinstance(e, Embedder) and e.model == "fake/hash-32" and e.dimensions == 32
    assert HashEmbedder(64).model != e.model                # a different size is a different space


# --- TableEmbedder ---

def test_table_vectors_are_returned_normalized_and_in_order():
    e = TableEmbedder({"a": [3.0, 4.0], "b": [0.0, 2.0]})
    assert e.embed(["b", "a"]) == [[0.0, 1.0], pytest.approx([0.6, 0.8])]
    assert e.dimensions == 2 and isinstance(e, Embedder)
    assert asyncio.run(e.aembed(["a"], kind="query")) == [pytest.approx([0.6, 0.8])]
    assert e.calls[-1] == (["a"], "query")


def test_table_embedder_fails_loudly_on_an_unknown_text():
    with pytest.raises(AssertionError, match="no vector for 'zzz'"):
        TableEmbedder({"a": [1.0, 0.0]}).embed(["a", "zzz"])


def test_normalized_table_vectors_make_cosine_exact():
    e = TableEmbedder({"x": [1.0, 0.0], "y": [math.cos(math.pi / 3), math.sin(math.pi / 3)]})
    x, y = e.embed(["x", "y"])
    assert cosine(x, y) == pytest.approx(0.5)
