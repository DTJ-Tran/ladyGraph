"""The Vertex AI embedder, driven by a fake Google client (no network, no key)."""
import asyncio
import json
import math
from types import SimpleNamespace

import pytest

pytest.importorskip("google.genai")

from core.pipeline import Embedder  # noqa: E402
from embedding import EmbeddingError, VertexEmbedder, VertexEmbeddingConfig, norm  # noqa: E402


class ServerError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


class FakeGoogle:
    """Stands in for `genai.Client`. `answer(texts)` makes the vectors; `script` holds errors to raise first."""
    def __init__(self, answer=None, script=None, aggregate=False):
        self.requests, self.script, self.aggregate = [], list(script or []), aggregate
        self.answer = answer or (lambda text: [3.0, 4.0, float(len(text)) % 5])        # deliberately not unit length
        self.models = self

    def embed_content(self, *, model, contents, config):
        texts = ["".join(p.text for p in c.parts) for c in contents]
        self.requests.append({"model": model, "texts": texts, "task": config.task_type,
                              "dims": config.output_dimensionality, "truncate": config.auto_truncate})
        if self.script:
            step = self.script.pop(0)
            if isinstance(step, Exception):
                raise step
        if self.aggregate:                                  # what gemini-embedding-2 does with a list of strings
            return SimpleNamespace(embeddings=[SimpleNamespace(values=self.answer(" ".join(texts)))])
        return SimpleNamespace(embeddings=[SimpleNamespace(values=self.answer(t)) for t in texts])


def make(model="text-multilingual-embedding-002", fake=None, sleep=lambda s: None, **changes):
    fake = fake or FakeGoogle()
    return VertexEmbedder(VertexEmbeddingConfig(model=model, **changes), client=fake, sleep=sleep), fake


def test_it_is_an_embedder_and_gives_one_unit_vector_per_text_in_order():
    embedder, fake = make()
    assert isinstance(embedder, Embedder)
    vectors = embedder.embed(["a", "bb", "ccc", "dddd", "eeeee", "ffffff", "g"])
    assert len(vectors) == 7 and all(abs(norm(v) - 1.0) < 1e-6 for v in vectors)      # the fake returns length 5 or more
    assert vectors[0] == pytest.approx([0.6, 0.8, 1 / 5]) or abs(norm(vectors[0]) - 1) < 1e-6
    assert [t for r in fake.requests for t in r["texts"]] == ["a", "bb", "ccc", "dddd", "eeeee", "ffffff", "g"]
    assert embedder.embed([]) == []


def test_vectors_that_the_model_returns_unnormalized_are_scaled_to_length_one():
    """gemini-embedding-001 at 768 values returned length 0.59 on Vertex AI."""
    embedder, _ = make(fake=FakeGoogle(answer=lambda t: [0.3, 0.4]))
    assert embedder.embed(["x"]) == [pytest.approx([0.6, 0.8])]


def test_each_text_is_its_own_input_so_a_model_that_merges_a_list_cannot_misalign_results():
    """Sending plain strings to gemini-embedding-2 gave one vector for two texts; one Content per text is safe, and a
    wrong count is refused instead of being matched to the wrong texts."""
    embedder, fake = make(model="gemini-embedding-2", batch_size=2)
    assert len(embedder.embed(["one", "two"])) == 2 and fake.requests[0]["texts"] == ["one", "two"]
    merging, _ = make(fake=FakeGoogle(aggregate=True), batch_size=2)
    with pytest.raises(EmbeddingError, match="expected 2 vectors, got 1"):
        merging.embed(["one", "two"])


def test_batch_size_defaults_by_model_and_can_be_set():
    assert VertexEmbeddingConfig(model="gemini-embedding-001").effective_batch_size == 1     # Google: one text per request
    assert VertexEmbeddingConfig(model="text-embedding-005").effective_batch_size == 5
    assert VertexEmbeddingConfig(model="gemini-embedding-001", batch_size=1).effective_batch_size == 1
    one, fake = make(model="gemini-embedding-001")
    one.embed(["a", "b", "c"])
    assert [len(r["texts"]) for r in fake.requests] == [1, 1, 1]
    five, fake = make()
    five.embed([str(i) for i in range(12)])
    assert [len(r["texts"]) for r in fake.requests] == [5, 5, 2]


def test_a_query_and_a_document_use_different_task_types_and_none_sends_no_task():
    embedder, fake = make()
    embedder.embed(["q"], kind="query")
    embedder.embed(["d"])
    assert [r["task"] for r in fake.requests] == ["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]
    raw, fake = make(query_task=None, document_task=None)
    raw.embed(["q"], kind="query")
    assert fake.requests[0]["task"] is None and raw.model.endswith("+raw")
    assert make(document_task="SEMANTIC_SIMILARITY")[0].model.split("+")[1].startswith("tasks-")


def test_the_model_name_says_which_vector_space_this_is():
    assert make("gemini-embedding-001")[0].model == "vertex/gemini-embedding-001"
    assert make("gemini-embedding-001", dimensions=768)[0].model == "vertex/gemini-embedding-001@768"


def test_dimensions_are_sent_when_set_and_learned_when_not():
    sized, fake = make(dimensions=2, fake=FakeGoogle(answer=lambda t: [1.0, 0.0]))
    sized.embed(["x"])
    assert fake.requests[0]["dims"] == 2 and sized.dimensions == 2
    free, fake = make()
    assert free.dimensions is None
    free.embed(["x"])
    assert fake.requests[0]["dims"] is None and free.dimensions == 3
    wrong, _ = make(dimensions=4)                                     # the model answered 3 values, 4 were asked for
    with pytest.raises(EmbeddingError, match="has 3 values, expected 4"):
        wrong.embed(["x"])


def test_blank_texts_are_not_sent_and_get_the_zero_vector():
    embedder, fake = make()
    vectors = embedder.embed(["a", "", "  ", "b"])
    assert [r["texts"] for r in fake.requests] == [["a", "b"]]
    assert vectors[1] == vectors[2] == [0.0, 0.0, 0.0] and norm(vectors[0]) == pytest.approx(1)
    blank_only, fake = make()                                          # the size is unknown: one probe request learns it
    assert blank_only.embed(["", " "]) == [[0.0] * 3, [0.0] * 3] and len(fake.requests) == 1
    sized, fake = make(dimensions=3)
    assert sized.embed([""]) == [[0.0] * 3] and fake.requests == []


def test_a_transient_failure_is_retried_with_doubling_waits_and_then_succeeds():
    waits = []
    embedder, fake = make(fake=FakeGoogle(script=[ServerError(429), ServerError(503)]), sleep=waits.append)
    assert len(embedder.embed(["x"])) == 1
    assert waits == [1.0, 2.0] and (embedder.calls, embedder.retries) == (3, 2)


def test_a_request_error_is_not_retried():
    embedder, fake = make(fake=FakeGoogle(script=[ServerError(404)]))
    with pytest.raises(EmbeddingError, match="404"):
        embedder.embed(["x"])
    assert embedder.calls == 1 and embedder.retries == 0


def test_when_every_attempt_fails_it_says_so():
    embedder, _ = make(fake=FakeGoogle(script=[ServerError(500)] * 3))
    with pytest.raises(EmbeddingError, match="failed after 3 attempts"):
        embedder.embed(["x"])


def test_a_bad_answer_is_refused_at_the_boundary():
    nan, _ = make(fake=FakeGoogle(answer=lambda t: [math.nan, 1.0]))
    with pytest.raises(EmbeddingError, match="NaN"):
        nan.embed(["x"])


def test_the_async_call_gives_the_same_vectors():
    embedder, _ = make()
    assert asyncio.run(embedder.aembed(["a", "bb"], kind="query")) == embedder.embed(["a", "bb"], kind="query")


def test_truncation_can_be_turned_off_so_a_too_long_text_fails_instead_of_being_cut():
    embedder, fake = make(auto_truncate=False)
    embedder.embed(["x"])
    assert fake.requests[0]["truncate"] is False
    default, fake = make()
    default.embed(["x"])
    assert fake.requests[0]["truncate"] is None                       # not sent: the service default (cut) applies


@pytest.mark.parametrize("changes", [{"dimensions": 0}, {"batch_size": 0}, {"attempts": 0}])
def test_a_config_with_a_size_below_one_is_refused(changes):
    with pytest.raises(ValueError):
        VertexEmbeddingConfig(model="m", **changes)


# ------------------------------------------------------------------------------------------------- signing in

def fake_key() -> dict:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    return {"type": "service_account", "client_email": "x@demo-project.iam.gserviceaccount.com", "private_key": pem,
            "private_key_id": "k", "token_uri": "https://oauth2.googleapis.com/token", "project_id": "demo-project"}


def test_the_same_sign_in_rules_apply_as_for_the_llm_client():
    with pytest.raises(ValueError, match="exactly one of"):
        VertexEmbeddingConfig(model="m", auth="service_account")
    with pytest.raises(ValueError, match="only with auth='service_account'"):
        VertexEmbeddingConfig(model="m", service_account_file="k.json")
    with pytest.raises(ValueError, match="needs api_key_env"):
        VertexEmbeddingConfig(model="m", auth="api_key")


def test_a_service_account_key_gives_a_vertex_client_and_an_error_names_what_is_wrong(tmp_path, monkeypatch):
    path = tmp_path / "key.json"
    path.write_text(json.dumps(fake_key()))
    embedder = VertexEmbedder(VertexEmbeddingConfig(model="m", auth="service_account", service_account_file=str(path),
                                                    location="us-central1"))
    client = embedder._get_client()
    assert client.vertexai is True and client._api_client.location == "us-central1"
    missing = VertexEmbedder(VertexEmbeddingConfig(model="m", auth="service_account", service_account_file=str(tmp_path / "no.json")))
    with pytest.raises(EmbeddingError, match="not found"):
        missing.embed(["x"])
    monkeypatch.delenv("NO_SUCH_VAR", raising=False)
    with pytest.raises(EmbeddingError, match="NO_SUCH_VAR"):
        VertexEmbedder(VertexEmbeddingConfig(model="m", auth="api_key", api_key_env="NO_SUCH_VAR")).embed(["x"])


def test_project_and_location_alone_use_vertex_ai_with_the_default_login(monkeypatch):
    import google.auth
    from google.oauth2.credentials import Credentials
    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (Credentials(token="t"), "login-project"))
    client = VertexEmbedder(VertexEmbeddingConfig(model="m", project="my-project", location="global"))._get_client()
    assert client.vertexai is True and client._api_client.project == "my-project"


def test_a_misspelt_field_is_an_error_and_not_silently_dropped():
    """`dimension=768` used to be ignored, so the vectors came back at the model's full size without a word."""
    with pytest.raises(ValueError, match="dimension"):
        VertexEmbeddingConfig(model="m", dimension=768)
    from llm import LlmConfig
    with pytest.raises(ValueError, match="temprature"):
        LlmConfig(backend="gemini", model="m", temprature=0.0)
