"""HELLO WORLD for the embedders. Read it top to bottom; every step prints what it learned.

    PYTHONPATH=. python tutorial/02_embedding/hello_embedder.py             # LiteRT, on this machine (no network, no key)
    PYTHONPATH=. python tutorial/02_embedding/hello_embedder.py --vertex    # also Vertex AI (calls Google, needs a login)

Run it from the ladyGraph folder, in a Python environment that has the dependencies installed.
The engine caches its compiled model next to this script, in `.cache/` (git-ignored, created for you), so later runs start faster.

WHAT AN EMBEDDER IS
    It turns text into a list of numbers (a VECTOR). Texts with similar meaning get vectors that point the same way,
    so "which passage answers this question?" becomes "which vector is closest to the question's vector?".
    Every embedder in this project has the same two methods, so you can swap one for another:

        embedder.embed(["text", ...], kind="document")   ->  [[0.01, -0.2, ...], ...]   one vector per text, same order
        embedder.embed(["question"],  kind="query")      ->  [[...]]

    kind="document" is for text you STORE (concepts, contexts). kind="query" is for the QUESTION a person types.
    Some models were trained to treat the two differently, and they use `kind` to do so.

    Every vector has length 1 ("unit length"), so closeness is just the dot product: 1.0 is the same meaning,
    near 0 is unrelated.
"""
import os
import sys
from pathlib import Path

from ladygraph.embedding import EmbeddingError, LiteRtEmbedder, VertexEmbedder, VertexEmbeddingConfig, dot
from envcheck import require_env

if "--vertex" in sys.argv:                  # fail fast, before any model loads
    VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")

HERE = Path(__file__).parent
MODEL_FILE = Path(os.environ.get("EMBEDDING_MODEL_PATH") or HERE.resolve().parents[2] / "embedding_model/embeddinggemma-2-text-270m.litertlm")    # EmbeddingGemma 270M; HERE.parents[2] is utils/


def section(title: str) -> None:
    print(f"\n{'=' * 90}\n{title}\n{'=' * 90}")


def show(vector: list[float], n: int = 4) -> str:
    return "[" + ", ".join(f"{x:+.3f}" for x in vector[:n]) + f", ... ] ({len(vector)} numbers)"




# ----------------------------------------------------------------------------------------------- 4. VERTEX
if "--vertex" in sys.argv:
    section("4. VERTEX AI: Google's embedding models, called over the network")
    # The same two methods, so everything in section 2 works unchanged with this embedder. What differs is the setup:
    #   * `project` and `location` pick your Google Cloud project and region. With only those set, it signs in as YOU,
    #     with the login from `gcloud auth application-default login`. (For a service account see docs/INTERFACE.md.)
    #   * Each model is served in particular regions. gemini-embedding-001 worked in us-central1 and not in global;
    #     gemini-embedding-2 the other way round. A 404 "Publisher model ... not found" means the wrong region.
    #   * `dimensions` cuts the vector. Spell it exactly: a misspelt field is an error, not ignored.
    config = VertexEmbeddingConfig(model="gemini-embedding-001", project=VERTEX_PROJECT,
                                   location="us-central1", dimensions=768)
    vertex = VertexEmbedder(config)
    print("vector space  :", vertex.model)
    print("one vector    :", show(vertex.embed(["What a good day!"], kind="document")[0]))
    print("requests sent :", vertex.calls)
    # A Vertex vector and a LiteRT vector are different spaces: never compare them with each other.
else:
    print("\n(add --vertex to also try Vertex AI)")
    # ----------------------------------------------------------------------------------------------- 1. LiteRT
    section("1. LITERT: an embedding model that runs on this machine")
    # LiteRtEmbedder loads a `.litertlm` file with Google's LiteRT-LM engine. There is no server, no key and no cost, and
    # the text never leaves the computer. `cache_dir` keeps the engine's cache files out of the models folder.
    if not MODEL_FILE.is_file():
        print(f"embedding model not found at {MODEL_FILE}; set EMBEDDING_MODEL_PATH to override", file=sys.stderr)
        raise SystemExit(2)
    embedder = LiteRtEmbedder(MODEL_FILE, cache_dir=HERE / ".cache")
    print("vector space  :", embedder.model)           # the NAME of the space: vectors of different spaces must never be compared

    vector = embedder.embed(["Hạn mức chi tiếp khách là bao nhiêu?"])[0]
    print("one vector    :", show(vector))
    print("its length    :", f"{sum(x * x for x in vector) ** 0.5:.3f}   (always 1.000)")

    # ----------------------------------------------------------------------------------------------- 2. SEARCH
    section("2. RANK: which passage answers the question?")
    # This is the whole idea of semantic search in six lines. Embed the passages once (kind="document"), embed the
    # question (kind="query"), and sort the passages by the dot product with the question.
    passages = [
        "Khối Khách hàng Cá nhân được chi tiếp khách tối đa 15 triệu đồng mỗi tháng.",
        "Lái xe được tạm ứng tối đa 5 triệu đồng mỗi lần ở các đơn vị kinh doanh.",
        "Nhân viên được nghỉ phép năm 12 ngày làm việc mỗi năm theo quy định.",
        "Quyết định này thay thế Quyết định số 21/2014/QĐ-CTHĐQT về định mức chi phí.",
    ]
    question = "Hạn mức chi tiếp khách của Khối Khách hàng Cá nhân là bao nhiêu một tháng?"

    passage_vectors = embedder.embed(passages, kind="document")
    question_vector = embedder.embed([question], kind="query")[0]
    print("Q:", question)
    for score, passage in sorted(((dot(question_vector, v), p) for v, p in zip(passage_vectors, passages)), reverse=True):
        print(f"   {score:.3f}  {passage}")
    # The model reads Vietnamese directly (it is multilingual), so nothing needs translating first.

    # ----------------------------------------------------------------------------------------------- 3. OPTIONS
    section("3. OPTIONS you may want")
    # (a) A SHORTER VECTOR. EmbeddingGemma was trained so that the first 512, 256 or 128 numbers still work (the engine
    #     cuts and re-normalizes). Smaller vectors take less space and compare faster, for a small loss in quality.
    #     It is a DIFFERENT SPACE (see the name): do not mix 256-number vectors with 768-number ones.
    small = LiteRtEmbedder(MODEL_FILE, dimensions=256, cache_dir=HERE / ".cache")
    print("256 numbers   :", small.model, "->", show(small.embed(["xin chào"])[0]))
    small.close()

    # (b) BLANK TEXT is not an error. It matches nothing, so it gets a vector of zeros (and the model is not called).
    print("blank text    :", show(embedder.embed(["   "])[0]))

    # (c) ASYNC. Inside async code use `await embedder.aembed(...)`; it gives the same vectors.
    import asyncio  # noqa: E402
    same = asyncio.run(embedder.aembed(["xin chào"])) == embedder.embed(["xin chào"])
    print("async = sync  :", same)

    # (d) ONE ENGINE, MANY CALLS. Loading the model takes a second or two, so create ONE embedder and reuse it.
    #     When you are done, close it (or write `with LiteRtEmbedder(...) as embedder:` and it closes itself).
    embedder.close()

    # (e) WHAT GOES WRONG is an `EmbeddingError`, with a message that says what to fix.
    try:
        LiteRtEmbedder(HERE / "no_such_model.litertlm").embed(["x"])
    except EmbeddingError as error:
        print("missing model :", error)
