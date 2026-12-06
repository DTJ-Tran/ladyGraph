"""The ADK-backed client, driven by a scripted ADK model (no network)."""
import asyncio

import pytest
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import BaseModel

from llm import FakeLlmClient, LlmConfig, LlmError, LlmOutputError
from llm.adk import AdkLlmClient, build_model


class Answer(BaseModel):
    word: str
    quote: str


def text_response(text: str, thought: str = "", prompt_tokens: int = 10, output_tokens: int = 5) -> LlmResponse:
    parts = [types.Part(text=thought, thought=True)] if thought else []
    parts.append(types.Part(text=text))
    return LlmResponse(
        content=types.Content(role="model", parts=parts),
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt_tokens, candidates_token_count=output_tokens),
    )


class ScriptedLlm(BaseLlm):
    """An ADK model that replays scripted outcomes: an LlmResponse, or an exception to raise."""
    model: str = "scripted"
    script: list = []
    seen: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.seen.append(llm_request)
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        yield step


def client(*script, **config) -> tuple[AdkLlmClient, ScriptedLlm]:
    llm = ScriptedLlm(script=list(script), seen=[])

    async def no_sleep(_):
        pass

    return AdkLlmClient(llm, LlmConfig(model="scripted", **config), sleep=no_sleep), llm


def test_parses_structured_answer_and_counts_tokens():
    c, _ = client(text_response('{"word": "tiếp khách", "quote": "định mức 70%"}'))
    assert c.complete("sys", "doc", Answer) == Answer(word="tiếp khách", quote="định mức 70%")
    assert (c.usage.calls, c.usage.retries, c.usage.repairs) == (1, 0, 0)
    assert (c.usage.prompt_tokens, c.usage.output_tokens) == (10, 5)


def test_request_carries_schema_system_prompt_and_temperature_zero():
    c, llm = client(text_response('{"word": "a", "quote": "b"}'))
    c.complete("be exact", "the document", Answer)
    request = llm.seen[0]
    assert request.config.system_instruction == "be exact"
    assert request.config.temperature == 0.0
    assert request.config.response_mime_type == "application/json"
    assert request.config.response_schema is Answer
    assert request.contents[0].parts[0].text == "the document"


def test_ignores_thought_parts_and_code_fences():
    c, _ = client(text_response('```json\n{"word": "a", "quote": "b"}\n```', thought="thinking..."))
    assert c.complete("s", "p", Answer).word == "a"


def test_transient_failure_is_retried_with_backoff():
    delays = []

    async def record(delay):
        delays.append(delay)

    llm = ScriptedLlm(script=[RuntimeError("503"), RuntimeError("503"),
                              text_response('{"word": "a", "quote": "b"}')], seen=[])
    c = AdkLlmClient(llm, LlmConfig(model="scripted", attempts=3, backoff_s=1.0), sleep=record)
    assert c.complete("s", "p", Answer).word == "a"
    assert delays == [1.0, 2.0]
    assert (c.usage.calls, c.usage.retries) == (3, 2)


def test_gives_up_after_all_attempts():
    c, _ = client(RuntimeError("down"), RuntimeError("down"), attempts=2)
    with pytest.raises(LlmError, match="failed after 2 attempts"):
        c.complete("s", "p", Answer)


class HttpError(Exception):
    def __init__(self, code: int):
        super().__init__(f"HTTP {code}")
        self.code = code


def test_bad_request_is_not_retried():
    c, _ = client(HttpError(400), text_response('{"word": "a", "quote": "b"}'))
    with pytest.raises(LlmError, match="400"):
        c.complete("s", "p", Answer)
    assert c.usage.calls == 1                          # a retry cannot fix a bad key


def test_rate_limit_is_retried():
    c, _ = client(HttpError(429), text_response('{"word": "a", "quote": "b"}'))
    assert c.complete("s", "p", Answer).word == "a"
    assert c.usage.retries == 1


def test_provider_error_in_response_counts_as_failure():
    bad = LlmResponse(error_code="429", error_message="quota")
    c, _ = client(bad, text_response('{"word": "a", "quote": "b"}'))
    assert c.complete("s", "p", Answer).word == "a"
    assert c.usage.retries == 1


def test_schema_mismatch_gets_one_repair_with_the_error_shown():
    c, llm = client(text_response('{"word": "a"}'), text_response('{"word": "a", "quote": "b"}'))
    assert c.complete("s", "p", Answer).quote == "b"
    assert c.usage.repairs == 1
    repair = llm.seen[1].contents
    assert [x.role for x in repair] == ["user", "model", "user"]
    assert "quote" in repair[2].parts[0].text          # the validation error names the missing field


def test_schema_mismatch_after_repair_raises_output_error():
    c, _ = client(text_response("not json"), text_response("still not json"))
    with pytest.raises(LlmOutputError):
        c.complete("s", "p", Answer)
    assert c.usage.repairs == 1                        # one repair request was sent, not two


def test_empty_answer_is_a_failure():
    c, _ = client(LlmResponse(content=types.Content(role="model", parts=[])), attempts=1)
    with pytest.raises(LlmError, match="empty answer"):
        c.complete("s", "p", Answer)


def test_complete_refuses_to_run_inside_an_event_loop():
    c, _ = client(text_response('{"word": "a", "quote": "b"}'))

    async def inside():
        c.complete("s", "p", Answer)

    with pytest.raises(RuntimeError, match="acomplete"):
        asyncio.run(inside())


def test_acomplete_runs_documents_concurrently():
    c, _ = client(*[text_response('{"word": "a", "quote": "b"}') for _ in range(3)])

    async def many():
        return await asyncio.gather(*[c.acomplete("s", f"doc {i}", Answer) for i in range(3)])

    assert len(asyncio.run(many())) == 3
    assert c.usage.calls == 3


def test_build_model_litellm_and_gemini():
    lite = build_model(LlmConfig(backend="litellm", model="claude-gemini-flash",
                                 api_base="http://localhost:4000/v1"))
    assert lite.model == "openai/claude-gemini-flash"
    sglang = build_model(LlmConfig(backend="litellm", model="google/gemma-4-E4B-it",
                                   api_base="https://example.invalid/v1"))
    assert sglang.model == "openai/google/gemma-4-E4B-it"      # a slash in the name must not read as a provider
    gemini = build_model(LlmConfig(backend="gemini", model="gemini-2.5-flash"))
    assert gemini.model == "gemini-2.5-flash"


def test_fake_client_returns_scripted_replies_and_records_requests():
    fake = FakeLlmClient([Answer(word="a", quote="b")])
    assert fake.complete("sys", "prompt", Answer).word == "a"
    assert fake.requests[0]["prompt"] == "prompt"
    with pytest.raises(AssertionError):
        fake.complete("sys", "prompt", Answer)         # no reply left


# --- thinking ---

def request_of(config: LlmConfig):
    c = AdkLlmClient(ScriptedLlm(script=[], seen=[]), config)
    return c._request("s", [types.Content(role="user", parts=[types.Part(text="p")])], Answer)


def test_thinking_default_sends_nothing():
    for backend in ("litellm", "gemini"):
        request = request_of(LlmConfig(backend=backend, model="m"))
        assert request.config.thinking_config is None and request.config.http_options is None


def test_litellm_thinking_travels_in_extra_body():
    on = request_of(LlmConfig(backend="litellm", model="m", thinking="on"))
    off = request_of(LlmConfig(backend="litellm", model="m", thinking="off"))
    assert on.config.http_options.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    assert off.config.http_options.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert on.config.thinking_config is None            # ADK's LiteLlm would ignore it


def test_gemini_thinking_uses_thinking_config():
    off = request_of(LlmConfig(backend="gemini", model="m", thinking="off"))
    on = request_of(LlmConfig(backend="gemini", model="m", thinking="on", thinking_budget=512))
    assert off.config.thinking_config.thinking_budget == 0
    assert on.config.thinking_config.include_thoughts is True
    assert on.config.thinking_config.thinking_budget == 512
    assert on.config.http_options is None


def test_extra_body_is_merged_with_the_thinking_switch():
    request = request_of(LlmConfig(backend="litellm", model="m", thinking="on",
                                   extra_body={"top_k": 20, "chat_template_kwargs": {"x": 1}}))
    assert request.config.http_options.extra_body == {
        "top_k": 20, "chat_template_kwargs": {"x": 1, "enable_thinking": True}}


def test_an_explicit_enable_thinking_in_extra_body_wins():
    request = request_of(LlmConfig(backend="litellm", model="m", thinking="on",
                                   extra_body={"chat_template_kwargs": {"enable_thinking": False}}))
    assert request.config.http_options.extra_body["chat_template_kwargs"]["enable_thinking"] is False


def test_thoughts_are_kept_apart_from_the_answer_and_counted():
    response = text_response('{"word": "a", "quote": "b"}', thought="weighing the options")
    response.usage_metadata.thoughts_token_count = 7
    c, _ = client(response)
    assert c.complete("s", "p", Answer).word == "a"
    assert c.last_thoughts == "weighing the options"
    assert c.usage.thought_tokens == 7


# ------------------------------------------------------------------------------ service-account sign-in (Vertex AI)
#
# A throwaway key made here, so nothing real is used and no request leaves the machine. Building the client reads the
# key but fetches no token; the token is fetched when the first request is sent.

import json  # noqa: E402

from llm.adk import build_genai_client, service_account_credentials  # noqa: E402


def fake_key(project: str | None = "demo-project") -> dict:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    pem = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    key = {"type": "service_account", "client_email": "ladygraph@demo-project.iam.gserviceaccount.com",
           "private_key": pem, "private_key_id": "abc123", "token_uri": "https://oauth2.googleapis.com/token"}
    if project:
        key["project_id"] = project
    return key


def sa_config(**changes) -> LlmConfig:
    return LlmConfig(**{"backend": "gemini", "model": "gemini-2.5-flash", "auth": "service_account", **changes})


def test_a_service_account_key_file_gives_a_vertex_client_signed_in_as_that_account(tmp_path):
    path = tmp_path / "key.json"
    path.write_text(json.dumps(fake_key()))
    client = build_genai_client(sa_config(service_account_file=str(path), location="us-central1"))
    assert client.vertexai is True
    assert client._api_client.project == "demo-project" and client._api_client.location == "us-central1"
    assert client._api_client._credentials.service_account_email == "ladygraph@demo-project.iam.gserviceaccount.com"
    assert "https://www.googleapis.com/auth/cloud-platform" in client._api_client._credentials.scopes


def test_the_key_can_come_from_an_environment_variable_and_the_project_can_be_set(monkeypatch):
    monkeypatch.setenv("LADYGRAPH_SA_JSON", json.dumps(fake_key(project=None)))
    cfg = sa_config(service_account_json_env="LADYGRAPH_SA_JSON", project="other-project")
    assert build_genai_client(cfg)._api_client.project == "other-project"      # the key has no project_id, the config does


def test_build_model_hands_the_client_to_adk_and_the_default_stays_environment_driven(tmp_path):
    path = tmp_path / "key.json"
    path.write_text(json.dumps(fake_key()))
    model = build_model(sa_config(service_account_file=str(path)))
    assert model.model == "gemini-2.5-flash" and model.api_client.vertexai is True
    assert model._api_backend.name == "VERTEX_AI"
    assert build_genai_client(LlmConfig(backend="gemini", model="gemini-2.5-flash")) is None


def test_the_api_key_mode_reads_the_named_variable(monkeypatch):
    monkeypatch.setenv("MY_GEMINI_KEY", "not-a-real-key")
    cfg = LlmConfig(backend="gemini", model="gemini-2.5-flash", auth="api_key", api_key_env="MY_GEMINI_KEY")
    assert build_genai_client(cfg).vertexai is False
    monkeypatch.delenv("MY_GEMINI_KEY")
    with pytest.raises(LlmError, match="MY_GEMINI_KEY"):
        build_genai_client(cfg)


@pytest.mark.parametrize("changes, message", [
    ({"backend": "litellm"}, "needs backend='gemini'"),
    ({}, "exactly one of"),
    ({"service_account_file": "a.json", "service_account_json_env": "X"}, "exactly one of"),
])
def test_a_half_written_service_account_config_is_refused_when_it_is_loaded(changes, message):
    with pytest.raises(ValueError, match=message):
        sa_config(**changes)


@pytest.mark.parametrize("changes, message", [
    ({"service_account_file": "a.json"}, "only with auth='service_account'"),
    ({"auth": "api_key", "api_key_env": "K", "project": "p"}, "an API key .* does not use them"),
    ({"auth": "api_key", "api_key_env": "K", "location": "global"}, "an API key .* does not use them"),
    ({"auth": "api_key"}, "needs api_key_env"),
    ({"backend": "litellm", "auth": "api_key", "api_key_env": "K"}, "backend='gemini' only"),
])
def test_other_modes_refuse_settings_that_belong_to_service_accounts(changes, message):
    with pytest.raises(ValueError, match=message):
        LlmConfig(**{"backend": "gemini", "model": "m", **changes})


def test_errors_name_the_file_or_variable_and_never_show_the_key(tmp_path, monkeypatch):
    with pytest.raises(LlmError, match="not found"):
        service_account_credentials(sa_config(service_account_file=str(tmp_path / "missing.json")))
    monkeypatch.delenv("NO_SUCH_VAR", raising=False)
    with pytest.raises(LlmError, match="NO_SUCH_VAR"):
        service_account_credentials(sa_config(service_account_json_env="NO_SUCH_VAR"))
    secret = fake_key()
    secret.pop("client_email")                                    # a key that cannot be used
    monkeypatch.setenv("BAD_KEY", json.dumps(secret))
    with pytest.raises(LlmError) as info:
        service_account_credentials(sa_config(service_account_json_env="BAD_KEY"))
    assert "BAD_KEY" in str(info.value) and "PRIVATE KEY" not in str(info.value) and secret["private_key"][:40] not in str(info.value)
    (tmp_path / "junk.json").write_text("not json at all")
    with pytest.raises(LlmError, match="not a valid service account key"):
        service_account_credentials(sa_config(service_account_file=str(tmp_path / "junk.json")))


def test_a_config_holds_no_secret_so_printing_it_is_safe(tmp_path, monkeypatch):
    monkeypatch.setenv("LADYGRAPH_SA_JSON", json.dumps(fake_key()))
    text = repr(sa_config(service_account_json_env="LADYGRAPH_SA_JSON"))
    assert "PRIVATE KEY" not in text and "LADYGRAPH_SA_JSON" in text


def test_a_project_in_the_config_wins_over_the_project_in_the_key(monkeypatch):
    """The key's own project is only the default. Billing may sit in another project than the account's home."""
    monkeypatch.setenv("LADYGRAPH_SA_JSON", json.dumps(fake_key(project="home-project")))
    assert build_genai_client(sa_config(service_account_json_env="LADYGRAPH_SA_JSON"))._api_client.project == "home-project"
    assert build_genai_client(sa_config(service_account_json_env="LADYGRAPH_SA_JSON", project="billing-project"))._api_client.project == "billing-project"


# ------------------------------------------------ genai-style `project` and `location`: Vertex AI, default Google login

def test_project_and_location_alone_mean_vertex_ai_with_the_machines_default_login(monkeypatch):
    """Like genai.Client(project=..., location=...). The default login is replaced by a stub, so nothing is read."""
    import google.auth
    from google.oauth2.credentials import Credentials
    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (Credentials(token="t"), "login-project"))
    client = build_genai_client(LlmConfig(backend="gemini", model="m", project="my-project", location="us-central1"))
    assert client.vertexai is True
    assert (client._api_client.project, client._api_client.location) == ("my-project", "us-central1")
    only_project = build_genai_client(LlmConfig(backend="gemini", model="m", project="my-project"))
    assert only_project._api_client.location == "global"                      # the default region


def test_an_api_key_in_the_environment_does_not_break_a_project_and_location(monkeypatch):
    """GOOGLE_API_KEY is often set on a developer machine. An explicit project must still give Vertex AI."""
    import google.auth
    from google.oauth2.credentials import Credentials
    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (Credentials(token="t"), "login-project"))
    monkeypatch.setenv("GOOGLE_API_KEY", "an-api-key-from-the-shell")
    client = build_genai_client(LlmConfig(backend="gemini", model="m", project="my-project", location="global"))
    assert client.vertexai is True and client._api_client.project == "my-project"


def test_a_service_account_without_a_region_uses_global(tmp_path):
    path = tmp_path / "key.json"
    path.write_text(json.dumps(fake_key()))
    assert build_genai_client(sa_config(service_account_file=str(path)))._api_client.location == "global"


# ------------------------------------------- Gemini refuses a schema it finds too complex: bounds on lists of objects

from pydantic import Field  # noqa: E402
from typing import Annotated  # noqa: E402

from llm.adk import relaxed_json_schema  # noqa: E402


class Item(BaseModel):
    word: str


class Many(BaseModel):
    items: Annotated[list[Item], Field(max_length=40)]
    numbers: Annotated[list[int], Field(min_length=2, max_length=2)]


def test_the_bound_on_a_list_of_objects_is_left_out_of_the_schema_that_is_sent_and_other_bounds_stay():
    sent = relaxed_json_schema(Many)
    assert "maxItems" not in sent["properties"]["items"]
    assert (sent["properties"]["numbers"]["minItems"], sent["properties"]["numbers"]["maxItems"]) == (2, 2)
    assert Many.model_json_schema()["properties"]["items"]["maxItems"] == 40          # the class itself is untouched
    assert relaxed_json_schema(Answer) is None                                         # nothing to remove


def test_only_the_gemini_backend_sends_the_relaxed_schema():
    gemini = AdkLlmClient(ScriptedLlm(), LlmConfig(backend="gemini", model="m"))
    litellm = AdkLlmClient(ScriptedLlm(), LlmConfig(backend="litellm", model="m"))
    contents = [types.Content(role="user", parts=[types.Part(text="p")])]
    relaxed = gemini._request("s", contents, Many).config
    assert relaxed.response_schema is None and "maxItems" not in relaxed.response_json_schema["properties"]["items"]
    assert litellm._request("s", contents, Many).config.response_schema is Many        # unchanged
    assert gemini._request("s", contents, Answer).config.response_schema is Answer     # a simple schema: unchanged


def test_the_real_limit_is_still_enforced_on_the_answer_and_goes_through_repair():
    client = AdkLlmClient(ScriptedLlm(script=[
        text_response(json.dumps({"items": [{"word": "x"}] * 41, "numbers": [1, 2]})),          # too many items
        text_response(json.dumps({"items": [{"word": "x"}] * 3, "numbers": [1, 2]}))]),         # the repaired answer
        LlmConfig(backend="gemini", model="m"), sleep=lambda s: asyncio.sleep(0))
    answer = client.complete("s", "p", Many)
    assert len(answer.items) == 3 and client.usage.repairs == 1
