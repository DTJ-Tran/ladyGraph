"""The interface the extractor depends on, and the types around it.

Nothing here imports ADK, so `core/` and the extractor can depend on this file alone.
"""
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, ConfigDict, model_validator

T = TypeVar("T", bound=BaseModel)


class LlmError(Exception):
    """The call failed (network, quota, timeout, empty answer) after every retry."""


class LlmOutputError(LlmError):
    """The model answered, but not in the requested schema, even after repair attempts."""


@dataclass
class LlmUsage:
    calls: int = 0              # requests sent, retries included
    retries: int = 0            # extra requests after a transient failure
    repairs: int = 0            # extra requests after an answer that failed the schema
    prompt_tokens: int = 0
    output_tokens: int = 0
    thought_tokens: int = 0     # tokens the model spent thinking, when the backend reports them


class GoogleAuthFields(BaseModel):
    """How a Google client signs in. Shared by the LLM client (`LlmConfig`) and the embedder (`VertexEmbeddingConfig`).

    Who the client signs in as. Secrets never go in a config: only a file path, or the NAME of an environment
    variable. (A config is printed, logged and committed; a key must not travel with it.)
      "environment"     the google-genai library decides, as it does for `genai.Client(...)`. With `project` or
                        `location` set it uses Vertex AI and the machine's default Google login (gcloud
                        application-default credentials, or GOOGLE_APPLICATION_CREDENTIALS). With neither it
                        reads GOOGLE_API_KEY and GOOGLE_GENAI_USE_VERTEXAI. This is the default.
      "api_key"         a Gemini Developer API key, read from the variable named in `api_key_env`
      "service_account" Vertex AI, signed in as a Google service account. Give the key as a file
                        (`service_account_file`) or as JSON text in an environment variable
                        (`service_account_json_env`, for CI secrets). Not both.
    """
    model_config = ConfigDict(extra="forbid")       # a misspelt field (`dimension=`) is an error, not silently ignored

    api_key_env: str | None = None          # name of the environment variable that holds the key
    auth: Literal["environment", "api_key", "service_account"] = "environment"
    service_account_file: str | None = None         # path to the service-account key (JSON); "~" is expanded
    service_account_json_env: str | None = None     # name of the variable that holds the key's JSON text
    project: str | None = None                      # Google Cloud project (Vertex AI); with a key, default: its project_id
    location: str | None = None                     # Vertex AI region, e.g. "us-central1" or "global" (service account: "global")


def check_google_auth(c: GoogleAuthFields) -> None:
    """Refuse a half-written sign-in at load time, not at the first request minutes later."""
    sources = [x for x in (c.service_account_file, c.service_account_json_env) if x]
    if c.auth == "service_account":
        if len(sources) != 1:
            raise ValueError("auth='service_account' needs exactly one of service_account_file or "
                             "service_account_json_env")
    elif sources:
        raise ValueError("service_account_file and service_account_json_env are used only with auth='service_account'")
    if c.auth == "api_key":
        if not c.api_key_env:
            raise ValueError("auth='api_key' needs api_key_env (the name of the variable that holds the key)")
        if c.project or c.location:
            raise ValueError("project and location are for Vertex AI; an API key (auth='api_key') does not use them")


class LlmConfig(GoogleAuthFields):
    backend: Literal["litellm", "gemini", "litert"] = "litellm"
    model: str                              # litellm: the proxy's model alias; gemini: a Gemini model name; litert: the path of a .litertlm file
    device: Literal["cpu", "gpu", "npu"] = "cpu"    # litert only: where the model runs
    api_base: str | None = None             # litellm only, e.g. http://localhost:4000/v1
    api_key_env: str | None = None          # name of the environment variable that holds the key

    temperature: float = 0.0                # the extractor must be reproducible (invariant 4)
    max_output_tokens: int = 8192
    timeout_s: float = 120.0                # per request
    attempts: int = 3                       # requests per call before giving up on a transient failure
    backoff_s: float = 1.0                  # doubles after each failed attempt
    repair_attempts: int = 1                # extra requests when the answer fails the schema

    # Thinking. "default" sends nothing and leaves the model's own behaviour.
    #   gemini backend:  "off" sets thinking_budget=0 (not every Gemini model allows it), "on" asks for thoughts.
    #   litellm backend: sends chat_template_kwargs.enable_thinking=false/true to the server.
    thinking: Literal["default", "off", "on"] = "default"
    thinking_budget: int | None = None      # gemini backend only: cap on thinking tokens when thinking="on"
    extra_body: dict[str, Any] | None = None    # merged into the request body (a server-specific switch)

    @model_validator(mode="after")
    def _check_auth(self) -> "LlmConfig":
        if self.auth == "service_account" and self.backend != "gemini":
            raise ValueError("auth='service_account' needs backend='gemini' (Vertex AI)")
        check_google_auth(self)
        if self.auth != "environment" and self.backend != "gemini":
            raise ValueError(f"auth='{self.auth}' applies to backend='gemini' only")
        return self


class LlmClient(Protocol):
    """Structured output: send a prompt, get back an instance of `schema`."""
    model: str
    usage: LlmUsage

    async def acomplete(self, system: str, prompt: str, schema: type[T]) -> T: ...

    def complete(self, system: str, prompt: str, schema: type[T]) -> T: ...
