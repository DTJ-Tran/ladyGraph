"""Build a `google.genai.Client` from a config that has `GoogleAuthFields`. Used by the LLM client and the embedder.

Nothing here makes a network call: the key is read, and the token is fetched when the first request is sent.
Errors name the file or the variable, and never include the key.
"""
from __future__ import annotations

import os

from ladygraph.llm.base import GoogleAuthFields, LlmError

SERVICE_ACCOUNT_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]


class GoogleAuthError(LlmError):
    """The sign-in cannot be built: a missing file or variable, or a key that is not a service account key."""


def is_permanent_error(exc: Exception) -> bool:
    """A request error that a retry cannot fix: bad key, bad request, unknown model.

    The genai and litellm errors carry the HTTP status as `code` or `status_code`.
    Timeouts (408), rate limits (429) and server errors (5xx) are worth retrying.
    """
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    return isinstance(status, int) and 400 <= status < 500 and status not in (408, 429)


def service_account_credentials(config: GoogleAuthFields):
    """Credentials for the service account named in `config`, from a file or from an environment variable."""
    import json

    from google.oauth2 import service_account
    try:
        if config.service_account_file:
            path = os.path.expanduser(config.service_account_file)
            if not os.path.isfile(path):
                raise GoogleAuthError(f"service account key file not found: {path}")
            return service_account.Credentials.from_service_account_file(path, scopes=SERVICE_ACCOUNT_SCOPES)
        name = config.service_account_json_env or ""
        raw = os.environ.get(name, "")
        if not raw:
            raise GoogleAuthError(f"environment variable {name} is empty or not set (it should hold the service account JSON)")
        return service_account.Credentials.from_service_account_info(json.loads(raw), scopes=SERVICE_ACCOUNT_SCOPES)
    except GoogleAuthError:
        raise
    except (ValueError, KeyError, TypeError) as exc:          # bad JSON, or JSON that is not a service account key
        source = config.service_account_file or f"${config.service_account_json_env}"
        raise GoogleAuthError(f"{source} is not a valid service account key ({type(exc).__name__})") from None


def build_genai_client(config: GoogleAuthFields):
    """The `google.genai.Client` for `config`, or None to let the library choose from the environment."""
    from google import genai
    if config.auth == "service_account":
        credentials = service_account_credentials(config)
        project = config.project or credentials.project_id
        if not project:
            raise GoogleAuthError("the key has no project_id; set `project` in the config")
        return genai.Client(vertexai=True, credentials=credentials, project=project, location=config.location or "global")
    if config.auth == "api_key":
        key = os.environ.get(config.api_key_env or "", "")
        if not key:
            raise GoogleAuthError(f"environment variable {config.api_key_env} is empty or not set")
        return genai.Client(api_key=key)
    if config.project or config.location:                       # as genai.Client(project=, location=): Vertex AI with
        return genai.Client(vertexai=True, project=config.project, location=config.location or "global")  # default login
    return None
