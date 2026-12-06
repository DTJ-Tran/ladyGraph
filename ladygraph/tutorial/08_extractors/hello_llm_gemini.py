"""Ask Gemini on Vertex AI one question through LlmClient. Run from the ladyGraph folder:

    PYTHONPATH=. python tutorial/08_extractors/hello_llm_gemini.py

Signs in with the machine's default Google login (run `gcloud auth application-default login` once) because only
`project` and `location` are set, as with genai.Client(project=..., location=...). For a service account add
auth="service_account" and service_account_file="path/to/key.json".
"""
from pydantic import BaseModel

from ladygraph.llm import LlmConfig
from ladygraph.llm.adk import create_client
from envcheck import require_env

VERTEX_PROJECT = require_env("VERTEX_PROJECT", "your Google Cloud project id", fallback="GOOGLE_CLOUD_PROJECT")

config = LlmConfig(
    backend="gemini",
    model="gemini-3.8-flash",
    project=VERTEX_PROJECT,
    location="global",
)
client = create_client(config)          # builds the Vertex AI client and the ADK model, and wraps them


class Response(BaseModel):
    answer: str


response = client.complete(
    system="Trying to be an smart computer and answer this math question",
    prompt="What is 1 + 1 =?",
    schema=Response,
)
print(response)
print(client.usage)
