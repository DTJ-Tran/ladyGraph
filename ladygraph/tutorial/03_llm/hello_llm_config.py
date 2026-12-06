"""Hello world: choose a model with config, not code.

    PYTHONPATH=. python tutorial/03_llm/hello_llm_config.py

`LlmConfig` says which backend to use and where. The key never goes in the config: you name the environment variable that holds it.
"""
from pydantic import ValidationError

from ladygraph.llm import LiteRtLlmClient, LlmConfig, LlmError

print("1. A gateway you run (LiteLLM): any hosted model behind it, for example a Claude or Gemma alias.")
gateway = LlmConfig(backend="litellm", model="my-model-alias", api_base="http://localhost:4000/v1", api_key_env="MY_GATEWAY_KEY")
print("   ", gateway.backend, gateway.model, gateway.api_base, "| key read from $" + gateway.api_key_env)

print("\n2. A model file on this machine (LiteRT): no network, no key.")
local = LlmConfig(backend="litert", model="models/gemma-4-E2B-it-gpu.litertlm", device="gpu")
print("   ", local.backend, local.model, local.device)

print("\n3. Tuning knobs have defaults that suit extraction: temperature 0 so a rebuild gives the same answer.")
print("    temperature:", local.temperature, "| attempts per call:", local.attempts, "| schema repairs:", local.repair_attempts)

print("\n4. A wrong value is refused when the config loads, not in the middle of a run.")
try:
    LlmConfig(backend="not-a-backend", model="x")
except ValidationError as error:
    print("    refused:", str(error).splitlines()[2].strip())

print("\n5. A local client loads lazily: building it is instant, and a missing model file shows at the first call.")
client = LiteRtLlmClient.from_config(local)
print("    built; nothing loaded yet")
try:
    client.complete_text("You answer briefly.", "Hello")
except LlmError as error:
    print("    first call:", error)
