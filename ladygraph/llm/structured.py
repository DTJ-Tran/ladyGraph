"""Turning a model's text into a pydantic object, for a backend that cannot constrain the output itself.

No model SDK is imported here, so a backend that does not use ADK can share it. `AdkLlmClient` and `LiteRtLlmClient` both strip a
fence the same way. `json_instruction` is for the case where the answer is not constrained: it says what to answer, and the answer is
then validated against the real pydantic class (and repaired once, as the other backends do).
"""
import json
import re

from pydantic import BaseModel

_FENCE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL)


def strip_fence(text: str) -> str:
    """The JSON inside a ```json fence, or the text itself when it has no fence."""
    text = text.strip()
    match = _FENCE.match(text)
    return match.group(1) if match else text


def json_instruction(schema: type[BaseModel]) -> str:
    """What to add to the system prompt when the output is not constrained."""
    return ("Answer with ONE JSON object that matches this JSON schema, using exactly its key names, and nothing else:\n"
            + json.dumps(schema.model_json_schema(), ensure_ascii=False))
