"""LiteLLM proxy callback: drop `thinking` blocks from the conversation history before the request goes to the model.

Why: Claude Code sends the model's earlier thinking back on every turn after a tool call. For the nvidia_nim models behind this
proxy, a request whose history holds a thinking block makes LiteLLM return nothing, and the proxy answers
`500 'NoneType' object has no attribute 'choices'` (or `__aiter__` when streaming). The same request without the block works.
The model still thinks on the current turn; only its old thinking is not replayed.
"""
from litellm.integrations.custom_logger import CustomLogger

THINKING = {"thinking", "redacted_thinking"}


class StripThinking(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        for message in data.get("messages") or []:
            blocks = message.get("content")
            if isinstance(blocks, list):
                kept = [b for b in blocks if not (isinstance(b, dict) and b.get("type") in THINKING)]
                message["content"] = kept or [{"type": "text", "text": " "}]      # never leave an assistant turn empty
        return data


strip_thinking = StripThinking()
