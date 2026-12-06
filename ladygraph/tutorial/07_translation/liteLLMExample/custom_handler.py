"""LiteLLM custom provider: answers a chat request by running Claude Code headless (`claude -p`).
The harness limits what it may do: no tools by default, a spending cap, text out. Slow per call (CLI start-up): use it for builders and judges, not per-chunk work."""
import asyncio, subprocess
import litellm
from litellm import CustomLLM
from litellm.types.utils import Choices, Message, ModelResponse

class ClaudeCli(CustomLLM):
    def completion(self, model, messages, **kw):
        prompt = "\n\n".join(f"[{m['role']}]\n{m['content']}" for m in messages if isinstance(m.get("content"), str))
        alias = model.split("/")[-1] or "sonnet"
        cmd = ["claude", "-p", prompt, "--model", alias, "--output-format", "text", "--max-budget-usd", "1.0",
               "--disallowedTools", "Bash", "Edit", "Write", "WebFetch", "WebSearch", "Read", "Glob", "Grep"]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        text = out.stdout.strip() or f"[claude-cli error] {out.stderr.strip()[:300]}"
        return ModelResponse(choices=[Choices(index=0, finish_reason="stop", message=Message(role="assistant", content=text))], model=model)

    async def acompletion(self, *args, **kw):   # the proxy calls the async path
        return await asyncio.to_thread(self.completion, *args, **kw)

claude_cli = ClaudeCli()
