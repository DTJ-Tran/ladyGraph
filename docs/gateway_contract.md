# The gateway the authoring tool talks to

The authoring tool (`ladygraph/authoring/`) runs Claude Code as an agent, and Claude Code needs a model endpoint. **The endpoint is
yours to set up and run, outside ladyGraph.** ladyGraph ships no gateway, starts none, and depends on no gateway library. It knows three
things, all in the `glossary_builder:` section of `ladygraph.yaml`:

| setting | meaning |
|---|---|
| `gateway.base_url` | where the endpoint listens (default `http://127.0.0.1:4000`) |
| `gateway.api_key_env` | the NAME of an environment variable holding the key to send; leave out when the endpoint does not check keys (a placeholder is sent, because Claude Code requires some key) |
| `engine` | the model name the endpoint serves, which the agent asks for |

## What the endpoint must provide

- **The Anthropic Messages API** at `<base_url>/v1/messages`, including tool use. Claude Code sends its requests in this format
  (`ANTHROPIC_BASE_URL`). A gateway that translates to another provider (LiteLLM does) is fine, as long as the model behind it can call tools.
- **A model list** at `<base_url>/v1/models` (OpenAI style, `{"data": [{"id": ...}]}`). Only `doctor` uses it, to check that `engine` is served.

`python -m ladygraph.authoring doctor --config ladygraph.yaml` checks the `claude` CLI, that the endpoint answers with your key, that it serves
`engine`, and that the search key variable is set. It sends no model request.

## Notes learned the hard way (about the endpoint, not about ladyGraph)

- Bind it to localhost. It can spend money and reach your models.
- A thinking model can spend most of its output on hidden reasoning. For a bulk job (translation, copying words) serve an alias with thinking
  switched off. Check the token counts, since a gateway may silently drop a `reasoning_effort` setting.
- Keep keys in the environment of the endpoint process, not in its config file.

Any implementation works: LiteLLM, another proxy, or a provider's own Anthropic-compatible endpoint. A working LiteLLM setup for one experiment is in
`demoGraphIndex/sandbox/sandbox_terms/` of the experiment repo, outside this package.
