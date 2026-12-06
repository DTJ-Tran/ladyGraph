"""Authoring tools: they WRITE the config files a deployment injects; the runtime never imports them.

    glossary_builder:  (ladygraph.yaml)        texts of the Source --> candidate terms --> an agent (Claude Code through a LiteLLM
                                               gateway, optionally with a guarded web search) --> glossary.proposed.yaml (status: proposed)
                                                                    a person approves entries --> glossary.yaml (llm/glossary.yaml format)

Nothing here runs at index or search time. It needs no Python dependency beyond the core's: it drives the `claude` CLI against a model
endpoint you run yourself, outside ladyGraph (docs/gateway_contract.md says what the endpoint must provide).
`python -m ladygraph.authoring doctor` checks both.
"""
