#!/usr/bin/env bash
# Start the LiteLLM proxy in the foreground; works from any directory.
cd "$(dirname "$0")"
export LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-sk-anything}"   # the gateway key; clients send this same value
exec litellm --config litellm_config.yaml --port "${PORT:-4000}" "$@"
