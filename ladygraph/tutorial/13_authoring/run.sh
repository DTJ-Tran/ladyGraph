#!/usr/bin/env bash
# Run the REAL term-list builder on sample_passages.md, through the LiteLLM gateway of lesson 07.
#   bash tutorial/13_authoring/run.sh doctor     is the claude CLI, the gateway, the engine in place? (no model request)
#   bash tutorial/13_authoring/run.sh dry        show the candidates and the command; runs nothing
#   bash tutorial/13_authoring/run.sh build      run the agent (calls the gateway; a few minutes; may call Tavily if search is on)
#        add --trace to also see its thinking and tool results, or --quiet to see only the summary
#   bash tutorial/13_authoring/run.sh approve    approve every proposed entry with confidence high
# Start the gateway first, in another terminal, from the env that has litellm[proxy]:
#   bash tutorial/07_translation/liteLLMExample/run_litellm.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."                     # the ladyGraph/ folder
export PYTHONPATH=.
export LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-sk-anything}"    # the gateway key, the same default as the proxy's script
HERE=ladygraph/tutorial/13_authoring
OUT="$HERE/_out"; mkdir -p "$OUT"                 # work files and the result; safe to delete
CFG="--config $HERE/ladygraph.yaml"
case "${1:-}" in
  doctor)  python -m ladygraph.authoring doctor $CFG ;;
  dry)     python -m ladygraph.authoring build $CFG --texts "$HERE/sample_passages.md" --workdir "$OUT/work" --dry-run ;;
  build)   python -m ladygraph.authoring build $CFG --texts "$HERE/sample_passages.md" --workdir "$OUT/work" --out "$OUT/glossary.proposed.yaml" "${@:2}" ;;
  approve) python -m ladygraph.authoring approve --in "$OUT/glossary.proposed.yaml" --confidence high ;;
  *) echo "usage: run.sh doctor | dry | build | approve" >&2; exit 2 ;;
esac
