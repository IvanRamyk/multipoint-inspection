#!/usr/bin/env bash
# One cell of the realistic-noise grid. Takes eval_realistic_noise.py's args
# verbatim, so xargs -L1 can dispatch a queue file without -I (BSD xargs cannot
# assemble a long -I replacement, and these command lines carry full ckpt paths).
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=${REALNOISE_LOG:-results/ppo_vs_dreamer/realnoise/_logs/cells.log}
mkdir -p "$(dirname "$LOG")"
if ! .venv/bin/python scripts/eval_realistic_noise.py "$@" >>"$LOG" 2>&1; then
  echo "FAILED: $*" >> "$(dirname "$LOG")/failed.txt"
fi
