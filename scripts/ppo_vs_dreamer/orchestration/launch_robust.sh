#!/bin/bash
# E12: does the world model buy ROBUSTNESS? PPO vs DreamerV3 under three
# perturbations neither policy ever saw in training.
#
# WHY THIS EXPERIMENT. After E11 the two algorithms TIE on clean capture
# (PPO 97.6% +/- 4.8% over 5 verified seeds, DreamerV3-S 99.3%). A tie on the
# nominal task does not mean the methods are equivalent: a model-based agent
# carries a learned transition model and a recurrent latent state, so it has
# machinery a feed-forward PPO policy simply does not have for (a) predicting
# where the target will be and (b) filtering a noisy observation over time.
# If that machinery is worth anything, it should show up when the observation
# stops being clean and instantaneous. This is the one place left in the
# campaign where DreamerV3 could win on METHOD rather than on sample
# efficiency -- so it is worth measuring properly.
#
# THE THREE CONDITIONS (all applied at eval only, in scripts/eval.py; neither
# policy is retrained or fine-tuned, and the env/reward/spaces are untouched):
#   evasive   target actively steers away from the pursuer. Tests prediction:
#             a reactive policy chases where the target IS, a predictive one
#             can aim where it WILL BE.
#   noise05   zero-mean Gaussian noise, sigma = 0.5 m, on the observed target
#             position every step. 0.5 m is 42% of the 1.2 m catch radius, so
#             the terminal approach is genuinely ambiguous. Tests filtering:
#             a stateless policy must act on each corrupted sample as if it
#             were truth; a latent-state model can average over time.
#   lat3      observations delayed by 3 control steps (100 ms at 30 Hz).
#             Tests forward prediction under staleness.
#
# HOW TO READ IT (precommitted). Report DEGRADATION against each algorithm's
# OWN clean baseline on the SAME seed base, never absolutes -- the two clean
# baselines differ (PPO s5 100%, Dreamer 99.3%) and absolute columns would
# smuggle that difference into every cell. Hence the `clean` arm below: it is
# not redundant, it is the denominator, and it runs on the identical 100
# seeds (base 777000) as the three perturbed arms.
#   Dreamer degrades much LESS on noise05  -> first genuine method-level win.
#   Both degrade the same                  -> the world model buys nothing
#                                             here; say so plainly. A null
#                                             result is a result (lesson 12).
#   Dreamer degrades MORE                  -> report it. The model is fitted
#                                             to clean dynamics and a wrong
#                                             model can be worse than none.
#
# PPO's half of this ran first and is already in: evasive 100%, lat3 100%,
# noise05 34% (65% timeout). So PPO is immune to evasion and to 100 ms of
# latency, and collapses under position noise. noise05 is therefore THE cell
# that decides this experiment.
#
# GOTCHA that cost the first attempt. The Dreamer arms all died instantly with
#   FileNotFoundError: .../dreamer/config.yaml
# scripts/eval.py derives --dreamer-run-config from the checkpoint path as
# <ckpt>/../../config.yaml, which assumes the sheeprl run-dir layout
# (<run>/version_0/checkpoint/ckpt_*.ckpt). resume_ckpts/best_332k_994pct.ckpt
# is a bare hand-copied file two levels under the repo root, so the default
# resolved to the repo root and found nothing. The config MUST be passed
# explicitly; resume_ckpts/version_0/config.yaml is the matching snapshot
# (dense_units 512 = S, config_path chase_pursuit_big_v3 -- verified).
#
#   ./launch_robust.sh all          # both algos, all four conditions
#   ./launch_robust.sh dreamer      # one algo
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

PPO_CKPT=results/ppo_vs_dreamer/cap/rep1_purev3/ppo/5/checkpoints/best.zip
DRM_CKPT=resume_ckpts/best_332k_994pct.ckpt
DRM_CFG=resume_ckpts/version_0/config.yaml

# Same 100 seeds for every cell, and the same seed base E11 used to verify the
# clean numbers, so rows are paired and differences are not seed luck.
EPISODES=100
SEED_BASE=777000

run () {  # $1=algo  $2=cond-tag  $3..=perturbation flags
  local algo="$1" cond="$2"; shift 2
  local out="results/ppo_vs_dreamer/robust/${algo}_${cond}"
  # Idempotent: a finished cell is never recomputed, so this script is safe to
  # re-run as conditions are added (see launch_match.sh for why that matters).
  if [ -f "$out/eval.csv" ]; then
    echo "SKIP ${algo}_${cond} -- eval.csv already exists"
    return 0
  fi
  mkdir -p "$out"
  local ck extra
  case "$algo" in
    ppo)     ck="$PPO_CKPT"; extra="" ;;
    dreamer) ck="$DRM_CKPT"; extra="--algo dreamer_v3 --dreamer-run-config $DRM_CFG" ;;
    *) echo "unknown algo $algo"; return 2 ;;
  esac
  nohup ./venv/bin/python scripts/eval.py --checkpoint "$ck" $extra \
    --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" "$@" \
    > "$out/run.log" 2>&1 &
  echo "launched ${algo}_${cond} pid $!"
  sleep 2
}

conditions () {  # $1=algo
  run "$1" clean
  run "$1" evasive --target-behavior evasive
  run "$1" noise05 --obs-noise-std 0.5
  run "$1" lat3    --obs-latency-steps 3
}

case "${1:-}" in
  all)     conditions ppo; conditions dreamer ;;
  ppo)     conditions ppo ;;
  dreamer) conditions dreamer ;;
  *) echo "usage: $0 {all|ppo|dreamer}"; exit 2 ;;
esac
