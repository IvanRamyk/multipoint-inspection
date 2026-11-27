#!/bin/bash
# E15 -- THE REWARD-SPARSITY LADDER. Turns the campaign's one surviving claim
# from two points into a curve.
#
# WHERE THIS SITS. After E11 (success parity), E12/E12c (observation
# robustness null, and its lone survivor beaten 93% vs 40% by a one-scalar
# EMA), E14 (Dreamer wins samples, PPO wins wall-clock 29x) and E9b (PPO's
# footprint 63x smaller), exactly ONE decisive DreamerV3 advantage is left:
#
#   unmodified reward:  PPO 1.7% @2M steps (3 seeds)  vs  Dreamer 99.3% @330k
#   shaped reward:      PPO 97.6% (5 seeds)           vs  Dreamer 99.3%
#
# That is a 58x gap at 6x the budget with one variable changed (E13), and it
# is the right spine for the write-up. But it is still a BINARY: shaping on,
# shaping off. The publishable object is the curve between those two points,
# because it supports a quantitative claim -- "DreamerV3 tolerates Nx sparser
# reward than PPO at equal final performance" -- instead of an anecdote about
# two reward functions.
#
# THE KNOB. purev3's reward adds two hand-written terms to the task reward:
#   --closing-speed-coef 1.0    velocity toward the target
#   --proximity-coef 200        steep proximity potential
# E13 is both at 0, purev3 is both at full. This ladder scales BOTH JOINTLY by
# a factor f, so the axis stays one-dimensional and the endpoints are results
# we already have:
#   f=1.00  cs 1.0   prox 200   == purev3          (known: 97.6%, 5 seeds)
#   f=0.30  cs 0.3   prox 60
#   f=0.10  cs 0.1   prox 20
#   f=0.03  cs 0.03  prox 6
#   f=0.00  cs 0     prox 0     == purereward/E13  (known: 1.7%, 3 seeds)
# Everything else is byte-identical to launch_purev3.sh, and the budget is 2M
# to match E13's (which matched E6's), so no cell can be dismissed as "that
# arm just got more compute".
#
# STAGING, AND THE DISCIPLINE THAT GOES WITH IT. `stage1` runs ONE seed per
# level to locate the knee; `stage2 <f>` then puts the remaining seeds where
# they are informative. This is a decision about where to spend CPU, NOT a
# result: stage1 numbers are n=1 and this campaign has already produced six
# premature n=1 readings, one of them a fully retracted entry. No level gets a
# verdict until it has 3 seeds, and the reported number is always the
# cross-seed mean of the FINAL eval -- never a peak, never the best seed.
# (Reference for how wide the spread can be: purev3's own seeds ran 82/99/95,
# and the 82 turned out to be a budget artefact.)
#
# Capture does not take off before ~800k steps in ANY arm of this campaign, so
# a cell that is at 0% at 400k is not yet news.
#
#   ./launch_sparsity.sh stage1              # one seed at f=0.3, 0.1, 0.03
#   ./launch_sparsity.sh stage2 0.1 2 3      # fill in seeds at one level
#   ./launch_sparsity.sh status
# Local CPU fits ~4 concurrent runs (14 cores, 4 envs + main each).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.2 --vecnormalize --batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 2000000"

R=results/ppo_vs_dreamer/sparsity

# $1=factor  $2...=seeds
run_level () {
  local f="$1"; shift
  local cs prox out
  # Table rather than arithmetic: these are the exact coefficient pairs, so a
  # cell's reward is readable from its directory name without rerunning bc.
  case "$f" in
    0.3)  cs=0.3;  prox=60 ;;
    0.1)  cs=0.1;  prox=20 ;;
    0.03) cs=0.03; prox=6  ;;
    *) echo "unknown factor $f (use 0.3 | 0.1 | 0.03; f=1 is purev3, f=0 is purereward)"; return 2 ;;
  esac
  out="$R/f$f"
  mkdir -p "$out"
  for s in "$@"; do
    if [ -f "$out/ppo/$s/metrics/eval.csv" ]; then
      echo "SKIP f=$f seed $s -- already has metrics/eval.csv"; continue
    fi
    nohup ./venv/bin/python scripts/train_ppo.py --seed "$s" $B \
      --closing-speed-coef "$cs" --proximity-coef "$prox" --proximity-scale 1.0 \
      --out-root "$out" > "$out/s$s.log" 2>&1 &
    echo "launched f=$f (cs=$cs prox=$prox) seed $s pid $!"
    sleep 3
  done
}

case "${1:-}" in
  stage1) for f in 0.3 0.1 0.03; do run_level "$f" 1; done ;;
  stage2)
    shift
    f="$1"; shift
    [ $# -eq 0 ] && { echo "usage: $0 stage2 <factor> <seed> [seed...]"; exit 2; }
    run_level "$f" "$@" ;;
  status)
    for d in "$R"/f*/ppo/*/; do
      [ -f "$d/metrics/eval.csv" ] || continue
      printf "%-22s steps=%-9s cap=%s\n" "$(echo "$d" | cut -d/ -f4,6)" \
        "$(tail -1 "$d/metrics/eval.csv" | cut -d, -f1)" \
        "$(tail -1 "$d/metrics/eval.csv" | cut -d, -f4)"
    done ;;
  *) echo "usage: $0 {stage1|stage2 <f> <seed>...|status}"; exit 2 ;;
esac
