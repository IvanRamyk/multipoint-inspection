#!/bin/bash
# E16: does PPO's collapse on the UNMODIFIED reward survive giving it
# DreamerV3's parameter count?
#
# THE HOLE THIS CLOSES. E13's headline cell -- PPO 1.7% vs DreamerV3 99.3% on
# the unmodified reward -- was run at net_arch 256,256 = 140,807 params, i.e.
# 70x fewer than DreamerV3-S's 9.7M. That was the right choice for E13's own
# question (it holds the network fixed against the 97.6% shaped arm so the
# ONLY variable is the reward), but it leaves a different question open, and
# it is the first one a reviewer asks: "you gave the baseline a 70x smaller
# model."
#
# WHY THE EXISTING ANSWER IS NOT ENOUGH. E9 already swept capacity and found
# it neutral-to-harmful:
#
#   net_arch      params      final capture (shaped reward)
#   256,256       140,807     97.6% +-4.8%  (n=5)
#   1024,1024     2,136,071   78.5%         (n=2: 80, 77)
#   2208,2208     9,834,439   70%           (n=1)
#
# But EVERY cell in that sweep ran on the SHAPED reward. "Large PPO on the
# unmodified reward" is a cell that has never been run, and the two factors
# could in principle interact: the argument for capacity is usually that a
# bigger network explores/represents better under a sparse signal, which is
# exactly the regime the shaped sweep could not test.
#
# THE ARM. launch_purereward.sh byte-for-byte -- same machinery, same 2M
# budget, same unmodified reward (--closing-speed-coef 0 --proximity-coef 0),
# same eval config -- with ONLY --net-arch changed to 2208,2208, the size that
# matches DreamerV3-S's total parameter count to +1% (E9b). One variable.
#
# HOW TO READ THE OUTCOME (precommitted, before seeing any number):
#   ~0-10%   capacity is not the missing ingredient. E13's claim is then
#            defended on two independent axes -- same-size (E13) and
#            same-capacity (here) -- and the reward-specification result is
#            as solid as this campaign can make it without a new algorithm.
#   10-50%   capacity partially substitutes for shaping. Report the number;
#            E13's "58x" becomes a smaller multiple and must be rewritten.
#   >=50%    E13 is confounded by capacity. The reward claim collapses the
#            same way the E6 "reward robustness" claim collapsed, and the
#            honest headline becomes "PPO needs either shaping or scale".
#
# DISCIPLINE. n=1 here is a SCOUT, not a verdict -- it decides whether to
# spend two more seeds, nothing else (same rule as launch_sparsity.sh). No
# reading before ~800k steps: every arm in this campaign is flat until then,
# and six premature readings have already been retracted. Report the
# cross-seed mean of the FINAL eval, never a peak.
#
#   ./launch_purereward_big.sh seeds 1
#   ./launch_purereward_big.sh seeds 2 3      # only if seed 1 is non-null
#   ./launch_purereward_big.sh status
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

OUT=results/ppo_vs_dreamer/cap/purereward_big

B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.2 --vecnormalize --batch-size 512 --action-repeat 1 \
--closing-speed-coef 0 --proximity-coef 0 --net-arch 2208,2208 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 2000000 \
--out-root $OUT"

case "${1:-}" in
  seeds)
    shift
    [ $# -eq 0 ] && { echo "usage: $0 seeds <N> [N...]"; exit 2; }
    mkdir -p "$OUT"
    for s in "$@"; do
      if [ -f "$OUT/ppo/$s/metrics/eval.csv" ]; then
        echo "SKIP seed $s -- artifacts already exist (running or finished)"
        continue
      fi
      nohup ./venv/bin/python scripts/train_ppo.py --seed "$s" $B \
        > "$OUT/s$s.log" 2>&1 &
      echo "launched purereward_big seed $s pid $!"
      sleep 3
    done
    ;;
  status)
    for d in "$OUT"/ppo/*/; do
      [ -d "$d" ] || continue
      f="$d/metrics/eval.csv"
      [ -f "$f" ] || { echo "  $(basename "$d"): no evals yet"; continue; }
      echo "  seed $(basename "$d"): $(tail -1 "$f" | awk -F, '{printf "%8d steps  cap=%s", $1, $4}')"
    done
    ;;
  *) echo "usage: $0 {seeds <N>... | status}"; exit 2 ;;
esac
