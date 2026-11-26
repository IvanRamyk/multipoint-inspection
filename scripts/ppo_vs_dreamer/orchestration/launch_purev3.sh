#!/bin/bash
# The headline PPO recipe: the cap/rep1 winner MINUS the spawn curriculum.
# Trains directly on the real 55 m-spawn v3 task, so there is no train/eval
# distribution mismatch and the policy is never optimised for a spawn it will not
# see at eval. `--config-path` and `--eval-config-path` are deliberately the same
# file.
#
# Results so far (each seed's final eval, 100 episodes, unmodified v3 task):
#   seed 1   82%   @1.21M   (budget-limited: stopped at 1.2M while still climbing)
#   seed 2   99%   @1.51M   0% crash, 1% timeout, min_dist 1.23 m, 11.3 s catch
#   seed 3   95%   @1.51M   0% crash, 5% timeout, min_dist 1.47 m, 10.9 s catch
# Seeds 2-3 plateau from ~1.12M, so 1.5M is past convergence -- and seed 1's 82%
# is therefore a budget artefact, not a seed outcome. That is exactly why the
# cross-seed mean has to be read at a MATCHED budget, and why this script exists
# in a form that takes seeds as arguments: more seeds at 1.5M, not more recipes.
#
# Guarded two ways: dispatch on $1, and train_ppo.py itself refuses to start on
# an (out_root, seed) that already has metrics/eval.csv. See cross-cutting
# lesson 9 in docs/reports/EXPERIMENTS.md for the incident that motivated both.
#
#   ./launch_purev3.sh seeds 4 5      # add seeds at the full 1.5M budget
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.2 --vecnormalize --closing-speed-coef 1.0 \
--proximity-coef 200 --proximity-scale 1.0 --batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 1500000 \
--out-root results/ppo_vs_dreamer/cap/rep1_purev3"

case "${1:-}" in
  seeds)
    shift
    [ $# -eq 0 ] && { echo "usage: $0 seeds <N> [N...]"; exit 2; }
    mkdir -p results/ppo_vs_dreamer/cap/rep1_purev3
    for s in "$@"; do
      nohup ./venv/bin/python scripts/train_ppo.py --seed "$s" $B \
        > "results/ppo_vs_dreamer/cap/rep1_purev3/s$s.log" 2>&1 &
      echo "launched purev3 seed $s pid $!"
      sleep 3
    done
    ;;
  *) echo "usage: $0 seeds <N> [N...]"; exit 2 ;;
esac
