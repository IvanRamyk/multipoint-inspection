#!/bin/bash
# rep1 recipe (the action_repeat=1 winner) with a 2.5x larger budget.
# Rationale: seed 1 hit 85% at 1.0M and was STILL climbing when the budget
# ran out (26% -> 78% -> 85% over the last 200k steps). The ceiling is
# unknown; 1.2M was never a principled stopping point.
# Run from anywhere: resolve the repo root from this script's own location
# (it used to hardcode one developer's absolute path, which made every
# launcher unreproducible on any other machine).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.125 --vecnormalize --closing-speed-coef 1.0 \
--proximity-coef 200 --proximity-scale 1.0 --batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_nearspawn.yaml \
--total-steps 2500000 --out-root results/ppo_vs_dreamer/cap/rep1_long"
mkdir -p results/ppo_vs_dreamer/cap/rep1_long
for s in 4 5; do
  nohup ./venv/bin/python scripts/train_ppo.py --seed $s $B \
    > results/ppo_vs_dreamer/cap/rep1_long/s$s.log 2>&1 &
  echo "launched rep1_long seed $s pid $!"
  sleep 3
done
