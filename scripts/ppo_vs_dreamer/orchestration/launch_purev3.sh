#!/bin/bash
# Seeds 2-3 of the no-curriculum recipe. Seed 1 reached 82% at 1.21M with 0%
# crashes and mean min_distance 1.65 m, training DIRECTLY on the real 55 m-spawn
# v3 task -- better than the curriculum-trained cap/rep1 (76.7%, 8% crash,
# min_dist 17.3 m) on every axis. Plausible mechanism: no train/eval
# distribution mismatch, so the policy is never optimised for a spawn it will
# not see. n=1 so far; this is the confirmation.
# 1.5M rather than 1.2M because seed 1 was still climbing (78% -> 82%) at its
# own ceiling.
# Run from anywhere: resolve the repo root from this script's own location
# (it used to hardcode one developer's absolute path, which made every
# launcher unreproducible on any other machine).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.2 --vecnormalize --closing-speed-coef 1.0 \
--proximity-coef 200 --proximity-scale 1.0 --batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 1500000 \
--out-root results/ppo_vs_dreamer/cap/rep1_purev3"
for s in 2 3; do
  nohup ./venv/bin/python scripts/train_ppo.py --seed $s $B \
    > results/ppo_vs_dreamer/cap/rep1_purev3/s$s.log 2>&1 &
  echo "launched purev3 seed $s pid $!"
  sleep 3
done
