#!/bin/bash
# Run from anywhere: resolve the repo root from this script's own location
# (it used to hardcode one developer's absolute path, which made every
# launcher unreproducible on any other machine).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
R=results/ppo_vs_dreamer
V3=configs/target/chase_pursuit_big_v3.yaml
NS=configs/target/chase_pursuit_big_nearspawn.yaml
B="--num-envs 4 --n-steps 4096 --eval-frac 0.10 --eval-episodes 100 --checkpoint-frac 0.25 \
   --vecnormalize --closing-speed-coef 1.0 --proximity-coef 200 --proximity-scale 1.0 \
   --batch-size 512 --action-repeat 1 --eval-config-path $V3"
# підтвердження 85% на двох сідах
for S in 2 3; do
  ./venv/bin/python scripts/train_ppo.py --seed $S $B --config-path $NS --total-steps 1200000 \
    --out-root $R/cap/rep1 > $R/cap/logs/rep1_s$S.log 2>&1 &
done
# чи потрібен взагалі курикулум спавну: тренуємось ПРЯМО на справжньому v3
./venv/bin/python scripts/train_ppo.py --seed 1 $B --config-path $V3 --total-steps 1200000 \
  --out-root $R/cap/rep1_purev3 > $R/cap/logs/rep1_purev3_s1.log 2>&1 &
wait
