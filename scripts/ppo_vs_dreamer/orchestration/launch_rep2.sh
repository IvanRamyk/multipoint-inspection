#!/bin/bash
# bash, не zsh: у zsh незакавичений $B не розбивається на слова і їде одним аргументом
# Run from anywhere: resolve the repo root from this script's own location
# (it used to hardcode one developer's absolute path, which made every
# launcher unreproducible on any other machine).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
R=results/ppo_vs_dreamer
V3=configs/target/chase_pursuit_big_v3.yaml
NS=configs/target/chase_pursuit_big_nearspawn.yaml
B="--num-envs 4 --n-steps 4096 --eval-frac 0.10 --eval-episodes 100 --checkpoint-frac 0.25 \
   --vecnormalize --closing-speed-coef 1.0 --proximity-coef 200 --proximity-scale 1.0 \
   --config-path $NS --eval-config-path $V3 --batch-size 512 --action-repeat 2"
for S in 2 3; do
  ./venv/bin/python scripts/train_ppo.py --seed $S $B --total-steps 1000000 \
    --out-root $R/cap/rep2 > $R/cap/logs/rep2_s$S.log 2>&1 &
done
./venv/bin/python scripts/train_ppo.py --seed 1 $B --total-steps 2000000 \
  --out-root $R/cap/rep2_2m > $R/cap/logs/rep2_2m_s1.log 2>&1 &
wait
