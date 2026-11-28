#!/usr/bin/env bash
# Round 2: softened collision penalty (-1000 -> -150).
#
# Round 1 collapsed both arms below the scripted 70%: the -1000 penalty made
# one crash cost ~4-7 catches, so the rational policy hovered safely instead of
# chasing (vision collapsed hardest -- lowest crash rate, ~5% capture). With a
# moderate penalty, catching should dominate, both arms should learn to chase,
# and the clean question returns: does the camera let vision avoid pillars that
# blind plows into?
#
# Both arms 1.5M steps (round 1 cut blind off at 1.2M while still climbing).

set -u
cd "$(dirname "$0")/.." || exit 1
PY=/Users/ivan.ramyk/dev/personal/dreamer/venv/bin/python
OUT=vision_obstacles/runs_v2
mkdir -p "$OUT"

COMMON="--action-repeat 1 --vecnormalize --closing-speed-coef 1.0 \
  --proximity-coef 200 --proximity-scale 1.0 --batch-size 512 \
  --num-envs 4 --n-steps 4096 --vecenv dummy \
  --eval-frac 0.1 --eval-episodes 50 --checkpoint-frac 0.25"

run () {  # name config seed
  local name=$1 cfg=$2 seed=$3
  echo "[$(date +%H:%M)] start $name seed$seed" >> "$OUT/progress.log"
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY scripts/train_ppo.py \
    --config-path "$cfg" --seed "$seed" --total-steps 1500000 \
    --out-root "$OUT/$name" $COMMON \
    > "$OUT/${name}_s${seed}.log" 2>&1
  echo "[$(date +%H:%M)] done  $name seed$seed (exit $?)" >> "$OUT/progress.log"
}

echo "=== v2 start $(date) ===" > "$OUT/progress.log"
run blind  configs/target/chase_obstacles_v2.yaml        1 &
run blind  configs/target/chase_obstacles_v2.yaml        2 &
run vision configs/target/chase_vision_obstacles_v2.yaml 1 &
run vision configs/target/chase_vision_obstacles_v2.yaml 2 &
wait
echo "=== v2 done $(date) ===" >> "$OUT/progress.log"
touch "$OUT/ALL_DONE"
