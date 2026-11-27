#!/usr/bin/env bash
# Overnight: does a depth camera let PPO avoid pillars a blind policy can't?
#
# Two arms on the SAME obstacle task (14 corridor pillars, catch radius 1.2 m,
# collision penalty -1000), identical reward and recipe, differing ONLY in the
# observation:
#   blind  = state only (knows target position, cannot perceive pillars)
#   vision = state + 64x64 depth camera aimed at the target (sees pillars)
#
# Blind scripted pursuit on this task is 70% capture / 30% crash (measured),
# so there is a 30-point hole for vision to recover. If the vision arm closes
# most of it, obstacles+vision is worth presenting; if not, it is not.
#
# Reporting is mean over seeds, never a single best run.

set -u
cd "$(dirname "$0")/.." || exit 1
PY=/Users/ivan.ramyk/dev/personal/dreamer/venv/bin/python
OUT=vision_obstacles/runs
mkdir -p "$OUT"

# Proven campaign recipe (launch_match.sh), minus the parts that were handicaps.
COMMON="--action-repeat 1 --vecnormalize --closing-speed-coef 1.0 \
  --proximity-coef 200 --proximity-scale 1.0 --batch-size 512 \
  --num-envs 4 --n-steps 4096 --vecenv dummy \
  --eval-frac 0.1 --eval-episodes 50 --checkpoint-frac 0.25"

run () {  # name config total_steps seed
  local name=$1 cfg=$2 steps=$3 seed=$4
  echo "[$(date +%H:%M)] start $name seed$seed" >> "$OUT/progress.log"
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 $PY scripts/train_ppo.py \
    --config-path "$cfg" --seed "$seed" --total-steps "$steps" \
    --out-root "$OUT/$name" $COMMON \
    > "$OUT/${name}_s${seed}.log" 2>&1
  echo "[$(date +%H:%M)] done  $name seed$seed (exit $?)" >> "$OUT/progress.log"
}

echo "=== overnight start $(date) ===" > "$OUT/progress.log"

# All four concurrently: each is single-threaded in its env loop, so they fit
# the core count and finish in ~one vision-run's wall time rather than four.
run blind  configs/target/chase_obstacles.yaml        1200000 1 &
run blind  configs/target/chase_obstacles.yaml        1200000 2 &
run vision configs/target/chase_vision_obstacles.yaml 1500000 1 &
run vision configs/target/chase_vision_obstacles.yaml 1500000 2 &
wait

echo "=== overnight done $(date) ===" >> "$OUT/progress.log"
touch "$OUT/ALL_DONE"
