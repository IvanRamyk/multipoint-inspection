#!/bin/bash
# Closing the last 30 cm: terminal-precision arms on the pure-v3 task.
#
# WHERE THIS COMES FROM. cap/rep1_purev3 (no spawn curriculum, action_repeat=1)
# reaches 88.3% +/- 9% at a matched 1.2M steps, and its failures are no longer
# "cannot do the task":
#     crash 0%   timeout 11%   min_distance_mean 1.50 m
# The catch radius is 1.20 m. So the mean failing episode ends up ~30 cm short:
# the policy flies the whole intercept and then cannot finish it. That is the
# same "arrives close, reliably, can't close" signature that in E8 turned out to
# be action_repeat -- but repeat is already 1 here, so the residual has to be
# terminal control noise rather than control *resolution*.
#
# Two single-variable arms off the purev3 recipe, each changing exactly one
# thing (both flags were plumbed into train_ppo.py earlier and never tested):
#
#   lrdecay   --lr-schedule linear
#             A constant LR keeps taking full-size steps at 1.5M, so the policy
#             keeps jittering around the optimum it already found. Linear decay
#             to zero lets the terminal approach sharpen instead of oscillating.
#             This is the standard PPO setting and we have simply never used it.
#
#   prox      --proximity-coef 400 --proximity-scale 0.5
#             Sharpens the potential near the target (half the length scale,
#             double the weight) so the last metre carries more gradient than
#             the approach does. Still potential-based, so still unfarmable.
#
# Both run at 1.5M because purev3 s3 shows the plateau starts ~1.2M; anything
# shorter cannot show a terminal-precision effect.
# Run from anywhere: resolve the repo root from this script's own location
# (it used to hardcode one developer's absolute path, which made every
# launcher unreproducible on any other machine).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.25 --vecnormalize --closing-speed-coef 1.0 \
--batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 1500000"

# Guarded exactly like launch_match.sh: re-running this file must be inert.
# (See the incident note there -- an unguarded re-run spawned duplicate
# trainers into a live run's artifact directory.)
launch () {  # $1=arm  $2=seed  $3..=extra flags
  local arm="$1" seed="$2"; shift 2
  local root="results/ppo_vs_dreamer/cap/$arm"
  if [ -f "$root/ppo/$seed/metrics/eval.csv" ]; then
    echo "SKIP $arm seed $seed -- artifacts already exist (running or finished)"
    return 0
  fi
  mkdir -p "$root"
  nohup ./venv/bin/python scripts/train_ppo.py --seed "$seed" $B "$@" \
    --out-root "$root" > "$root/s$seed.log" 2>&1 &
  echo "launched $arm seed $seed pid $! -- extra: $*"
  sleep 3
}

case "${1:-}" in
  lrdecay) launch purev3_lrdecay "${2:-1}" --proximity-coef 200 --proximity-scale 1.0 \
                                           --lr-schedule linear ;;
  prox)    launch purev3_prox    "${2:-1}" --proximity-coef 400 --proximity-scale 0.5 ;;
  *) echo "usage: $0 {lrdecay|prox} [seed]"; exit 2 ;;
esac
