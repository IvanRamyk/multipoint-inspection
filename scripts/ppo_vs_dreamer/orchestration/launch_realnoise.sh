#!/usr/bin/env bash
# Realistic range-dependent noise campaign (2026-12-realistic-noise).
# Eval-only, local CPU, $0. Spec: experiments/campaigns/2026-12-realistic-noise/spec.md
#
# Idempotent by construction: eval_realistic_noise.py REFUSES a cell whose
# eval.csv already exists, so re-running this script after an interruption
# resumes rather than corrupting (cross-cutting lesson 9 -- the writer refuses,
# the caller does not have to remember).
#
#   launch_realnoise.sh stage1    # the decisive cells: vision raw/kf + const8 integrity check
#   launch_realnoise.sh stage2    # the rest of the grid (radar, iso, velocity, lag controls)
#   launch_realnoise.sh stage3    # dose-response in the stereo coefficient (good / D435 / 8x worse)
#   launch_realnoise.sh confirm   # 300-episode confirmation of the branch-deciding cells
set -uo pipefail
cd "$(dirname "$0")/../../.."

PY=.venv/bin/python
RUNNER=scripts/eval_realistic_noise.py
EP=${EP:-100}
JOBS=${JOBS:-6}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # 6 single-threaded workers beat 6 thrashing ones

DRM=logs/runs/dreamer_v3/DroneChase-sheeprl-v0/2026-09-07_18-58-57_dreamer_v3_DroneChase-sheeprl-v0_1/version_0/checkpoint/ckpt_308000_0.ckpt
PPO4=results/ppo_vs_dreamer/cap/rep1_purev3/ppo/4/checkpoints/best.zip
PPO5=results/ppo_vs_dreamer/cap/rep1_purev3/ppo/5/checkpoints/best.zip
LSTM1=results/ppo_vs_dreamer/mem/lstm/ppo/1/checkpoints/best.zip
LSTM2=results/ppo_vs_dreamer/mem/lstm/ppo/2/checkpoints/best.zip

# arm:label:checkpoint
INSTANCES=(
  "dreamer:1:$DRM"
  "ppo:4:$PPO4"
  "ppo:5:$PPO5"
  "lstm:1:$LSTM1"
  "lstm:2:$LSTM2"
  "scripted:0:"
)
# One seed per arm carries the extra controls, to keep the grid affordable.
PRIMARY=("dreamer:1:$DRM" "ppo:4:$PPO4" "lstm:1:$LSTM1" "scripted:0:")

emit() {  # emit <arm> <label> <ckpt> <model> <filter> [--perturb-velocity]
  local arm=$1 label=$2 ck=$3 model=$4 filt=$5 extra=${6:-}
  local args="--arm $arm --seed-label $label --noise-model $model --filter $filt --episodes $EP"
  [ -n "$extra" ] && args="$args $extra"
  [ -n "$ck" ] && args="$args --checkpoint $ck"
  # NEVER let a queue line end in whitespace: BSD xargs -L1 treats a trailing
  # blank as a LINE CONTINUATION, so a `scripted` line (no --checkpoint, so
  # the old trailing "$extra" left a space) silently merged with the next line
  # and argparse kept only the last occurrence of each flag. That is how the
  # scripted arm lost half its grid in stage1-3 and confirm with nothing but a
  # cryptic double-argv entry in failed.txt. Trim defensively.
  args="${args%"${args##*[![:space:]]}"}"
  printf '%s\n' "$args"
}

queue() {
  case "$1" in
    stage1)
      # Decisive first: if the box dies halfway, the headline still exists.
      for inst in "${INSTANCES[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" vision raw; emit "$a" "$l" "$c" vision kf; done
      for inst in "${INSTANCES[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" clean raw; emit "$a" "$l" "$c" const8 raw; done
      ;;
    stage2)
      for inst in "${INSTANCES[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" radar raw; emit "$a" "$l" "$c" radar kf
        emit "$a" "$l" "$c" vision raw --perturb-velocity
        emit "$a" "$l" "$c" vision kf --perturb-velocity; done
      for inst in "${PRIMARY[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" clean kf; emit "$a" "$l" "$c" iso raw; emit "$a" "$l" "$c" const8 kf; done
      ;;
    stage3)
      # Dose-response in the physical coefficient: good rig -> D435-class -> 8x worse.
      for inst in "${INSTANCES[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" vision_x8 raw; emit "$a" "$l" "$c" vision_x8 kf
        emit "$a" "$l" "$c" vision_good raw; done
      ;;
    stage4)
      # The mechanism test: is the damage a function of error MAGNITUDE or of
      # error AT CONTACT? const1_2 has a smaller mean error than vision but is
      # range-independent; vision_x64 has an enormous mean error that still
      # vanishes at contact. They make opposite predictions.
      for inst in "${INSTANCES[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" const1_2 raw; emit "$a" "$l" "$c" vision_x64 raw; done
      for inst in "${PRIMARY[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" const1_2 kf; emit "$a" "$l" "$c" vision_x64 kf; done
      ;;
    confirm)
      EP=300
      for inst in "${PRIMARY[@]}"; do IFS=: read -r a l c <<<"$inst"
        emit "$a" "$l" "$c" vision raw; emit "$a" "$l" "$c" vision kf; done
      ;;
    *) echo "usage: $0 {stage1|stage2|stage3|stage4|confirm}" >&2; exit 2 ;;
  esac
}

LOGDIR=results/ppo_vs_dreamer/realnoise/_logs
mkdir -p "$LOGDIR"
STAGE=$1
echo "[launch_realnoise] stage=$STAGE episodes=$EP jobs=$JOBS"
queue "$STAGE" > "$LOGDIR/queue_$STAGE.txt"
echo "[launch_realnoise] $(wc -l < "$LOGDIR/queue_$STAGE.txt") cells queued"
REALNOISE_LOG="$LOGDIR/cells_$STAGE.log" \
  xargs -P "$JOBS" -L1 bash scripts/ppo_vs_dreamer/orchestration/run_realnoise_cell.sh \
  < "$LOGDIR/queue_$STAGE.txt"
echo "[launch_realnoise] stage=$STAGE done"
