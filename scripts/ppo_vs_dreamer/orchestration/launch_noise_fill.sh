#!/bin/bash
# E12f: fill in the noise dose-response at sigma = 5, 6, 7, 9, 10.
#
# WHAT THIS DECIDES. The robustness axis currently rests on TWO measured
# sigmas, and they disagree:
#
#   sigma=4   PPO 93.2% (85,98,98,95,90)   Dreamer 89.5% (89,90)   PPO ahead
#   sigma=8   PPO 15.8% (11,23,19,10,16)   Dreamer 40.0% (37,43)   Dreamer ahead
#
# Both gaps have non-overlapping per-run ranges, so both are real. But with a
# two-point curve I cannot tell which of these is true, and they imply very
# different papers:
#
#   (a) PLATEAU/TAIL. The curves cross somewhere in 4..8 and Dreamer stays
#       above PPO for every sigma past the crossover. Then the claim is a
#       CURVE, statable as "DreamerV3 tolerates ~Nx the observation noise PPO
#       does at equal capture", which is a defensible quantitative result.
#   (b) SPIKE. sigma=8 happens to sit in a narrow window where Dreamer has
#       already-degraded-but-not-dead behaviour and PPO is dead, with both at
#       ~0 by sigma=9-10. Then the "3x gentler tail" is an artifact of where I
#       happened to sample, and the honest statement is that both methods
#       break in the same place and differ only in how abruptly.
#
# Nothing in the existing data distinguishes these. Five sigmas do: 5, 6, 7
# bracket the crossover, 9 and 10 test whether the Dreamer advantage persists
# past the one point where it was observed.
#
# PRECOMMITTED READING (written before any cell lands):
#   Dreamer > PPO at EVERY sigma in {5,6,7,9,10} with non-overlapping per-run
#       ranges at >=3 of them  -> (a). Report the crossover sigma and the
#       horizontal shift between the two curves; claim 4 becomes a curve.
#   Dreamer <= PPO at 5,6,7 AND both <5% at 9,10  -> (b). The sigma=8 win is a
#       window, not a tail. Say so in the ROADMAP table and demote fig 2C's
#       capture half to a footnote (the control-effort mechanism is measured
#       separately and is unaffected either way).
#   Mixed / overlapping ranges  -> seed-level noise exceeds the method
#       difference across most of the range; the only defensible sentence is
#       the sigma=8 one, reported as a single point with its own caveat.
#   Dreamer still >=20% at sigma=10  -> extend to 12,16 via launch_noise_knee.sh
#       `tail`, which already exists for exactly this case.
#
# The control-effort result (E12e, fig 2C) is reported from these cells too --
# `mean_action_change_mean` is in every eval.csv -- which makes the invariance
# claim a 7-point sweep instead of a 3-point one at no extra cost.
#
# ARMS. Identical to the sigma=4/8 wave so the rows stay paired: the 5
# E11-verified PPO checkpoints, Dreamer's 2 checkpoints, plus the two scripted
# reference lines (unfiltered = the memoryless floor, EMA(0.1) = the ceiling a
# single scalar buys). 9 cells x 5 sigmas = 45 evals, 100 episodes each, all on
# seed base 777000 so every cell is the same 100 episodes.
#
# THROTTLING, which matters here. This box is already running 8 PPO trainings
# at load ~15 on 14 cores. Launching 45 evals the way launch_noise_knee.sh
# launches 10 would thrash the machine and corrupt the wall-clock numbers E14
# depends on. So this script runs a worker POOL (default 3) and pins each eval
# to one torch thread. Expect several hours; it is CPU-only and free.
#
#   ./launch_noise_fill.sh run [pool]   # default pool=3
#   ./launch_noise_fill.sh status
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

OUT=results/ppo_vs_dreamer/robust2
EPISODES=100
SEED_BASE=777000
DIMS=target_pos
SIGMAS="5.0 6.0 7.0 9.0 10.0"
C=results/ppo_vs_dreamer/cap
DRM_CFG=resume_ckpts/version_0/config.yaml

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

# tag|checkpoint|kind
ARMS=(
  "ppo|$C/rep1_purev3/ppo/5/checkpoints/best.zip|ppo"
  "ppo-s4|$C/rep1_purev3/ppo/4/checkpoints/best.zip|ppo"
  "ppo-lrd-s2|$C/purev3_lrdecay/ppo/2/checkpoints/best.zip|ppo"
  "ppo-lrd-s4|$C/purev3_lrdecay/ppo/4/checkpoints/best.zip|ppo"
  "ppo-match-s2|$C/match_pol_lrdecay/ppo/2/checkpoints/best.zip|ppo"
  "drm|resume_ckpts/best_332k_994pct.ckpt|dreamer"
  "drm-316k|resume_ckpts/best_316k_99pct.ckpt|dreamer"
  "scripted||scripted"
  "scripted-ema0.1||ema0.1"
)

one () {  # $1=tag $2=ckpt $3=kind $4=sigma  -- blocking, one cell
  local tag="$1" ck="$2" kind="$3" sigma="$4"
  local out="$OUT/${tag}_tp${sigma}"
  [ -f "$out/eval.csv" ] && { echo "SKIP ${tag}_tp${sigma}"; return 0; }
  mkdir -p "$out"
  local a=()
  case "$kind" in
    ppo)     a=(--checkpoint "$ck") ;;
    dreamer) a=(--checkpoint "$ck" --algo dreamer_v3 --dreamer-run-config "$DRM_CFG") ;;
    scripted) a=(--algo scripted) ;;
    ema0.1)  a=(--algo scripted --scripted-ema 0.1) ;;
  esac
  if [ "$kind" = ppo ] || [ "$kind" = dreamer ]; then
    [ -f "$ck" ] || { echo "MISSING $tag -- $ck"; return 1; }
  fi
  ./venv/bin/python scripts/eval.py "${a[@]}" \
    --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" \
    --obs-noise-std "$sigma" --obs-noise-dims "$DIMS" > "$out/run.log" 2>&1
  echo "done ${tag}_tp${sigma}: $(tail -1 "$out/eval.csv" 2>/dev/null | cut -c1-120)"
}

case "${1:-}" in
  run)
    POOL="${2:-3}"
    echo "pool=$POOL  cells=$(( ${#ARMS[@]} * 5 ))"
    for sigma in $SIGMAS; do
      for spec in "${ARMS[@]}"; do
        IFS='|' read -r tag ck kind <<< "$spec"
        while [ "$(jobs -rp | wc -l)" -ge "$POOL" ]; do sleep 5; done
        one "$tag" "$ck" "$kind" "$sigma" &
      done
    done
    wait
    echo "=== all cells done ==="
    ;;
  status)
    for sigma in $SIGMAS; do
      printf "sigma=%s: " "$sigma"
      for spec in "${ARMS[@]}"; do
        IFS='|' read -r tag ck kind <<< "$spec"
        f="$OUT/${tag}_tp${sigma}/eval.csv"
        [ -f "$f" ] && printf "%s=%s " "$tag" "$(tail -1 "$f" | awk -F, '{print $4}')"
      done
      echo
    done
    ;;
  *) echo "usage: $0 {run [pool] | status}"; exit 2 ;;
esac
