#!/bin/bash
# E12b-corrected: the observation-noise dose-response curve, measured on the
# TARGET-POSITION dimensions only.
#
# WHY THIS SUPERSEDES EVERY NOISE CELL IN results/ppo_vs_dreamer/robust/.
# E12 reported "PPO collapses under observation noise (34%) while DreamerV3 is
# immune (97%)" and explained it with the world model's latent filtering. That
# result was an artifact of my own harness, and the artifact was entirely on
# PPO's side of the comparison:
#
#   PerturbedEnv noised all 15 state dims. Dims 6-8 are the wind vector, and
#   chase_pursuit_big_v3 has wind_enabled: false, so those three inputs are
#   IDENTICALLY ZERO in every training sample. PPO trains behind VecNormalize,
#   whose obs_rms std for a constant dimension converges to ~1e-4. So sigma =
#   0.05 m of "sensor noise" arrived at the PPO policy as ~498 normalized
#   units, clipped to the clip_obs=10 rail with a random sign every step --
#   three inputs pinned to a value the policy never saw in training. That is
#   not a noisy sensor, that is an out-of-distribution input. DreamerV3 has no
#   VecNormalize, so the identical flag delivered a harmless 0.05 physical
#   units to it. The comparison was unfair in the world model's favour.
#
#   The curve shape was the tell, and I had it in hand before writing the
#   result up: 100% -> 36% at sigma=0.05 (4% of the catch radius), then FLAT
#   at 26-36% all the way through sigma=1.0. Real noise sensitivity is
#   monotone; a channel already pinned to its clipping rail cannot pin harder.
#
# Verified directly: the same PPO checkpoint that scored 34% under the old
# harness scores 100% at sigma=0.5 on target_pos. scripts/eval.py now takes
# --obs-noise-dims (default target_pos, the safe option) and records the dims
# inside scenario_tag so no cell can ever again be read without knowing what
# was perturbed. Every tag under robust/ lacks an @dims field -- that absence
# is how you identify a contaminated cell.
#
# WHAT IS BEING MEASURED HERE. Zero-mean Gaussian noise, sigma in METRES, on
# the observed target position (state dims 9,10,11) only, every step, at eval
# only. Neither policy is retrained. Reference scale: the catch radius is
# 1.2 m, so sigma=1 is already ~0.8x the radius and sigma=8 is ~6.7x.
#
# PPO's half is complete (rep1_purev3 seed 5, 100 eps, seed base 777000):
#   sigma   1.0    2.0    4.0    8.0
#   PPO     100%   100%    85%    11%        knee between 4 and 8
# A proper dose-response with a knee at 3-5x the catch radius -- which is what
# a sane measurement looks like, and nothing like the flat 30% rail above.
#
# HOW TO READ THE DREAMER HALF (precommitted, before the cells land):
#   Dreamer's knee at a clearly LARGER sigma than PPO's  -> the latent-state
#       filtering claim survives, now on an honest measurement.
#   Both knees in the same place (Dreamer ~85% at 4, ~11% at 8) -> E12 is a
#       NULL result. Write it up as one. The world model buys nothing here,
#       and that is the third null in this campaign's robustness axis after
#       evasive and latency.
#   Dreamer degrades EARLIER -> report that too; a model fitted to clean
#       dynamics can be worse than no model.
# Both algorithms are read against their own clean cell (PPO 100%, Dreamer
# 98%), never as absolutes.
#
# GOTCHA that cost this wave a full launch. The first attempt was issued as an
# inline command from the agent's shell, which is ZSH. In zsh an unquoted
# "$extra" does NOT word-split, so
#     --algo dreamer_v3 --dreamer-run-config resume_ckpts/version_0/config.yaml
# reached argparse as ONE argv element and all four Dreamer cells died
# instantly with "unrecognized arguments" -- while printing a usage line that
# clearly listed those very flags. The PPO cells needed no $extra and so ran
# fine, which is exactly why this looked like a Dreamer-specific problem for
# half an hour. Hence this file: a #!/bin/bash script, where word splitting
# works, instead of an inline one-liner.
#
#   ./launch_noise_knee.sh dreamer    # the four missing cells
#   ./launch_noise_knee.sh ppo        # already done; idempotent no-op
#   ./launch_noise_knee.sh tail       # extend the sweep past sigma=8
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

PPO_CKPT=results/ppo_vs_dreamer/cap/rep1_purev3/ppo/5/checkpoints/best.zip
DRM_CKPT=resume_ckpts/best_332k_994pct.ckpt
DRM_CFG=resume_ckpts/version_0/config.yaml   # see launch_robust.sh: must be explicit
OUT=results/ppo_vs_dreamer/robust2
EPISODES=100
SEED_BASE=777000   # the same 100 episodes as every other cell, so rows are paired
DIMS=target_pos

run () {  # $1=algo  $2=sigma
  local algo="$1" sigma="$2"
  local tag out
  case "$algo" in
    ppo)     tag="ppo_tp${sigma}" ;;
    dreamer) tag="drm_tp${sigma}" ;;
    *) echo "unknown algo $algo"; return 2 ;;
  esac
  out="$OUT/$tag"
  # Idempotent on eval.csv -- the file eval.py actually writes. An earlier
  # guard keyed on summary.json, which eval.py has never produced, so it never
  # skipped anything.
  if [ -f "$out/eval.csv" ]; then echo "SKIP $tag -- eval.csv exists"; return 0; fi
  mkdir -p "$out"
  if [ "$algo" = ppo ]; then
    nohup ./venv/bin/python scripts/eval.py --checkpoint "$PPO_CKPT" \
      --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" \
      --obs-noise-std "$sigma" --obs-noise-dims "$DIMS" > "$out/run.log" 2>&1 &
  else
    nohup ./venv/bin/python scripts/eval.py --checkpoint "$DRM_CKPT" \
      --algo dreamer_v3 --dreamer-run-config "$DRM_CFG" \
      --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" \
      --obs-noise-std "$sigma" --obs-noise-dims "$DIMS" > "$out/run.log" 2>&1 &
  fi
  echo "launched $tag pid $!"
  sleep 2
}

case "${1:-}" in
  ppo)     for s in 1.0 2.0 4.0 8.0; do run ppo "$s"; done ;;
  dreamer) for s in 1.0 2.0 4.0 8.0; do run dreamer "$s"; done ;;
  # Only worth spending on if Dreamer is still healthy at sigma=8, i.e. if its
  # knee is genuinely further out than PPO's rather than in the same place.
  tail)    for s in 12.0 16.0; do run dreamer "$s"; run ppo "$s"; done ;;
  *) echo "usage: $0 {ppo|dreamer|tail}"; exit 2 ;;
esac
