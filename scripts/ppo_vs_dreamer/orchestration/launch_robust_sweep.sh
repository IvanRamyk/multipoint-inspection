#!/bin/bash
# E12b: stress-test the one result in this campaign that favours DreamerV3.
#
# WHAT E12 FOUND (100 eps each, seed base 777000, obs noise on the `state`
# vector, which is the ONLY input either policy has -- chase_pursuit_big_v3
# has observe_depth: false):
#               clean  evasive  lat3   noise0.5
#   PPO s5       100%    100%   100%      34%      -> -66 points
#   DreamerV3     98%     99%    99%      97%      ->  -1 point
#
# That is the first and only method-level win for the world model in the whole
# campaign: not sample efficiency, not reward shaping, an actual capability
# gap. Which is exactly why it gets attacked before it gets written up. Six
# premature readings in this campaign, and E10 was a whole entry retracted off
# a single seed -- a result that flatters the hypothesis I came in with is the
# last one that deserves n=1.
#
# TWO ATTACKS:
#
# 1. SEED REPLICATION (wave `seeds`). ppo_noise05 = 34% is ONE checkpoint.
#    If PPO's collapse is a property of that seed rather than of PPO, other
#    verified seeds will hold up under the same noise. All four extra
#    checkpoints are E11-verified at 89-100% clean, and all are post-fix so
#    they carry their VecNormalize stats. Dreamer gets its second checkpoint
#    (best_316k_99pct) for the same reason.
#      kill condition: if any PPO seed clears ~70% at sigma=0.5, "PPO
#      collapses under observation noise" is dead as written and becomes "one
#      PPO seed collapses".
#
# 2. DOSE-RESPONSE (wave `sweep`). A single noise level cannot distinguish
#    "Dreamer filters noise" from "this measurement is insensitive and I
#    happened to sample it below both thresholds" -- an instrument that reads
#    97% at sigma=0.5 might read 97% at sigma=2.0 too, which would mean the
#    perturbation is not biting and the PPO number is the anomaly. So sweep
#    sigma over 0.25 / 1.0 / 2.0 for both algorithms and look for a CURVE.
#      what makes the claim real: both degrade monotonically, Dreamer's knee
#      sits at a strictly larger sigma than PPO's. A flat Dreamer line all the
#      way to sigma=2.0 (= 1.7x the catch radius, where even a perfect filter
#      should struggle) would indict the harness, not crown the world model.
#
# Degradation is always read against each algorithm's OWN clean cell from
# E12 (PPO 100%, Dreamer 98%), never as absolutes.
#
#   ./launch_robust_sweep.sh seeds
#   ./launch_robust_sweep.sh sweep
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

DRM_CFG=resume_ckpts/version_0/config.yaml
EPISODES=100
SEED_BASE=777000   # same 100 episodes as E12, so cells are paired

# $1=tag  $2=checkpoint  $3=algo  $4..=flags
run () {
  local tag="$1" ck="$2" algo="$3"; shift 3
  local out="results/ppo_vs_dreamer/robust/$tag"
  if [ -f "$out/eval.csv" ]; then echo "SKIP $tag -- eval.csv exists"; return 0; fi
  if [ ! -f "$ck" ]; then echo "MISSING $tag -- no checkpoint at $ck"; return 1; fi
  mkdir -p "$out"
  local extra=""
  [ "$algo" = dreamer ] && extra="--algo dreamer_v3 --dreamer-run-config $DRM_CFG"
  nohup ./venv/bin/python scripts/eval.py --checkpoint "$ck" $extra \
    --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" "$@" \
    > "$out/run.log" 2>&1 &
  echo "launched $tag pid $!"
  sleep 2
}

C=results/ppo_vs_dreamer/cap

case "${1:-}" in
  seeds)
    run ppo-purev3s4_noise05   "$C/rep1_purev3/ppo/4/checkpoints/best.zip"        ppo --obs-noise-std 0.5
    run ppo-lrdecays2_noise05  "$C/purev3_lrdecay/ppo/2/checkpoints/best.zip"     ppo --obs-noise-std 0.5
    run ppo-lrdecays4_noise05  "$C/purev3_lrdecay/ppo/4/checkpoints/best.zip"     ppo --obs-noise-std 0.5
    run ppo-matchpols2_noise05 "$C/match_pol_lrdecay/ppo/2/checkpoints/best.zip"  ppo --obs-noise-std 0.5
    run dreamer-316k_noise05   resume_ckpts/best_316k_99pct.ckpt              dreamer --obs-noise-std 0.5
    ;;
  sweep)
    for s in 0.25 1.0 2.0; do
      run "ppo_noise${s}"     "$C/rep1_purev3/ppo/5/checkpoints/best.zip" ppo     --obs-noise-std "$s"
      run "dreamer_noise${s}" resume_ckpts/best_332k_994pct.ckpt          dreamer --obs-noise-std "$s"
    done
    ;;
  *) echo "usage: $0 {seeds|sweep}"; exit 2 ;;
esac
