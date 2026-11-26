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
# WHAT THE FOUR-CELL SWEEP RETURNED (100 eps each, seed base 777000):
#   sigma        1      2      4      8     clean
#   PPO s5     100%   100%    85%    11%     100%
#   Dreamer     99%    97%    89%    37%      98%
# Same knee (both fine to sigma=2, both bending by 4, both broken by 8), but a
# 3x gentler TAIL for the world model: -89 points vs -61 against their own
# clean baselines at sigma=8.
#
# That is a real difference and it is also n=1 vs n=1 -- the exact shape of
# every premature reading in this campaign. The contaminated wave had PPO seeds
# spanning 4% to 79% at ONE sigma, so a 26-point difference between two single
# checkpoints is inside the seed spread that measurement already demonstrated.
# Hence wave `knee-seeds`: the four other E11-verified PPO checkpoints plus
# Dreamer's second checkpoint, at the two sigmas that discriminate (4 and 8).
#   kill condition (precommitted): if the PPO seed spread at sigma=8 reaches
#   into Dreamer's 37%, the "gentler tail" claim is dead and the honest
#   statement is that both methods collapse at sigma=8 with seed-level noise
#   larger than the method difference.
#
#   ./launch_noise_knee.sh dreamer      # the four missing cells
#   ./launch_noise_knee.sh ppo          # already done; idempotent no-op
#   ./launch_noise_knee.sh knee-seeds   # seed replication at sigma 4 and 8
#   ./launch_noise_knee.sh tail         # extend the sweep past sigma=8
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

C=results/ppo_vs_dreamer/cap

# $1=tag $2=ckpt $3=sigma  -- arbitrary checkpoint, for seed replication
run_ckpt () {
  local tag="$1" ck="$2" sigma="$3"
  local out="$OUT/${tag}_tp${sigma}"
  if [ -f "$out/eval.csv" ]; then echo "SKIP ${tag}_tp${sigma}"; return 0; fi
  if [ ! -f "$ck" ]; then echo "MISSING ${tag} -- no checkpoint at $ck"; return 1; fi
  mkdir -p "$out"
  local extra=()
  [ "${4:-}" = dreamer ] && extra=(--algo dreamer_v3 --dreamer-run-config "$DRM_CFG")
  nohup ./venv/bin/python scripts/eval.py --checkpoint "$ck" "${extra[@]}" \
    --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" \
    --obs-noise-std "$sigma" --obs-noise-dims "$DIMS" > "$out/run.log" 2>&1 &
  echo "launched ${tag}_tp${sigma} pid $!"
  sleep 2
}

case "${1:-}" in
  ppo)     for s in 1.0 2.0 4.0 8.0; do run ppo "$s"; done ;;
  dreamer) for s in 1.0 2.0 4.0 8.0; do run dreamer "$s"; done ;;
  knee-seeds)
    # The four other checkpoints E11 verified at 89-100% clean on 200 fresh
    # episodes. All post-VecNormalize-fix, so all carry their obs statistics.
    for s in 4.0 8.0; do
      run_ckpt ppo-s4       "$C/rep1_purev3/ppo/4/checkpoints/best.zip"       "$s"
      run_ckpt ppo-lrd-s2   "$C/purev3_lrdecay/ppo/2/checkpoints/best.zip"    "$s"
      run_ckpt ppo-lrd-s4   "$C/purev3_lrdecay/ppo/4/checkpoints/best.zip"    "$s"
      # The 2.14M-param matched net. In the contaminated wave this was the arm
      # that broke the original claim (79% where small nets scored 4-34%), so
      # it is the single most informative PPO checkpoint here.
      run_ckpt ppo-match-s2 "$C/match_pol_lrdecay/ppo/2/checkpoints/best.zip" "$s"
      run_ckpt drm-316k     resume_ckpts/best_316k_99pct.ckpt                 "$s" dreamer
    done ;;
  # E12c -- THE MECHANISM PROBE, and potentially the end of the robustness axis.
  #
  # Standing after the scripted control: at sigma=8 the memoryless law scores
  # 0/100, PPO 15.8%, DreamerV3 40.0%. The explanation on offer is that the
  # RSSM integrates a corrupted target estimate over time. That is a claim
  # about TEMPORAL FILTERING, not about model-based RL, and filtering is one
  # scalar of state -- so it is testable without training anything.
  #
  # Each cell is the same hand-written pursuit law plus an EMA on the observed
  # target world position, alpha smaller = heavier smoothing. Read against
  # scripted-unfiltered 0%, PPO 15.8%, Dreamer 40.0%:
  #   any alpha reaches ~40% at sigma=8 -> E12 is a COMPLETE null. DreamerV3's
  #       last surviving advantage is reproducible by a one-line filter on a
  #       controller with no learning at all, so it cannot be evidence for a
  #       world model. This is the outcome a 4-episode smoke already suggests
  #       (alpha=0.3 scored 2/4 at sigma=8), hence running it properly.
  #   all alphas stay near 0% -> naive filtering is not what Dreamer is doing
  #       and the latent-filtering claim survives a real attempt to kill it.
  # The sigma=0 cell is not padding: if the filter costs clean capture it is
  # not a free lunch, and the honest statement becomes a lag/noise tradeoff
  # rather than "a filter is all you need".
  ema)
    for a in 0.1 0.2 0.3 0.5; do
      out="$OUT/scripted-ema${a}_tp8.0"
      if [ -f "$out/eval.csv" ]; then echo "SKIP ema$a @8"; continue; fi
      mkdir -p "$out"
      nohup ./venv/bin/python scripts/eval.py --algo scripted --scripted-ema "$a" \
        --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" \
        --obs-noise-std 8.0 --obs-noise-dims "$DIMS" > "$out/run.log" 2>&1 &
      echo "launched scripted-ema${a} @ sigma=8 pid $!"; sleep 2
    done ;;
  ema2)
    # The two cells that decide whether the filter is free: does it also hold
    # at the sigma where the learned policies are still fine, and does it cost
    # anything on the clean task?
    for spec in "0.3 4.0" "0.1 4.0" "0.3 0.0"; do
      set -- $spec; a="$1"; s="$2"
      out="$OUT/scripted-ema${a}_tp${s}"
      if [ -f "$out/eval.csv" ]; then echo "SKIP ema$a @$s"; continue; fi
      mkdir -p "$out"
      nohup ./venv/bin/python scripts/eval.py --algo scripted --scripted-ema "$a" \
        --episodes "$EPISODES" --seed-base "$SEED_BASE" --out-dir "$out" \
        --obs-noise-std "$s" --obs-noise-dims "$DIMS" > "$out/run.log" 2>&1 &
      echo "launched scripted-ema${a} @ sigma=$s pid $!"; sleep 2
    done ;;
  # Only worth spending on if Dreamer is still healthy at sigma=8, i.e. if its
  # knee is genuinely further out than PPO's rather than in the same place.
  tail)    for s in 12.0 16.0; do run dreamer "$s"; run ppo "$s"; done ;;
  *) echo "usage: $0 {ppo|dreamer|knee-seeds|ema|ema2|tail}"; exit 2 ;;
esac
