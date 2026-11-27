#!/bin/bash
# E12d / E15 -- THE MEMORY CONTROL. Is DreamerV3's one surviving advantage just
# "it has a recurrent state and PPO does not"?
#
# WHY THIS IS THE EXPERIMENT WORTH RUNNING NEXT. After E11 (success parity),
# E14 (PPO wins wall-clock 29x, Dreamer wins samples ~4.5x) and E12 (evasive
# null, latency null, noise null to 3.3x the catch radius), exactly ONE
# method-level difference is left standing:
#
#   sigma=8 m noise on the observed target position (6.7x the catch radius)
#     scripted pursuit (no state, no memory, no learning)    0%   <- control
#     PPO, 5 seeds                                        15.8%
#     DreamerV3-S, 2 checkpoints                           40.0%
#
# The scripted control scores 0/100 there, so that 40% is not a property of the
# task under noise -- something learned is doing real work. The standing
# explanation is the RSSM: a recurrent latent state integrates a corrupted
# target estimate over time, where PPO's MLP sees one noisy frame and must act
# on it. That explanation is PLAUSIBLE AND UNTESTED, and this campaign has
# already published one plausible-and-untested mechanism that turned out to be
# a harness artifact (see the E12 retraction).
#
# The cheap discriminating fact: a recurrent latent state is not exclusive to
# model-based RL. PPO can have memory for ~10 lines of wrapper.
#
#   fs4         PPO + VecFrameStack(4)  -- a sliding window of the last 4 obs.
#               Memory with no learned dynamics, no recurrence, no latent state.
#   lstm        RecurrentPPO (sb3-contrib, MultiInputLstmPolicy, 256 hidden)
#               -- a learned recurrent state trained by policy gradient, i.e.
#               Dreamer's memory WITHOUT Dreamer's world model.
#
# PRECOMMITTED READING (written before the cells land, both directions).
# All read at sigma=4 and sigma=8 against PPO's 15.8% and Dreamer's 40.0%:
#   fs4 or lstm reaches ~40% at sigma=8 -> the robustness axis is a COMPLETE
#       null. Dreamer's last surviving advantage is reproducible by a sliding
#       window / a plain LSTM, so it is attributable to MEMORY, not to a
#       learned world model. Write it up as such; it is a clean negative
#       result about model-based RL and the strongest honest claim available.
#   both stay near 16% -> the RSSM does something a window and a
#       policy-gradient LSTM do not, and the latent-filtering claim finally has
#       real content. That is a genuine POSITIVE result for model-based RL and
#       the first one this campaign would have earned.
#   fs4 ~16% but lstm ~40% -> it is recurrence specifically, not just temporal
#       context. Report that distinction; it is the most interesting outcome.
# A null on the CLEAN task is expected and is not a result: PPO already scores
# 99-100% clean, so there is no headroom for memory to show up in. These arms
# are trained to clean parity purely so the noise evaluation is apples-to-apples
# against the five E11-verified MLP checkpoints.
#
# BUDGET-MATCHED BY CONSTRUCTION. $B below is byte-identical to launch_purev3.sh
# (same 1.5M steps, same 4 envs, same n-steps/batch, same reward terms, same
# single config for train and eval) with ONLY the memory flag added. Any
# difference measured is therefore attributable to memory and not to a
# re-tuned recipe -- which is the same discipline E9's matched-capacity arms
# used, and the reason those results survived scrutiny.
#
# EVAL IS NOT OPTIONAL HERE. scripts/ppo_vs_dreamer/eval_common.py reads
# frame_stack/recurrent out of each run's own config.yaml and replays SB3's
# StackedObservations layout (stack on the LAST axis, newest frame at the END,
# zero-filled before the first n_stack steps) and the LSTM state/episode_start
# handshake. If that replay is wrong the policy sees scrambled history and the
# arm will look falsely brittle under noise -- i.e. it would fake the
# "positive result for model-based RL" outcome. The guard is E11's parity
# check: the in-loop eval and the independent eval must agree on the clean
# task. Run it (scripts/analysis/) before reading any noise cell, and if they
# disagree the noise numbers are void.
#
#   ./launch_memory.sh fs4  1 2 3     # frame-stack arm, one process per seed
#   ./launch_memory.sh lstm 1 2       # recurrent arm
#   ./launch_memory.sh status         # progress of every memory run
# Local CPU capacity is ~4 concurrent runs (14 cores, 4 envs + main each);
# beyond that they starve each other on the single-threaded rollout loop.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.2 --vecnormalize --closing-speed-coef 1.0 \
--proximity-coef 200 --proximity-scale 1.0 --batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 1500000"

R=results/ppo_vs_dreamer/mem

launch () {  # $1=arm  $2=extra flags  $3...=seeds
  local arm="$1" extra="$2"; shift 2
  [ $# -eq 0 ] && { echo "usage: $0 $arm <seed> [seed...]"; exit 2; }
  mkdir -p "$R/$arm"
  for s in "$@"; do
    # train_ppo.py also refuses an (out_root, seed) that already has
    # metrics/eval.csv -- belt and braces, see cross-cutting lesson 9.
    if [ -f "$R/$arm/ppo/$s/metrics/eval.csv" ]; then
      echo "SKIP $arm seed $s -- already has metrics/eval.csv"; continue
    fi
    nohup ./venv/bin/python scripts/train_ppo.py --seed "$s" $B $extra \
      --out-root "$R/$arm" > "$R/$arm/s$s.log" 2>&1 &
    echo "launched $arm seed $s pid $!"
    sleep 3
  done
}

case "${1:-}" in
  fs4)  shift; launch fs4  "--frame-stack 4" "$@" ;;
  lstm) shift; launch lstm "--recurrent"     "$@" ;;
  status)
    for f in "$R"/*/ppo/*/metrics/train.csv; do
      [ -f "$f" ] || continue
      echo "$(echo "$f" | cut -d/ -f5,7) $(tail -1 "$f" | cut -d, -f1,4)"
    done
    echo "--- live evals ---"
    grep -h "^\[eval\] env_steps" "$R"/*/s*.log 2>/dev/null | tail -8
    ;;
  # E12d READ-OUT. Both arms finished 1.5M on 26-27 Nov. This evaluates them
  # on exactly the cells every other arm in the noise sweep was measured on:
  # seed base 777000, 100 episodes, Gaussian noise on target_pos only.
  #
  # sigma=0 IS NOT PADDING -- it is the parity guard described in the header.
  # The in-loop eval shares the training process's wrapper stack; this one
  # rebuilds it from the run's own config.yaml (frame_stack / recurrent /
  # VecNormalize are all read back by eval_common.load_ppo_policy). If the two
  # disagree on the CLEAN task the wrapper replay is wrong and every noise cell
  # below is void. Do not read a sigma>0 number before checking it.
  #
  # Reference rows already measured (mean over runs, same 100 episodes):
  #   sigma        4       8
  #   PPO-MLP    93.2%   15.8%    memoryless, 5 seeds
  #   Dreamer    89.5%   40.0%    2 checkpoints
  #   EMA(0.1)   99.0%   93.0%    one scalar of state, no learning
  #
  # PRECOMMITTED READING. The question is whether DreamerV3's noise tolerance
  # needs a WORLD MODEL or merely needs MEMORY -- cheap memory being exactly
  # what these two arms add to PPO and nothing else.
  #   fs4/lstm near PPO-MLP  -> memory is not the mechanism; the Dreamer gap
  #       survives its sharpest control.
  #   fs4/lstm near Dreamer  -> the gap is memory, not model-based RL. Claim 4
  #       loses its last method-level reading and the honest sentence becomes
  #       "any recurrent policy does this".
  #   fs4/lstm BEAT Dreamer  -> report it; the world model would then be the
  #       more expensive way to buy the same property.
  # Judge on each arm's drop against its OWN sigma=0 cell, never on absolutes:
  # neither arm matches PPO-MLP's 97.6% clean, so absolute rows would compare
  # noise tolerance and control quality at the same time.
  # SECOND WAVE, added after the first three sigmas landed and inverted the
  # expected answer. Measured retention at sigma=8, each arm against its OWN
  # clean cell (the comparison the header insists on):
  #   PPO-MLP     15.8 / 97.6 =  16%
  #   DreamerV3   40.0 / 99.3 =  40%
  #   scripted+EMA  93 /  100 =  93%
  #   PPO+fs4     48.0 / 34.5 = 139%   <- does not degrade at all
  #   PPO+LSTM    93.5 / 88.0 = 106%   <- does not degrade at all
  # i.e. the third precommitted branch: cheap memory BEATS the world model, so
  # claim 4 loses its method-level reading. Before that goes in a report it
  # needs the tail, because "retention > 100%" is the kind of number that is
  # usually a harness bug. It is not one here: lstm's clean misses are 11%
  # TIMEOUTS at min_distance 1.44 m against a 1.2 m catch radius -- it orbits
  # just outside the radius, 0% crashes, 0% out-of-bounds. That residual
  # failure is control precision, not perception, so noise cannot make it
  # worse and the dither occasionally collapses the orbit inward. The tail is
  # what distinguishes "genuinely flat" from "flat over the three points I
  # happened to sample": sigma=10 is decisive, because EMA is already down to
  # 79% there and DreamerV3 to 16.5%.
  # PRECOMMITTED: lstm >=80% at sigma=10 -> cheap recurrence dominates both the
  # world model AND the hand-written filter; claim 4 becomes a result ABOUT
  # MEMORY. lstm collapses by sigma=10 -> its invariance was an artifact of the
  # sampled range and Dreamer's gentler slope stands.
  # Order runs sigma=10 FIRST so the decisive cell lands before the fill-ins.
  noise)
    POOL="${3:-3}"
    SIGMAS="${2:-0.0 4.0 8.0}"
    for arm in fs4 lstm; do
      for s in 1 2; do
        ck="$R/$arm/ppo/$s/checkpoints/best.zip"
        [ -f "$ck" ] || { echo "MISSING $arm/$s -- no best.zip"; continue; }
        for sigma in $SIGMAS; do
          out="results/ppo_vs_dreamer/robust2/${arm}-s${s}_tp${sigma}"
          [ -f "$out/eval.csv" ] && { echo "SKIP ${arm}-s${s}@$sigma"; continue; }
          while [ "$(jobs -rp | wc -l)" -ge "$POOL" ]; do sleep 5; done
          mkdir -p "$out"
          ( OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 ./venv/bin/python scripts/eval.py \
              --checkpoint "$ck" --algo ppo --episodes 100 --seed-base 777000 \
              --out-dir "$out" --obs-noise-std "$sigma" --obs-noise-dims target_pos \
              > "$out/run.log" 2>&1
            echo "done ${arm}-s${s}@$sigma cap=$(tail -1 "$out/eval.csv" 2>/dev/null | cut -d, -f4)" ) &
        done
      done
    done
    wait
    echo "=== E12d noise cells done ==="
    ;;
  *) echo "usage: $0 {fs4|lstm} <seed> [seed...] | status | noise [\"sigmas\"] [pool]"; exit 2 ;;
esac
