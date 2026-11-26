#!/bin/bash
# E13: is "DreamerV3 is more reward-robust" the last surviving E6 artefact?
#
# THE CLAIM UNDER TEST. After E8-E11, exactly two DreamerV3 advantages survive:
# sample efficiency (~4.5x) and REWARD ROBUSTNESS -- "Dreamer solves the
# unmodified reward, PPO scores 3-10% and needs two hand-written shaping terms".
# The 3-10% comes from E6 (results/ppo_vs_dreamer/runs/ppo/{1,2,3}).
#
# WHY IT IS SUSPECT. Every other E6/E7 ceiling turned out to be a handicap of
# mine rather than a property of PPO (action_repeat=4, the spawn curriculum, a
# truncated budget, a mid-training mean -- worth ~70 points between them). This
# is the only E6 claim never re-measured. Diffing E6's config.yaml against the
# 97.6%-verified purev3 recipe shows what is and is not shared:
#
#   same in both : net_arch 256,256 | action_repeat 1 | chase_pursuit_big_v3
#                  n_epochs 10 | lr 3e-4 | gamma 0.99 | MultiInputPolicy
#   DIFFERENT    : vecnormalize   absent/False -> True
#                  batch_size     64           -> 512
#                  n_steps        2048         -> 4096
#                  num_envs       8            -> 4
#                  reward         unmodified   -> closing-speed + proximity
#
# So E6 did NOT measure "PPO on the unmodified reward". It measured "PPO on the
# unmodified reward AND without observation normalisation AND with an 8x smaller
# batch". Those are confounded, and the machinery half is exactly what changed
# between PPO's 26% era and its 97.6% era. Note the model SIZE is identical in
# both, so capacity is not the variable here (consistent with E9).
#
# THE ARM. purev3's machinery, purev3's config, purev3's action_repeat -- with
# --closing-speed-coef 0 --proximity-coef 0, i.e. the UNMODIFIED reward E6 and
# DreamerV3 both ran on. One variable against the 97.6% recipe: the reward.
# Budget is 2M to match E6's own budget, so the result cannot be waved away as
# "PPO just got more compute" -- it gets exactly what E6 gave it.
#
# HOW TO READ THE OUTCOME (precommitted, before seeing any number):
#   ~3-10%   E6's claim survives on its own merits. Reward robustness is a real
#            DreamerV3 advantage and the headline comparison stands as written.
#   >=50%    the claim was a machinery artefact. Dreamer's advantage collapses
#            to sample efficiency alone, and E6/E11 both need rewriting.
#   10-50%   partial: shaping still buys a lot, but "PPO cannot do it" is false.
#            Report the number, do not round it to either story.
#
# n=3 and no verdict before ~800k steps (lessons 10 and 12 -- six premature
# readings in this campaign, one of them a whole retracted entry written off a
# single seed).
#
#   ./launch_purereward.sh seeds 1 2 3
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1

B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.2 --vecnormalize --batch-size 512 --action-repeat 1 \
--closing-speed-coef 0 --proximity-coef 0 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_v3.yaml --total-steps 2000000 \
--out-root results/ppo_vs_dreamer/cap/purereward"

case "${1:-}" in
  seeds)
    shift
    [ $# -eq 0 ] && { echo "usage: $0 seeds <N> [N...]"; exit 2; }
    mkdir -p results/ppo_vs_dreamer/cap/purereward
    for s in "$@"; do
      if [ -f "results/ppo_vs_dreamer/cap/purereward/ppo/$s/metrics/eval.csv" ]; then
        echo "SKIP seed $s -- artifacts already exist (running or finished)"
        continue
      fi
      nohup ./venv/bin/python scripts/train_ppo.py --seed "$s" $B \
        > "results/ppo_vs_dreamer/cap/purereward/s$s.log" 2>&1 &
      echo "launched purereward seed $s pid $!"
      sleep 3
    done
    ;;
  *) echo "usage: $0 seeds <N> [N...]"; exit 2 ;;
esac
