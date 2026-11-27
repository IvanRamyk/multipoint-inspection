#!/bin/bash
# Parameter-matched PPO vs DreamerV3-S, at action_repeat=1.
#
# Measured from resume_ckpts/best_332k_994pct.ckpt:
#   world_model 7,505,167 | actor 1,053,702 | critic 1,181,439
#   -> actor+critic ("the policy")      = 2,235,141
#   -> all trainable                     = 9,740,308
#
# Two matchings, because they answer different questions:
#   match_pol  net_arch 1024,1024 -> 2,136,071 PPO params (-4%  vs Dreamer's policy)
#              "same complexity in the thing that acts". Dreamer's extra params
#              are the world model, which is the method under test, not capacity.
#   match_tot  net_arch 2208,2208 -> 9,834,439 PPO params (+1%  vs all trainable)
#              "same total footprint / RAM". Note this hands PPO a policy 4x
#              larger than Dreamer's own actor+critic.
#
# WHY RE-RUN: the earlier net512/net1024 arms were trained with action_repeat=4,
# i.e. under the very blocker E8 identified. The "capacity is refuted" claim was
# therefore measured in the blocked regime and is not valid. This re-tests it at
# full 30 Hz control, everything else identical to the cap/rep1 winner.
# Run from anywhere: resolve the repo root from this script's own location
# (it used to hardcode one developer's absolute path, which made every
# launcher unreproducible on any other machine).
cd "$(dirname "${BASH_SOURCE[0]}")/../../.." || exit 1
B="--num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
--checkpoint-frac 0.25 --vecnormalize --closing-speed-coef 1.0 \
--proximity-coef 200 --proximity-scale 1.0 --batch-size 512 --action-repeat 1 \
--eval-config-path configs/target/chase_pursuit_big_v3.yaml \
--config-path configs/target/chase_pursuit_big_nearspawn.yaml --total-steps 1500000"

# IDEMPOTENCE. This script is re-run as the sweep grows, so every launch is
# guarded two ways:
#   1. dispatch on $1 -- a wave only fires when you name it;
#   2. refuse if <arm>/ppo/<seed>/metrics/eval.csv already exists.
# Both guards exist because of a real incident: seed 2 was originally appended
# as a bare `launch` line below two unguarded seed-1 lines, so invoking the
# script re-launched seed 1 of BOTH arms into the artifact directories of the
# still-running originals. The duplicate appended a 0%-capture eval row at 75k
# steps to a finished 1.5M eval.csv and overwrote best.zip with untrained
# weights. Recovered (rows with regressing env_steps dropped; best.zip restored
# from the surviving step_1500000.zip), but the fix is to make re-running inert.
launch () {  # $1=arm  $2=net_arch  $3=seed
  local root="results/ppo_vs_dreamer/cap/$1"
  if [ -f "$root/ppo/$3/metrics/eval.csv" ]; then
    echo "SKIP $1 seed $3 -- artifacts already exist (running or finished)"
    return 0
  fi
  mkdir -p "$root"
  nohup ./venv/bin/python scripts/train_ppo.py --seed "$3" $B \
    --net-arch "$2" --out-root "$root" > "$root/s$3.log" 2>&1 &
  echo "launched $1 (net_arch=$2) seed $3 pid $!"
  sleep 3
}

case "${1:-}" in
  seed1)
    launch match_pol 1024,1024 1
    launch match_tot 2208,2208 1
    ;;
  # Second seed, added after seed 1 landed at 80% (best 82%). Needed because
  # n=1 cannot distinguish "capacity is neutral" from seed noise: the
  # 140,807-param baseline averages 76.7% over 3 seeds with a +/-9% spread, so
  # a single 80% sits inside the baseline's own band. Only match_pol gets the
  # extra seed -- it is the fair matching (equal complexity in the thing that
  # acts); match_tot is the deliberately-generous footprint arm.
  seed2)
    launch match_pol 1024,1024 2
    ;;

  # DECONFOUNDING WAVE (added after E10). match_pol landed at 78.5% +/- 2%
  # (s1 80%, s2 77%) against the 140,807-param net's 97%, and E9 read that as
  # "capacity is neutral-to-harmful". But both match arms finished with a 20%
  # CRASH rate, and E10 showed that late-training give-back is what a constant
  # LR does on this task -- prox decayed 97% -> 79% from the same cause. So E9's
  # capacity verdict is confounded: "the big net is worse" may be "the big net
  # destabilises more under a constant LR", which is a statement about the
  # optimiser, not about capacity.
  #
  # This wave changes TWO things relative to the arms above, both deliberately,
  # so that only `net_arch` separates it from the 100% arm (purev3_lrdecay):
  #   * --lr-schedule linear   (the E10 fix)
  #   * --config-path chase_pursuit_big_v3.yaml, not _nearspawn -- the match
  #     arms above trained on the spawn curriculum, which E8 showed costs ~20
  #     points, so they were never comparable to the purev3 recipe anyway.
  # Everything else is identical to launch_terminal.sh's lrdecay arm.
  #
  #   ./launch_match.sh matchlr 1
  matchlr)
    seed="${2:-1}"
    root="results/ppo_vs_dreamer/cap/match_pol_lrdecay"
    if [ -f "$root/ppo/$seed/metrics/eval.csv" ]; then
      echo "SKIP match_pol_lrdecay seed $seed -- artifacts already exist"
      exit 0
    fi
    mkdir -p "$root"
    nohup ./venv/bin/python scripts/train_ppo.py --seed "$seed" \
      --num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
      --checkpoint-frac 0.25 --vecnormalize --closing-speed-coef 1.0 \
      --proximity-coef 200 --proximity-scale 1.0 --batch-size 512 \
      --action-repeat 1 --lr-schedule linear --net-arch 1024,1024 \
      --config-path configs/target/chase_pursuit_big_v3.yaml \
      --eval-config-path configs/target/chase_pursuit_big_v3.yaml \
      --total-steps 1500000 --out-root "$root" \
      > "$root/s$seed.log" 2>&1 &
    echo "launched match_pol_lrdecay (net_arch=1024,1024, lr decay) seed $seed pid $!"
    ;;

  # The same deconfounding, one rung up in capacity. match_pol_lrdecay (2.14M
  # params) came back at 96.5% +/- 4% -- i.e. once the LR schedule is fixed and
  # the spawn curriculum removed, matching Dreamer's POLICY size costs nothing.
  # match_tot (9.83M, = Dreamer's full trainable footprint) was only ever run on
  # the confounded recipe and sits at 70%, n=1, so the capacity table has exactly
  # one hole: "does the largest net also survive the correct recipe?". Identical
  # to matchlr in every flag except --net-arch, so again only capacity varies.
  #
  #   ./launch_match.sh mattotlr 1   &&   ./launch_match.sh mattotlr 2
  mattotlr)
    seed="${2:-1}"
    root="results/ppo_vs_dreamer/cap/match_tot_lrdecay"
    if [ -f "$root/ppo/$seed/metrics/eval.csv" ]; then
      echo "SKIP match_tot_lrdecay seed $seed -- artifacts already exist"
      exit 0
    fi
    mkdir -p "$root"
    nohup ./venv/bin/python scripts/train_ppo.py --seed "$seed" \
      --num-envs 4 --n-steps 4096 --eval-frac 0.05 --eval-episodes 100 \
      --checkpoint-frac 0.25 --vecnormalize --closing-speed-coef 1.0 \
      --proximity-coef 200 --proximity-scale 1.0 --batch-size 512 \
      --action-repeat 1 --lr-schedule linear --net-arch 2208,2208 \
      --config-path configs/target/chase_pursuit_big_v3.yaml \
      --eval-config-path configs/target/chase_pursuit_big_v3.yaml \
      --total-steps 1500000 --out-root "$root" \
      > "$root/s$seed.log" 2>&1 &
    echo "launched match_tot_lrdecay (net_arch=2208,2208, lr decay) seed $seed pid $!"
    ;;
  *)
    echo "usage: $0 {seed1|seed2|matchlr [seed]|mattotlr [seed]}"; exit 2
    ;;
esac
