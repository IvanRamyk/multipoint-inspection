"""Shared infrastructure for the PPO vs DreamerV3 chase comparison.

See docs/reports/EXPERIMENTS.md (entry E6) for the experiment writeup and
AGENTS.md for the task background. Both algorithms train/evaluate on the
IDENTICAL task: envs.tasks.drone_chase_env.DroneChaseEnv with
configs/target/chase_pursuit_big_v3.yaml.
"""
