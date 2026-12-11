---
name: evidence-tier
description: >-
  The rule for what a measured number is allowed to mean, before it is quoted anywhere. Load this
  whenever a run, arm, sweep cell or checkpoint has produced a number and that number is about to
  be compared, averaged, called a result, used to kill an arm, or written into a report or a
  message — and whenever deciding how many seeds or episodes an experiment still needs. Triggers:
  "this run got X%", "arm A beats arm B", "looks converged", "it plateaued", "should I kill this
  one", "is this significant", "can we present this".
---

# Evidence tiers — what a number is allowed to mean

Every retraction in `docs/reports/EXPERIMENTS.md` has the same shape: a real number, read at the
wrong tier, then quoted one tier up. The number was almost never wrong. The tier was.

So a number carries its tier with it, and the tier decides what sentence it may appear in.

## The three tiers

| | L1 — probe | L2 — result | L3 — headline |
|---|---|---|---|
| seeds | 1 | ≥3 (≥2 only if stated) | ≥3, plus a fresh unseen seed bank |
| episodes | ~100 | 300–400 near a ceiling | 300–400 on a bank never used for tuning |
| required | full run contract | + behaviour gate, + failure-mode breakdown, + external re-eval | + matched control for any named mechanism, + self-ablation audit, + one-script figures |
| may produce | a **number**, a direction, a next experiment | a **verdict**, an `E` entry | a claim in the write-up / to the supervisor |
| may NOT | a verdict, a mechanism, an `E` entry, a quote outside the journal | a mechanism without its control | — |

**The quoting rule: an L1 number never leaves `journal.md`.** Not into a table, not into a
message, not into a sentence with the word "so". Most of the pain in this log is an L1 reading
spoken at L3.

## Before the number means anything

1. **Is the x-axis in the regime where the metric moves?** This task's capture rate sits near zero
   until ~800k–1.1M env_steps and then climbs 50+ points in 200k. A flat curve and a
   not-yet-started curve are indistinguishable, so "showed no sign of improving" is never evidence
   on its own. Dispatch the `curve-reader` subagent; do not eyeball `tail eval.csv` yourself.
2. **Before killing an arm, pull the winning seed's curve at the same step count.** `purev3` s3 sat
   at 0% capture with a 99% crash rate at 225k and finished at 95%. Two arms that were "obviously
   broken" at 3% and 1% finished at 100% and 97% and became E10.
3. **Never mix finished and running seeds in one mean.** A pre-transition seed averages in as ~0
   and destroys the estimate instead of widening it. Exclude seeds below 90% of the arm's longest
   run **and name them** (`scripts/analysis/cap_summary.py` does this).
4. **Noise floor: ±3–4% on 100 episodes.** A 97% policy spiked to 98–99% by luck; the same recipe
   read 11% → 26% → 18% on three consecutive evals. Any "new best" needs ≥300–400 episodes.
5. **Report mean ± standard error AND the worst seed.** A rung whose mean clears the bar while one
   seed collapsed has not passed.
6. **Peak-picking is labelled, not forbidden.** FINAL (mean of each seed's last eval) is the honest
   number; BEST (mean of each seed's best eval) is optimistically biased and must say so.

## Before a mechanism is named

An arm gets a **number** at n=1 and a **verdict** at n≥3. A *mechanism* needs one more thing:

**The cheapest thing that could produce the same effect, run as a control.** Not argued — run. This
is the campaign's main methodological finding: every advantage measured for the world model that
was not reward specification disappeared the moment it was given a matched control (a one-scalar
EMA; PPO + an LSTM on the identical budget). Often the control already exists in another arm and
costs nothing to read — `purev3` ran at constant LR the whole time, and not looking at it produced
a full entry with a causal story that had to be withdrawn.

Two more checks, both cheap:

- **Could a real mechanism produce this curve shape?** A physical quantity cannot fall 100% → 36%
  and then stay flat across a 20× range; a channel pinned to its clipping rail can. That tell was
  in hand before the retracted entry was written.
- **Asymmetric suspicion.** If a result confirms your hypothesis, raise the bar. Both large
  retractions were biased *in favour of the hypothesis being tested*.

## Before a negative result is published

Re-run the baseline recipe with each of **your own** additions removed, one at a time. In a
cumulative stack each rung is only ever tested against the rung below, so a knob that helps early
and hurts later is structurally invisible: `action_repeat=4`, added to cure a VecNormalize crash,
was inherited by six rungs and cost ~50 points. Dispatch `self-ablation-auditor`.

## Seed banks (keep these disjoint)

| bank | base | used for |
|---|---|---|
| train | 1, 2, 3, … | training seeds |
| eval | 1000 | the campaign's own evals |
| reviewer | 5000 | `result-reviewer`'s independent re-eval |
| shared harness | 100000 | `scripts/ppo_vs_dreamer/eval_common.py` fixed 100-episode set |
| verification | 777000 | L3 only — fresh, never used for any tuning decision |

If a number was used to choose anything, its seed bank is burnt for verification. A campaign spec
states which bank each tier uses before the first launch.

## Delegate rather than read

| question | subagent |
|---|---|
| is this arm judgeable yet / should it be killed | `curve-reader` |
| what does this sweep say across seeds and cells | `sweep-aggregator` |
| what *kind* of failure is the residual | `failure-categorizer` |
| which of my own additions is this result standing on | `self-ablation-auditor` |
| a run died or produced no scalars | `infra-diagnoser` |

Each returns one verdict line plus an evidence path. Reading 243 `eval.csv` cells into the main
context is how a careful protocol turns into a hurried one.
