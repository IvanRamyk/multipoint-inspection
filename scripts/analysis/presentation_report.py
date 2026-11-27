"""Build a single self-contained HTML report around the presentation set.

The five PNGs are base64-inlined so the file can be mailed or dropped in Slack
with nothing alongside it. The two MP4s are 13 MB together, so they stay as
relative links -- the report is written into the same folder they live in.

    ./venv/bin/python scripts/analysis/presentation_report.py

Numbers here are copied from docs/reports/EXPERIMENTS.md and from
scripts/analysis/cap_summary.py. Nothing is recomputed, so this file can never
disagree with the figures; if a number moves, it moves there first.
"""

import base64
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(ROOT, "results", "presentation")
OUT = os.path.join(OUT_DIR, "report.html")

# (file, heading, one-line caption, the caveat that belongs under it)
FIGURES = [
    (
        "01_base_task.png",
        "Both methods solve the task",
        "Capture rate over 100 unseen evaluation episodes.",
        "PPO 98% is the mean of the four seeds that spent the full 1.5M-step budget "
        "(99/95/97/100). DreamerV3 99% is a single run. Hand-coded is the scripted "
        "lead-pursuit controller.",
    ),
    (
        "02_training_speed.png",
        "Training speed: it depends what you count",
        "Capture rate against environment samples, and against wall-clock hours.",
        "DreamerV3 needs ~4.5x fewer samples. PPO reaches 90% in 0.94 h on a laptop "
        "CPU against DreamerV3's 27.4 h on a dedicated GPU, so on hours the ordering "
        "reverses. Break-even is 76 ms per env-step; this sim is 2.4 ms and a real "
        "30 Hz drone is 33 ms.",
    ),
    (
        "03_loss.png",
        "Loss curves",
        "PPO's value loss and DreamerV3's world-model loss.",
        "One panel per method on purpose. PPO's is a clipped MSE on GAE returns, "
        "DreamerV3's is a two-hot cross-entropy in symlog space. They differ by ~100x "
        "and are not the same quantity, so they do not share an axis.",
    ),
    (
        "04_same_start.png",
        "Same start, different flight",
        "One episode, one spawn, three policies. Top row clean sensor, bottom row noisy.",
        "Seed 900045, the largest initial separation reachable at this spawn radius: "
        "55.1 m. Same seed in every panel, so the spawn, the target's route and the "
        "noise realisation are identical and the only thing that changes is who flies. "
        "A single episode is an illustration, not a measurement.",
    ),
    (
        "05_noise.png",
        "Capture falls as the sensor gets noisier",
        "Capture rate against sensor error, and against the filter coefficient.",
        "Noise is added only at evaluation, as a Gaussian perturbation of the observed "
        "target position. No arm trained on it, so no arm is advantaged by having seen "
        "it. 8 m is ~6.7x the catch radius. Filter alpha is a one-pole filter on the "
        "hand-coded controller's observed target position; alpha = 1 passes the raw "
        "measurement through, which is the unfiltered controller.",
    ),
]

CAPACITY = [
    ("purev3_lrdecay", "256, 256", "140,807", "97.2% &plusmn; 5%", "n=4", "100 / 100 / 90 / 99", "0%"),
    ("match_pol_lrdecay", "1024, 1024", "2,136,071", "96.5% &plusmn; 4%", "n=2", "94 / 99", "0%"),
    ("match_tot_lrdecay", "2208, 2208", "9,834,439", "96.0% &plusmn; 3%", "n=2", "94 / 98", "0%"),
]

VIDEOS = [
    ("video_clean.mp4", "Clean sensor", "DreamerV3 and PPO on the same episode. Both catch."),
    ("video_noisy.mp4", "Noisy sensor (8 m error)", "The same episode. DreamerV3 catches, PPO does not."),
]

CSS = """
:root { --ink:#1a1a1a; --mute:#6b6b6b; --line:#e4e4e4; --bg:#fff; --accent:#1f77b4; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif; }
.wrap { max-width:820px; margin:0 auto; padding:64px 28px 96px; }
h1 { font-size:30px; line-height:1.25; margin:0 0 6px; letter-spacing:-.02em; }
.sub { color:var(--mute); margin:0 0 44px; font-size:15px; }
h2 { font-size:13px; text-transform:uppercase; letter-spacing:.09em; color:var(--mute);
  font-weight:600; margin:56px 0 18px; padding-bottom:9px; border-bottom:1px solid var(--line); }
h3 { font-size:19px; margin:0 0 4px; letter-spacing:-.01em; }
p { margin:0 0 14px; }
.cap { color:var(--mute); font-size:14px; margin:0 0 14px; }
figure { margin:0 0 42px; }
figure img { width:100%; display:block; border:1px solid var(--line); border-radius:6px; }
.note { font-size:13.5px; color:var(--mute); margin:12px 0 0; padding-left:14px;
  border-left:2px solid var(--line); }
table { width:100%; border-collapse:collapse; font-size:14.5px; margin:0 0 14px; }
th,td { text-align:left; padding:9px 12px 9px 0; border-bottom:1px solid var(--line); }
th { font-size:12px; text-transform:uppercase; letter-spacing:.05em; color:var(--mute); font-weight:600; }
td.num { font-variant-numeric:tabular-nums; }
code { font:13.5px/1.4 ui-monospace,SFMono-Regular,Menlo,monospace;
  background:#f6f6f6; padding:1.5px 5px; border-radius:3px; }
video { width:100%; display:block; border:1px solid var(--line); border-radius:6px; background:#000; }
.vid { margin:0 0 36px; }
ul { margin:0 0 14px; padding-left:22px; }
li { margin-bottom:9px; }
.open li::marker { color:var(--accent); }
footer { margin-top:64px; padding-top:18px; border-top:1px solid var(--line);
  color:var(--mute); font-size:13px; }
strong { font-weight:650; }
"""


def _img(name: str) -> str:
    with open(os.path.join(OUT_DIR, name), "rb") as fh:
        return base64.b64encode(fh.read()).decode("ascii")


def build() -> str:
    figs = []
    for fname, head, cap, note in FIGURES:
        figs.append(
            f'<figure>\n<h3>{head}</h3>\n<p class="cap">{cap}</p>\n'
            f'<img alt="{head}" src="data:image/png;base64,{_img(fname)}">\n'
            f'<p class="note">{note}</p>\n</figure>'
        )

    rows = "\n".join(
        f'<tr><td><code>{arm}</code></td><td class="num">{arch}</td>'
        f'<td class="num">{params}</td><td class="num"><strong>{cap}</strong></td>'
        f'<td class="num">{n}</td><td class="num">{seeds}</td><td class="num">{crash}</td></tr>'
        for arm, arch, params, cap, n, seeds, crash in CAPACITY
    )

    vids = "\n".join(
        f'<div class="vid">\n<h3>{title}</h3>\n<p class="cap">{cap}</p>\n'
        f'<video controls preload="metadata" src="{src}"></video>\n</div>'
        for src, title, cap in VIDEOS
    )

    return f"""<!DOCTYPE html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PPO vs DreamerV3 &mdash; presentation set</title>
<style>{CSS}</style>
<div class="wrap">

<h1>PPO vs DreamerV3 on drone chase</h1>
<p class="sub">Presentation set &mdash; five figures, two clips. Deliberately small.
The full evidence lives in <code>docs/reports/EXPERIMENTS.md</code>.</p>

<h2>The figures</h2>
{chr(10).join(figs)}

<h2>Comparison clips</h2>
{vids}
<p class="note">Both clips are the same seed as the figure above: spawn, target route and
noise realisation are identical, so the difference you see is the policy.</p>

<h2>Capacity is neutral (E9c, closed)</h2>
<p>The original capacity sweep varied network width <em>and</em> carried a spawn curriculum
and a constant learning rate, so its &ldquo;wider is harmful&rdquo; verdict was confounded.
Re-run on the working recipe with <code>net_arch</code> as the only variable:</p>
<table>
<tr><th>arm</th><th>net_arch</th><th>params</th><th>capture</th><th>seeds</th>
<th>per-seed</th><th>crash</th></tr>
{rows}
</table>
<p class="note">A 70x parameter range spans 1.2 points &mdash; inside every arm's own seed
spread. This retracts the earlier &ldquo;over-parameterised PPO is harder to optimise&rdquo;
observation: the 70% / 18%-crash reading was the spawn curriculum plus the constant LR, not
the width. One limitation stands &mdash; all three arms carry linear LR decay, so this cannot
separate &ldquo;width is neutral&rdquo; from &ldquo;width is neutral under decay&rdquo;.</p>

<h2>How to read the numbers</h2>
<ul>
<li><strong>Capture rate</strong> is the fraction of 100 unseen eval episodes in which the
pursuer closes to within the 1.2 m catch radius before the 83 s timeout.</li>
<li><strong>Every rate is a mean over seeds</strong>, never a single best run. Where a seed had
not spent its full budget it is excluded from the bar and shown only in the learning curve.</li>
<li><strong>DreamerV3 is n=1</strong> everywhere here. Its replication seeds are blocked on GPU
credit, so treat the Dreamer line as one sample.</li>
<li><strong>Noise is evaluation-only.</strong> No arm trained on it.</li>
</ul>

<h2>Still open</h2>
<ul class="open">
<li><strong>DreamerV3 replication seeds</strong> (3 seeds) &mdash; blocked on vast.ai credit,
not on work.</li>
<li><strong>PPO trained <em>with</em> noise</strong> &mdash; needs
<code>target_position_noise</code> plumbed into <code>scripts/train_ppo.py</code>. This is the
experiment that would settle whether DreamerV3's noise tolerance is the world model or just an
inductive bias. ~4.5 h per seed locally, at least 2 seeds.</li>
</ul>

<footer>
Regenerate: <code>./venv/bin/python scripts/analysis/presentation.py</code> for the figures,
<code>scripts/analysis/presentation_report.py</code> for this page. Task
<code>configs/target/chase_pursuit_big_v3.yaml</code>, scenario seed 900045.
</footer>

</div>
"""


if __name__ == "__main__":
    html = build()
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"wrote {OUT}  ({len(html) / 1024:.0f} KB)")
