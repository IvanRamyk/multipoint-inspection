"""Four images + a bare HTML that stacks them. No titles, no captions.

  1. success rate: PPO (non-recurrent) vs DreamerV3 (bars)
  2. steps to solve: PPO vs DreamerV3 (bars)
  3. success rate vs sensor noise: PPO vs DreamerV3 (lines)
  4. action change vs sensor noise: PPO vs DreamerV3 (lines)

    <venv>/bin/python scripts/analysis/perspective_set.py
"""
import base64
import csv
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from scripts.analysis.presentation import SIGMAS, CELLS, _cell, C_PPO, C_DRM  # noqa: E402

OUT = os.path.join(ROOT, "results", "perspective")

# ---- numbers, all traceable ------------------------------------------------
PPO_SUCCESS, DRM_SUCCESS = 98, 99          # EXPERIMENTS.md E8 / E6 (non-recurrent PPO)
PPO_STEPS, DRM_STEPS = 1_031_000, 64_000   # steps to >=90% (perspective_set probe)
PPO_TAGS = ["ppo", "ppo-s4", "ppo-lrd-s2", "ppo-lrd-s4"]   # all non-recurrent
DRM_TAGS = ["drm", "drm-316k"]


def _col(tag, col):
    p = os.path.join(CELLS, tag, "eval.csv")
    if not os.path.exists(p):
        return float("nan")
    rows = list(csv.DictReader(open(p)))
    try:
        return float(rows[-1][col])
    except (KeyError, ValueError, IndexError):
        return float("nan")


def _style():
    plt.rcParams.update({"font.size": 14, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.facecolor": "white",
                         "savefig.facecolor": "white", "legend.frameon": False})


def fig_success():
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.bar(["PPO", "DreamerV3"], [PPO_SUCCESS, DRM_SUCCESS],
           color=[C_PPO, C_DRM], width=0.6)
    for i, v in enumerate([PPO_SUCCESS, DRM_SUCCESS]):
        ax.text(i, v + 1.5, f"{v}%", ha="center", fontsize=16, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("success rate (%)")
    fig.tight_layout()
    return fig


def fig_steps():
    fig, ax = plt.subplots(figsize=(6.0, 5.0))
    ax.bar(["PPO", "DreamerV3"], [PPO_STEPS, DRM_STEPS],
           color=[C_PPO, C_DRM], width=0.6)
    for i, v in enumerate([PPO_STEPS, DRM_STEPS]):
        lab = f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.0f}k"
        ax.text(i, v + 0.02 * PPO_STEPS, lab, ha="center", fontsize=16,
                fontweight="bold")
    ax.set_ylim(0, PPO_STEPS * 1.15)
    ax.set_ylabel("steps to solve")
    fig.tight_layout()
    return fig


def _noise_series(col, ppo0=None, drm0=None):
    nz = [s for s in SIGMAS if s != 0.0]
    ppo = [np.nanmean([_col(f"{t}_tp{s}", col) for t in PPO_TAGS]) for s in nz]
    drm = [np.nanmean([_col(f"{t}_tp{s}", col) for t in DRM_TAGS]) for s in nz]
    xs = nz
    if ppo0 is not None:
        xs = [0.0] + nz
        ppo = [ppo0] + ppo
        drm = [drm0] + drm
    return xs, ppo, drm


def fig_success_noise():
    xs, ppo, drm = _noise_series("capture_rate", PPO_SUCCESS / 100, DRM_SUCCESS / 100)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(xs, [100 * v for v in ppo], "-o", color=C_PPO, lw=2.6, ms=6, label="PPO")
    ax.plot(xs, [100 * v for v in drm], "-o", color=C_DRM, lw=2.6, ms=6, label="DreamerV3")
    ax.set_xlabel("sensor noise (m)")
    ax.set_ylabel("success rate (%)")
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(-3, 105)
    ax.legend(loc="lower left")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def fig_action_noise():
    xs, ppo, drm = _noise_series("mean_action_change_mean")
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    ax.plot(xs, ppo, "-o", color=C_PPO, lw=2.6, ms=6, label="PPO")
    ax.plot(xs, drm, "-o", color=C_DRM, lw=2.6, ms=6, label="DreamerV3")
    ax.set_xlabel("sensor noise (m)")
    ax.set_ylabel("action change")
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.legend(loc="upper left")
    ax.grid(alpha=0.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig


def main():
    _style()
    os.makedirs(OUT, exist_ok=True)
    files = []
    for name, fn in (("1_success.png", fig_success),
                     ("2_steps.png", fig_steps),
                     ("3_success_noise.png", fig_success_noise),
                     ("4_action_noise.png", fig_action_noise)):
        f = fn()
        p = os.path.join(OUT, name)
        f.savefig(p, dpi=160, bbox_inches="tight")
        plt.close(f)
        files.append(p)
        print("wrote", p)

    imgs = "\n".join(
        f'<img src="data:image/png;base64,{base64.b64encode(open(p,"rb").read()).decode()}">'
        for p in files)

    inp = ["position x", "position y", "position z",
           "velocity x", "velocity y", "velocity z",
           "wind x", "wind y", "wind z",
           "target relative position x", "target relative position y",
           "target relative position z",
           "target velocity x", "target velocity y", "target velocity z"]
    out = ["desired velocity x", "desired velocity y", "desired velocity z"]
    params = (
        '<div class="p">'
        f'<h3>INPUT ({len(inp)})</h3><ol>' + "".join(f"<li>{x}</li>" for x in inp) + "</ol>"
        f'<h3>OUTPUT ({len(out)})</h3><ol>' + "".join(f"<li>{x}</li>" for x in out) + "</ol>"
        "</div>")

    # Illustrative clips (relative links; play when opened from results/perspective/).
    # Prefer the 3D versions when present, fall back to the 2D top-down.
    clips = []
    for base in ("v1_ppo", "v2_dreamer", "v3_noise_ppo_vs_dreamer"):
        for cand in (f"{base}_3d.mp4", f"{base}.mp4"):
            if os.path.exists(os.path.join(OUT, cand)):
                clips.append(cand)
                break
    vids = "\n".join(f'<video src="{c}" controls loop muted playsinline></video>'
                     for c in clips)

    html = ("<!DOCTYPE html><meta charset=utf-8>"
            "<style>body{margin:0;background:#fff;text-align:center;"
            "font-family:-apple-system,Helvetica,Arial,sans-serif}"
            "img,video{display:block;margin:0 auto;max-width:720px;width:100%}"
            "video[src*='noise']{max-width:1000px}"
            ".p{max-width:720px;margin:24px auto;text-align:left}"
            ".p h3{font-size:15px;color:#444;margin:14px 0 4px}"
            ".p ol{margin:0;padding-left:22px}.p li{line-height:1.5}</style>\n"
            + params + "\n" + imgs + "\n" + vids + "\n")
    hp = os.path.join(OUT, "index.html")
    open(hp, "w").write(html)
    print("wrote", hp)


if __name__ == "__main__":
    main()
