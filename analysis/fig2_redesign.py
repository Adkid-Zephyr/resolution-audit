#!/usr/bin/env python3
"""Fig 2 redesign v2 — high-information solve matrix (SWE-bench Verified, top-10).

Single axes: [compressed 285 all-solved block | 164 informative matrix | 51 none block]
Top heat strip: solve count across ALL 134 submissions (difficulty gradient).
Dashed split between ranks 8/9 = tier-1/tier-2 boundary.
Numbers: analysis/p0_output.txt (285/51/164), p6 tiers (8/12/10).
Fonts sized for >=6pt effective at LNCS text width.
"""
import json, glob, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.colors as mcolors
import numpy as np

BASE = os.path.join(os.path.dirname(__file__), "..", "data", "experiments",
                    "evaluation", "verified")

subs = {}
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    name = f.split(os.sep)[-3]
    subs[name] = set(json.load(open(f)).get("resolved", []))

universe = set()
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    d = json.load(open(f))
    for k in ("resolved", "no_generation", "no_logs"):
        universe |= set(d.get(k, []))
universe = sorted(universe)
N = len(universe)

ranked = sorted(subs.items(), key=lambda kv: -len(kv[1]))
K = 10
top = ranked[:K]
top_sets = [s for _, s in top]

cnt10  = {t: sum(1 for s in top_sets if t in s) for t in universe}
cnt134 = {t: sum(1 for s in subs.values() if t in s) for t in universe}

n_all  = sum(1 for t in universe if cnt10[t] == K)
n_none = sum(1 for t in universe if cnt10[t] == 0)
informative = [t for t in universe if 0 < cnt10[t] < K]
informative.sort(key=lambda t: (-cnt10[t], -cnt134[t]))
assert (n_all, n_none, len(informative)) == (285, 51, 164)
scores = [len(s) for _, s in top]

NAVY, LIGHT, GRAYB = "#1E3A5F", "#dfeaf6", "#e8e4dc"
INK, MUT, EDGE, RED = "#1f1f1f", "#5a5a5a", "#c9cdd3", "#a65755"
LW, RW = 10, 6          # compressed block widths (in instance units)
W = len(informative)    # 164

fig = plt.figure(figsize=(7.2, 3.7), dpi=300)
gs = fig.add_gridspec(2, 1, height_ratios=[0.5, 5.2], hspace=0.04,
                      left=0.105, right=0.965, top=0.84, bottom=0.235)

heat_cmap = mcolors.LinearSegmentedColormap.from_list("heat", ["#f4f7fb", "#3b6fd4"])

# ---- top heat strip (all-134 solve counts) ----
axh = fig.add_subplot(gs[0])
strip = np.full((1, LW), 0.85)                      # left: mostly solved (flat)
mid   = np.array([[cnt134[t] / 134 for t in informative]])
stripr = np.full((1, RW), 0.06)                     # right: rarely solved (flat)
heat = np.concatenate([strip, mid, stripr], axis=1)
axh.imshow(heat, aspect="auto", cmap=heat_cmap, vmin=0, vmax=1,
           extent=[-LW, W + RW, 0, 1])
axh.set_xticks([]); axh.set_yticks([])
axh.set_xlim(-LW, W + RW)
for sp in axh.spines.values():
    sp.set_visible(True); sp.set_color(EDGE); sp.set_linewidth(0.7)
axh.text(-LW - 1, 0.5, "of 134", fontsize=8.5, color=MUT,
         ha="right", va="center")

# ---- main matrix ----
ax = fig.add_subplot(gs[1])
M = np.array([[1.0 if t in s else 0.0 for t in informative] for _, s in top])
cmap = mcolors.ListedColormap(["#ffffff", NAVY])
ax.imshow(M, aspect="auto", cmap=cmap, interpolation="nearest",
          extent=[0, W, K, 0])
ax.add_patch(Rectangle((-LW, 0), LW, K, fc=LIGHT, ec="none", zorder=1))
ax.add_patch(Rectangle((W, 0), RW, K, fc=GRAYB, ec="none", zorder=1))
ax.set_xlim(-LW, W + RW + 5); ax.set_ylim(K, 0)
ax.set_yticks(np.arange(K) + 0.5)
ax.set_yticklabels([f"{i+1}" for i in range(K)], fontsize=9, color=INK)
ax.set_xticks([])
for sp in ax.spines.values():
    sp.set_visible(True); sp.set_color(EDGE); sp.set_linewidth(0.7)

# tier boundary
ax.axhline(8, color=RED, lw=1.6, ls=(0, (4, 2)), zorder=5)
ax.text(-LW/2, 8.4, "tier 1 | tier 2", fontsize=8, color=RED, ha="center", va="center", rotation=90, zorder=6)

# block annotations on x axis
ax.text(-LW/2, K + 1.2, f"{n_all} solved\nby all 10", fontsize=8, color=INK,
        ha="center", va="top", linespacing=1.25)
ax.text(W/2, K + 1.2, f"{W} informative instances\n(sorted by top-10 solve count)",
        fontsize=8, color=INK, ha="center", va="top", linespacing=1.25)
ax.text(W + RW/2, K + 1.2, f"{n_none}\nby none", fontsize=8, color=INK,
        ha="center", va="top", linespacing=1.25)

# score labels on right edge
for i, sc in enumerate(scores):
    ax.text(W + RW + 1, i + 0.5, f"{sc}", fontsize=8, color=MUT, va="center")

fig.text(0.065, 0.945, "Every informative instance, and how hard it really is",
         fontsize=12.5, fontweight="bold", color=INK, ha="left")
fig.text(0.065, 0.885, "top-10 systems \u00d7 500 instances, SWE-bench Verified",
         fontsize=9, color=MUT, ha="left")

out = os.path.join(os.path.dirname(__file__), "..", "paper", "figures",
                   "fig2_solve_matrix.pdf")
fig.savefig(out, facecolor="white")
print("saved", out)
print(f"check: all={n_all} none={n_none} informative={W} scores={scores} N={N}")
