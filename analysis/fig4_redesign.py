#!/usr/bin/env python3
"""Fig 4 redesign v3 — retirement counterfactual as paired dot strips.

Two number lines (all 500 vs 209 informative), 30 tier-coloured dots each,
only the 3 swapped adjacent pairs connected. Verdict band at bottom.
Numbers recomputed from data; must match p8 (8.8 -> 18.7 pp, 3 swaps, 0/29).
"""
import json, glob, os, csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from math import comb

HERE = os.path.dirname(__file__)
BASE = os.path.join(HERE, "..", "data", "experiments", "evaluation", "verified")

subs = {}
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    subs[f.split(os.sep)[-3]] = set(json.load(open(f)).get("resolved", []))

universe = set()
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    d = json.load(open(f))
    for k in ("resolved", "no_generation", "no_logs", "generated"):
        universe |= set(d.get(k, []))
universe = sorted(universe)

ranked = sorted(subs.items(), key=lambda kv: -len(kv[1]))
top30, top20 = ranked[:30], ranked[:20]
cnt20 = {t: sum(1 for _, s in top20 if t in s) for t in universe}
info209 = {t for t in universe if 0 < cnt20[t] < 20}
assert len(info209) == 209

names30 = [n for n, _ in top30]
x500 = np.array([len(s) / 500 * 100 for _, s in top30])
x209 = np.array([len(s & info209) / 209 * 100 for _, s in top30])

tier_of = {}
with open(os.path.join(HERE, "..", "release", "tiers_verified_top30.csv")) as fh:
    for row in csv.DictReader(fh):
        tier_of[row["submission"]] = int(row["tier"])

order209 = np.argsort(-x209, kind="stable")
rank209 = np.empty(30, dtype=int); rank209[order209] = np.arange(30)
swaps = [i for i in range(29) if rank209[i] > rank209[i + 1]]

def adjacent_separable(instance_set):
    sig = 0
    sets = [subs[n] & instance_set if instance_set is not None else subs[n]
            for n in names30]
    for i in range(29):
        a, b = sets[i], sets[i + 1]
        m = len(a - b) + len(b - a)
        if m == 0: continue
        p = sum(comb(m, k) for k in range(min(len(a-b), len(b-a)) + 1)) / 2**m
        if min(1.0, 2 * p) < 0.05: sig += 1
    return sig

sep500, sep209 = adjacent_separable(None), adjacent_separable(info209)
assert (sep500, sep209, len(swaps)) == (0, 0, 3)

TIER_COL = {1: "#1E3A5F", 2: "#0F766E", 3: "#B45309"}
RED, INK, MUT = "#a65755", "#1f1f1f", "#5a5a5a"

Y500, Y209 = 1.0, 0.0
fig = plt.figure(figsize=(7.2, 3.5), dpi=300)
ax = fig.add_axes([0.205, 0.26, 0.76, 0.55])

# tie-nudged y offsets per row
def nudged(xs, y0):
    ys = []
    seen = {}
    for x in xs:
        k = round(x, 2)
        c = seen.get(k, 0)
        ys.append(y0 + (0.055 * ((c + 1) // 2) * (1 if c % 2 == 0 else -1)))
        seen[k] = c + 1
    return np.array(ys)

y500 = nudged(x500, Y500)
y209 = nudged(x209, Y209)

# row baselines
ax.axhline(Y500, color="#d8d4cc", lw=0.8, zorder=1)
ax.axhline(Y209, color="#d8d4cc", lw=0.8, zorder=1)

# swapped pairs: red X over the dots (no connectors)
for i in swaps:
    for j in (i, i + 1):
        ax.scatter([x500[j], x209[j]], [y500[j], y209[j]], marker="x", s=46,
                   color=RED, lw=2.0, zorder=5)

for i in range(30):
    col = TIER_COL.get(tier_of.get(names30[i], 0), "#888")
    ax.scatter([x500[i]], [y500[i]], s=34, color=col, zorder=4, edgecolor="white", lw=0.6)
    ax.scatter([x209[i]], [y209[i]], s=34, color=col, zorder=4, edgecolor="white", lw=0.6)

# spread brackets
for y, xs, lab in [(Y500, x500, f"{x500.max()-x500.min():.1f} pp"),
                   (Y209, x209, f"{x209.max()-x209.min():.1f} pp")]:
    ax.annotate("", xy=(xs.min(), y - 0.30), xytext=(xs.max(), y - 0.30),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=1.1))
    ax.text((xs.min() + xs.max()) / 2, y - 0.37, lab, fontsize=9, color=INK,
            ha="center", va="top", fontweight="bold")

ax.set_xlim(49, 82); ax.set_ylim(-0.55, 1.55)
ax.set_yticks([Y209, Y500])
ax.set_yticklabels(["209 informative", "all 500 instances"], fontsize=10,
                   color=INK, fontweight="bold")
ax.tick_params(axis="y", length=0, pad=6)
ax.set_xlabel("score (% of own scale)", fontsize=9.5, color=INK)
ax.tick_params(axis="x", labelsize=9, colors=MUT)
for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)

handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=TIER_COL[k],
                      markersize=8, label=f"tier {k}") for k in (1, 2, 3)]
handles.append(plt.Line2D([0], [0], marker="x", color=RED, lw=0, markersize=8,
                          markeredgewidth=2, label="rank swap"))
ax.legend(handles=handles, loc="lower right", fontsize=8.5, frameon=False,
          ncols=4, bbox_to_anchor=(1.0, 1.04), columnspacing=1.1, handletextpad=0.4)

fig.text(0.075, 0.10,
         f"adjacent separable (McNemar): {sep500}/29 \u2192 {sep209}/29"
         f"    \u00b7    spread {x500.max()-x500.min():.1f} \u2192 {x209.max()-x209.min():.1f} pp"
         f"    \u00b7    {len(swaps)} rank swaps",
         fontsize=9.5, color=INK, fontweight="bold")
fig.text(0.075, 0.035, "retirement buys scale, not resolution",
         fontsize=9.5, color=MUT)

out = os.path.join(HERE, "..", "paper", "figures", "fig6_retirement.pdf")
fig.savefig(out, facecolor="white")
print("saved", out)
print(f"spreads {x500.max()-x500.min():.1f} -> {x209.max()-x209.min():.1f} pp, "
      f"swaps {swaps}, separable {sep500}/{sep209}")
