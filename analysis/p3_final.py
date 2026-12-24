#!/usr/bin/env python3
"""P3 — canonical numbers + publication figures for the paper.

Every number quoted in the paper must come from this script's stdout.
Figures are greyscale-safe (LNCS is often printed in B&W): identity is carried
by fill lightness + hatch on bars, and by line style + marker on lines, never
by hue alone. Single-column LNCS text width is ~117mm = 4.6in.
"""
import json, glob, math, os, random
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

random.seed(20260730)
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- style
W = 4.6  # LNCS single-column width, inches
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "axes.linewidth": 0.5,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "grid.linewidth": 0.4,
    "grid.linestyle": "-",          # solid hairline grid, never dashed
    "grid.color": "#d9d9d9",
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 200,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
})
# greyscale-safe part-to-whole steps, light -> dark, + hatch for print
SEG = [("#f0f0f0", "///"), ("#8c8c8c", ""), ("#2b2b2b", "")]
INK, MUTED = "#1a1a1a", "#6e6e6e"


# ---------------------------------------------------------------- data
def load(split):
    base = os.path.join(HERE, "..", "data", "experiments", "evaluation", split)
    subs, uni = {}, set()
    for f in sorted(glob.glob(os.path.join(base, "*", "results", "results.json"))):
        d = json.load(open(f))
        subs[f.split(os.sep)[-3]] = set(d.get("resolved", []))
        for k in ("resolved", "no_generation", "no_logs", "generated"):
            uni |= set(d.get(k, []))
    return subs, sorted(uni)


DATA = {}
for sp in ("verified", "lite"):
    S, T = load(sp)
    DATA[sp] = {"S": S, "T": T, "N": len(T),
                "R": sorted(S.items(), key=lambda kv: -len(kv[1]))}


def composition(sp, K):
    """observed (all, neff, none) and independence-null expectation."""
    d = DATA[sp]
    names = [n for n, _ in d["R"][:K]]
    c = Counter(sum(1 for n in names if t in d["S"][n]) for t in d["T"])
    o_all, o_none = c[K], c[0]
    ps = [len(d["S"][n]) / d["N"] for n in names]
    e_all = d["N"] * math.prod(ps)
    e_none = d["N"] * math.prod(1 - p for p in ps)
    return (o_all, d["N"] - o_all - o_none, o_none), (e_all, d["N"] - e_all - e_none, e_none)


def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))


def mcnemar(sp, a, b):
    S = DATA[sp]["S"]
    bo, co = len(S[a] - S[b]), len(S[b] - S[a])
    m = bo + co
    p = 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(bo, co), m))
    return bo, co, m, p


def kr20(sp, K):
    d = DATA[sp]
    names = [n for n, _ in d["R"][:K]]
    used = [p for p in (sum(1 for n in names if t in d["S"][n]) / K for t in d["T"]) ]
    k = len(used)
    tot = [len(d["S"][n]) for n in names]
    mt = sum(tot) / K
    var = sum((x - mt) ** 2 for x in tot) / K
    if k < 2 or var <= 0:
        return float("nan")
    return (k / (k - 1)) * (1 - sum(p * (1 - p) for p in used) / var)


# ================================================================ numbers
print("=" * 74)
print("CANONICAL NUMBERS  (every paper claim must trace to this output)")
print("=" * 74)
for sp in ("verified", "lite"):
    d = DATA[sp]
    print(f"\n[{sp}]  submissions={len(d['S'])}  N={d['N']}  "
          f"best={len(d['R'][0][1])}  top10 mean="
          f"{sum(len(r) for _, r in d['R'][:10]) / 10 / d['N'] * 100:.1f}%")
    print(f"  {'K':>4}{'all':>7}{'null':>9}{'none':>7}{'null':>11}"
          f"{'n_eff':>8}{'n_eff/n':>9}{'null n/n':>10}{'KR-20':>8}")
    for K in (2, 5, 10, 20, 30, 50, len(d["R"])):
        if K > len(d["R"]):
            continue
        (oa, on_, oz), (ea, en_, ez) = composition(sp, K)
        print(f"  {K:>4}{oa:>7}{ea:>9.1f}{oz:>7}{ez:>11.2g}"
              f"{on_:>8}{on_/d['N']:>9.2f}{en_/d['N']:>10.2f}{kr20(sp,K):>8.3f}")

print("\n" + "=" * 74)
print("ADJACENT-RANK RESOLUTION (McNemar exact, top-30)")
print("=" * 74)
ADJ = {}
for sp in ("verified", "lite"):
    d = DATA[sp]
    rows = []
    for i in range(min(29, len(d["R"]) - 1)):
        a, b = d["R"][i][0], d["R"][i + 1][0]
        bo, co, m, p = mcnemar(sp, a, b)
        rows.append({"gap": len(d["S"][a]) - len(d["S"][b]), "m": m, "p": p,
                     "minsig": 1.959964 * math.sqrt(m)})
    ADJ[sp] = rows
    sig = sum(1 for r in rows if r["p"] < 0.05)
    gaps = sorted(r["gap"] for r in rows)
    print(f"  [{sp}] {len(rows)} adjacent pairs | distinguishable p<.05: {sig} "
          f"({sig/len(rows)*100:.0f}%) | median gap {gaps[len(gaps)//2]} tasks | "
          f"median discordance {sorted(r['m'] for r in rows)[len(rows)//2]}")

print("\n" + "=" * 74)
print("SATURATION BY COHORT (verified, top-10 within cohort)")
print("=" * 74)
by_year = defaultdict(list)
for n in DATA["verified"]["S"]:
    by_year[n[:4]].append(n)
for y in sorted(by_year):
    grp = sorted(by_year[y], key=lambda n: -len(DATA["verified"]["S"][n]))[:10]
    if len(grp) < 3:
        continue
    d = DATA["verified"]
    c = Counter(sum(1 for n in grp if t in d["S"][n]) for t in d["T"])
    ne = d["N"] - c[len(grp)] - c[0]
    print(f"  {y}: subs={len(by_year[y]):>3} best={len(d['S'][grp[0]]):>3} "
          f"all-solve={c[len(grp)]:>3} n_eff={ne:>3} ({ne/d['N']:.2f})")

# ================================================================ FIG 1
# Job: part-to-whole, observed vs null -> stacked horizontal bars.
fig, axes = plt.subplots(1, 2, figsize=(W, 2.15), sharey=True)
ROWS = [(20, "obs"), (20, "ind."), (10, "obs"), (10, "ind."), (5, "obs"), (5, "ind.")]
for ax, sp in zip(axes, ("verified", "lite")):
    N = DATA[sp]["N"]
    y = np.arange(len(ROWS))
    left = np.zeros(len(ROWS))
    vals3 = []
    for K, kind in ROWS:
        o, e = composition(sp, K)
        vals3.append(o if kind == "obs" else e)
    for si, (col, hatch) in enumerate(SEG):
        v = np.array([r[si] for r in vals3]) / N * 100
        ax.barh(y, v, height=0.62, left=left, color=col, hatch=hatch,
                edgecolor="white", linewidth=0.8)
        left += v
    ax.set_xlim(0, 100)
    ax.set_xlabel("share of tasks (%)")
    ax.set_title(f"SWE-bench {sp.capitalize()} (N={N})", pad=3)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(np.arange(len(ROWS)))
axes[0].set_yticklabels([f"top-{K}  {kind}" for K, kind in ROWS])
axes[0].invert_yaxis()
handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="white", linewidth=0.8)
           for c, h in SEG]
fig.legend(handles, ["solved by all", "discriminating ($n_{eff}$)", "solved by none"],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.13))
fig.subplots_adjust(bottom=0.30, wspace=0.10)
fig.savefig(os.path.join(FIG, "fig1_composition_vs_null.pdf"))
plt.close(fig)

# ================================================================ FIG 2
# Two observed lines, direct-labeled; the two independence nulls collapse into a
# single shaded band (they bracket each other) -> 2 series instead of 4, no legend box.
fig, ax = plt.subplots(figsize=(W, 2.0))
STY = {"verified": ("o", "-"), "lite": ("s", "--")}
Ks = [2, 3, 5, 10, 20, 30, 50]
nulls = {sp: [composition(sp, k)[1][1] / DATA[sp]["N"] for k in Ks] for sp in ("verified", "lite")}
ax.fill_between(Ks, nulls["verified"], nulls["lite"], color="#e8e8e8", zorder=1)
ax.plot(Ks, nulls["verified"], "-", color="#a8a8a8", lw=0.9, zorder=2)
ax.plot(Ks, nulls["lite"], "-", color="#a8a8a8", lw=0.9, zorder=2)
ax.text(3.05, 0.80, "independence null\n(both benchmarks)", fontsize=6.8,
        color=MUTED, ha="left", va="center", linespacing=1.25)
for sp in ("verified", "lite"):
    obs = [composition(sp, k)[0][1] / DATA[sp]["N"] for k in Ks]
    m, ls = STY[sp]
    ax.plot(Ks, obs, ls, marker=m, color=INK, lw=1.5, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.6, zorder=3)
    ax.annotate(f"observed\n{sp.capitalize()}", xy=(50, obs[-1]), xytext=(54, obs[-1]),
                fontsize=7, color=INK, va="center", ha="left", linespacing=1.2)
ax.annotate("0.33", xy=(10, 0.328), xytext=(10, 0.13), fontsize=7, color=INK,
            ha="center", arrowprops=dict(arrowstyle="-", lw=0.5, color=MUTED))
ax.set_xscale("log")
ax.set_xticks(Ks)
ax.set_xticklabels([str(k) for k in Ks])
ax.set_xlim(1.85, 105)
ax.set_ylim(0, 1.06)
ax.set_xlabel("size of comparison set (systems, log scale)")
ax.set_ylabel("$n_{eff}\\,/\\,n$")
fig.savefig(os.path.join(FIG, "fig2_neff_collapse.pdf"))
plt.close(fig)

# ================================================================ FIG 3
fig, ax = plt.subplots(figsize=(W, 1.9))
rows = ADJ["verified"]
x = np.arange(1, len(rows) + 1)
ax.fill_between(x, 0, [r["minsig"] for r in rows], color="#ececec",
                label="gap required for $p<.05$ (McNemar)", zorder=1)
ax.plot(x, [r["minsig"] for r in rows], "-", color="#9a9a9a", lw=1.0, zorder=2)
ax.plot(x, [abs(r["gap"]) for r in rows], "o", color=INK, ms=4,
        markeredgecolor="white", markeredgewidth=0.6,
        label="observed gap", zorder=3)
ax.set_xlabel("adjacent leaderboard pair (rank $i$ vs $i{+}1$), SWE-bench Verified")
ax.set_ylabel("gap (tasks)")
ax.set_xlim(0.5, len(rows) + 0.5)
ax.set_ylim(0, max(r["minsig"] for r in rows) * 1.18)
ax.legend(frameon=False, loc="upper left", ncol=1)
ax.text(len(rows) * 0.52, max(r["minsig"] for r in rows) * 0.42,
        "every observed gap falls inside the\nresolution floor: 0 of 29 pairs separable",
        fontsize=7, color=INK, ha="left", va="center")
fig.savefig(os.path.join(FIG, "fig3_adjacent_resolution.pdf"))
plt.close(fig)

# ================================================================ FIG 4
fig, ax = plt.subplots(figsize=(W, 1.85))
KS4 = [5, 10, 20, 30, 50]
for sp in ("verified", "lite"):
    vals = [kr20(sp, k) for k in KS4]
    m, ls = STY[sp]
    ax.plot(KS4, vals, ls, marker=m, color=INK, lw=1.4, ms=4.5,
            markeredgecolor="white", markeredgewidth=0.6,
            label=f"{sp.capitalize()} (all {len(DATA[sp]['R'])} systems: "
                  f"{kr20(sp, len(DATA[sp]['R'])):.2f})")
for thr, lab in ((0.90, "0.90 — individual decisions"), (0.70, "0.70 — group research")):
    ax.axhline(thr, color="#9a9a9a", lw=0.7)
    ax.text(50, thr + 0.025, lab, fontsize=6.5, color=MUTED, va="bottom", ha="right")
ax.axhline(0, color="#c9c9c9", lw=0.6)
ax.set_xscale("log")
ax.set_xticks(KS4)
ax.set_xticklabels([str(k) for k in KS4])
ax.set_xlim(4.4, 57)
ax.set_xlabel("size of comparison set (systems, log scale)")
ax.set_ylabel("KR-20 reliability")
ax.set_ylim(-0.22, 1.06)
ax.legend(frameon=False, loc="lower right", ncol=1)
fig.savefig(os.path.join(FIG, "fig4_reliability.pdf"))
plt.close(fig)

print("\nfigures written to paper/figures/:")
for f in sorted(os.listdir(FIG)):
    print("   ", f)
