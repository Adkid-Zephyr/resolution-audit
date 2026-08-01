#!/usr/bin/env python3
"""P8 — figures v2: colour, LNCS-matched serif type, plus two new panels.

Changes from p7:
  * type    STIX Two Text (Times-metric serif) so figures read as part of the
            LNCS body text rather than as pasted-in artefacts
  * colour  the dataviz reference palette, validated with the skill's
            validate_palette.py (all checks PASS, light mode, 4 slots)
  * new     Fig 5  n_eff/n across FOUR public SWE-bench splits
            Fig 6  what retiring degenerate instances actually buys
"""
import glob, itertools, json, math, os, re
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "experiments", "evaluation")
FIG = os.path.join(HERE, "..", "paper", "figures")
os.makedirs(FIG, exist_ok=True)

# --- validated categorical palette (dataviz reference instance, light mode) ---
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, HAIR = "#0b0b0b", "#52514e", "#d8d8d6"
W = 4.6                                     # LNCS single-column text width

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIX Two Text", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "grid.linewidth": 0.4, "grid.linestyle": "-", "grid.color": HAIR,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8a88", "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.dpi": 200, "savefig.dpi": 600,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

SPLITS = ["verified", "lite", "multimodal", "test"]
LABEL = {"verified": "Verified", "lite": "Lite",
         "multimodal": "Multimodal", "test": "Test"}
COL = {"verified": BLUE, "lite": ORANGE, "multimodal": AQUA, "test": YELLOW}
MK = {"verified": "o", "lite": "s", "multimodal": "^", "test": "D"}


def load(split):
    """Some submissions store `resolved` as an integer count rather than the
    list of instance ids; those cannot support per-instance analysis and are
    skipped. The count of skipped submissions is itself reported in the paper."""
    subs, uni, skipped = {}, set(), 0
    for f in sorted(glob.glob(os.path.join(ROOT, split, "*", "results", "results.json"))):
        try:
            d = json.load(open(f))
        except Exception:
            skipped += 1
            continue
        if not isinstance(d.get("resolved"), list):
            skipped += 1
            continue
        subs[f.split(os.sep)[-3]] = set(d["resolved"])
        # keep the universe definition identical to p3/p6 so every number in
        # the paper agrees; the `test` split alone needs `generated` because its
        # results.json uses a different schema.
        keys = ("resolved", "no_generation", "no_logs")
        if split == "test":
            keys = keys + ("generated", "with_logs")
        for k in keys:
            v = d.get(k)
            if isinstance(v, list):
                uni |= set(v)
    return subs, sorted(uni), skipped


D = {}
for sp in SPLITS:
    s, t, sk = load(sp)
    if len(s) >= 5:
        D[sp] = {"S": s, "T": t, "N": len(t), "skipped": sk,
                 "R": sorted(s.items(), key=lambda kv: -len(kv[1]))}
res, TASKS, N = D["verified"]["S"], D["verified"]["T"], D["verified"]["N"]
RANKED = D["verified"]["R"]


def comp(sp, K):
    d = D[sp]
    nm = [n for n, _ in d["R"][:K]]
    c = Counter(sum(1 for n in nm if t in d["S"][n]) for t in d["T"])
    return c[K], d["N"] - c[K] - c[0], c[0]


def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar_p(a, b, universe=None):
    A, B = res[a], res[b]
    if universe is not None:
        A, B = A & universe, B & universe
    bo, co = len(A - B), len(B - A)
    m = bo + co
    return 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(bo, co), m))


print("=" * 72)
print("SPLIT COVERAGE (improvement item 1: 2 splits -> 4)")
print("=" * 72)
for sp in D:
    print(f"  {LABEL[sp]:<12} {len(D[sp]['S']):>4} usable, n={D[sp]['N']:>5}"
          f"   ({D[sp]['skipped']} skipped: `resolved` not a list)")

# ============================================================ FIG 2
K = 20
nm = [n for n, _ in RANKED[:K]]
M = np.array([[1 if t in res[x] else 0 for t in TASKS] for x in nm])
M = M[:, np.argsort(-M.sum(axis=0), kind="stable")]
cs = M.sum(axis=0)
n_all, n_none = int((cs == K).sum()), int((cs == 0).sum())
n_eff = N - n_all - n_none

RGB = np.ones(M.shape + (3,))
solved = np.array(matplotlib.colors.to_rgb(BLUE))
for j in range(N):
    if cs[j] == K:
        RGB[:, j, :] = np.array(matplotlib.colors.to_rgb("#c9d9ef"))
    elif cs[j] == 0:
        RGB[:, j, :] = np.array(matplotlib.colors.to_rgb("#f0efec"))
    else:
        RGB[:, j, :] = np.where(M[:, j][:, None] == 1, solved, np.ones(3))

fig, ax = plt.subplots(figsize=(W, 2.2))
ax.imshow(RGB, aspect="auto", interpolation="nearest", extent=[0, N, K, 0], zorder=2)
for x in (n_all, n_all + n_eff):
    ax.axvline(x, color=INK, lw=0.8, zorder=4)
ax.set_xlim(0, N); ax.set_ylim(K, 0)
ax.set_xlabel("the 500 instances, sorted by how many of the top 20 resolve them")
ax.set_ylabel("top-20 systems")
ax.set_yticks([0.5, 9.5, 19.5]); ax.set_yticklabels(["1", "10", "20"])
ax.grid(False)
for s in ax.spines.values():
    s.set_visible(True); s.set_linewidth(0.5)
for x0, x1, top, bot in ((0, n_all, "resolved by all 20", f"{n_all}"),
                         (n_all, n_all + n_eff, "$n_{eff}$ — the informative part", f"{n_eff}"),
                         (n_all + n_eff, N, "by none", f"{n_none}")):
    xc = (x0 + x1) / 2
    ax.annotate(top, xy=(xc, -1.05), ha="center", va="bottom", fontsize=7.2,
                fontweight="bold", color=INK, annotation_clip=False)
    ax.annotate(bot, xy=(xc, -0.25), ha="center", va="bottom", fontsize=6.6,
                color=MUTED, annotation_clip=False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(facecolor=BLUE, label="resolved"),
                   Patch(facecolor="white", edgecolor="#b8b8b6", lw=0.4, label="not resolved"),
                   Patch(facecolor="#c9d9ef", label="degenerate: all"),
                   Patch(facecolor="#f0efec", label="degenerate: none")],
          loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=4, frameon=False,
          handlelength=1.1, columnspacing=1.2, fontsize=6.6)
fig.savefig(os.path.join(FIG, "fig2_solve_matrix.pdf")); plt.close(fig)
print(f"\nfig2  all={n_all} n_eff={n_eff} none={n_none}")

# ============================================================ FIG 3
MT = re.compile(r"(claude|gpt|gemini|o[134]\b|qwen|deepseek|glm|kimi|llama|doubao|"
                r"devstral|nova|sonnet|opus|haiku|mini|seed|swe-llama)", re.I)


def norm_model(m):
    m = str(m).strip().lower()
    if m.startswith("http"):
        return None
    m = m.split("/")[-1]
    m = re.sub(r"-20\d{6}$", "", m); m = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", m)
    for a, b in (("claude-3.5-", "claude-3-5-"), ("claude-3.7-", "claude-3-7-"),
                 ("claude-sonnet-4-5", "claude-4-5-sonnet"),
                 ("claude-opus-4-5", "claude-4-5-opus"),
                 ("claude-sonnet-4", "claude-4-sonnet"),
                 ("claude-opus-4", "claude-4-opus")):
        m = m.replace(a, b)
    return re.sub(r"-preview$", "", m)


def scaf(sub):
    base = sub.split("_", 1)[1] if "_" in sub else sub
    keep = []
    for p in re.split(r"[_-]", base):
        if MT.search(p):
            break
        keep.append(p)
    s = "-".join(keep).lower() if keep else base.lower()
    return re.sub(r"-?v?\d+(\.\d+)*$", "", s) or s


cells = defaultdict(list)
for f in sorted(glob.glob(os.path.join(ROOT, "verified", "*", "metadata.yaml"))):
    sub = f.split(os.sep)[-2]
    if sub not in res:
        continue
    try:
        y = yaml.safe_load(open(f)) or {}
    except Exception:
        continue
    ms = (y.get("tags") or {}).get("model") or []
    if isinstance(ms, list) and len(ms) == 1:
        m = norm_model(ms[0])
        if m:
            cells[(scaf(sub), m)].append(sub)


def cell(s, m):
    v = [len(res[x]) for x in cells[(s, m)]]
    return sum(v) / len(v)


PAN = [("agentless", "epam-ai-run", "claude-3-5-sonnet", "gpt-4o"),
       ("autocoderover", "epam-ai-run", "claude-3-5-sonnet", "gpt-4o"),
       ("epam-ai-run", "sweagent", "claude-3-5-sonnet", "claude-4-sonnet"),
       ("epam-ai-run", "sweagent", "claude-3-5-sonnet", "gpt-4o"),
       ("epam-ai-run", "sweagent", "claude-4-sonnet", "gpt-4o")]
PAN = [p for p in PAN if all((p[0], m) in cells and (p[1], m) in cells for m in p[2:])]

fig, axes = plt.subplots(1, len(PAN), figsize=(W, 1.9))
for ax, (s1, s2, m1, m2) in zip(axes, PAN):
    for sc, col, mk in ((s1, BLUE, "o"), (s2, ORANGE, "s")):
        ax.plot([0, 1], [cell(sc, m1), cell(sc, m2)], "-", marker=mk, color=col,
                lw=1.6, ms=4.6, markeredgecolor="white", markeredgewidth=0.7, zorder=3)
    d1 = cell(s1, m1) - cell(s2, m1); d2 = cell(s1, m2) - cell(s2, m2)
    cross = (d1 > 0) != (d2 > 0)
    lo = min(cell(s1, m1), cell(s2, m1), cell(s1, m2), cell(s2, m2))
    hi = max(cell(s1, m1), cell(s2, m1), cell(s1, m2), cell(s2, m2))
    pad = (hi - lo) * 0.10 + 3
    ax.set_ylim(lo - pad, hi + pad * 3.6); ax.set_xlim(-0.42, 1.42)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([m1.replace("claude-", "cl-").replace("-sonnet", "-son"),
                        m2.replace("claude-", "cl-").replace("-sonnet", "-son")],
                       rotation=22, ha="right", fontsize=6.2)
    ax.set_title(f"{s1[:11]}\nvs {s2[:11]}", fontsize=6.6, pad=2.5, linespacing=1.15)
    ax.tick_params(axis="y", labelsize=6.2); ax.grid(axis="y")
    # Bootstrap the SAME quantity that is plotted: the cell-mean interaction.
    # Each resample recomputes every cell's mean over the resampled instances,
    # so the point estimate necessarily lies inside its own interval.
    import random as _r
    _r.seed(20260730)
    grp = {k: [res[x] for x in cells[k]] for k in ((s1, m1), (s2, m1), (s1, m2), (s2, m2))}
    bs = []
    for _ in range(2000):
        smp = [TASKS[_r.randrange(N)] for _ in range(N)]
        mu = {k: sum(sum(1 for t in smp if t in st) for st in v) / len(v)
              for k, v in grp.items()}
        bs.append((mu[(s1, m1)] - mu[(s2, m1)]) - (mu[(s1, m2)] - mu[(s2, m2)]))
    bs.sort()
    lo95, hi95 = bs[50], bs[1949]
    ax.annotate(("reversal" if cross else "same order")
                + f"\n$\\Delta\\Delta={d1-d2:+.0f}$\n[{lo95:+.0f}, {hi95:+.0f}]",
                xy=(0.5, 0.985), xycoords="axes fraction", fontsize=5.9,
                ha="center", va="top", fontweight="bold" if cross else "normal",
                color=ORANGE if cross else MUTED, linespacing=1.15)
axes[0].set_ylabel("resolved / 500", fontsize=7)
fig.suptitle("cell = mean of 1-3 submissions;  bracket = 95% bootstrap CI "
             "of the interaction ($n=500$ instances)", fontsize=6.4, y=1.06, color=MUTED)
fig.subplots_adjust(wspace=0.6)
fig.savefig(os.path.join(FIG, "fig3_interaction.pdf")); plt.close(fig)
print(f"fig3  {len(PAN)} panels")

# ============================================================ FIG 4
top30 = RANKED[:30]
tiers, cur = [], [top30[0]]
for n2, r2 in top30[1:]:
    if mcnemar_p(cur[0][0], n2) < 0.05:
        tiers.append(cur); cur = [(n2, r2)]
    else:
        cur.append((n2, r2))
tiers.append(cur)

fig, ax = plt.subplots(figsize=(W, 2.85))
y = 0
TCOL = [BLUE, ORANGE, AQUA]
for ti, t in enumerate(tiers):
    y0, y1 = y - 0.5, y + len(t) - 0.5
    ax.axhspan(y0, y1, color=TCOL[ti % 3], alpha=0.085, zorder=1)
    ax.text(401.5, (y0 + y1) / 2, f"Tier {ti+1}", fontsize=7.4, fontweight="bold",
            ha="right", va="center", color=TCOL[ti % 3], zorder=6)
    for n2, r2 in t:
        peers = [len(r3) for n3, r3 in top30 if mcnemar_p(n2, n3) >= 0.05]
        ax.plot([min(peers), max(peers)], [y, y], "-", color=TCOL[ti % 3],
                alpha=0.45, lw=2.4, solid_capstyle="butt", zorder=3)
        ax.plot([len(r2)], [y], "o", color=TCOL[ti % 3], ms=3.9,
                markeredgecolor="white", markeredgewidth=0.6, zorder=4)
        y += 1
ax.set_ylim(y - 0.5, -0.5); ax.set_xlim(344, 403)
ax.set_yticks(range(0, y, 2)); ax.set_yticklabels([str(i + 1) for i in range(0, y, 2)], fontsize=6.6)
ax.set_ylabel("leaderboard rank"); ax.set_xlabel("instances resolved / 500")
ax.grid(axis="x")
ax.set_title("bar $=$ scores this entry is NOT separable from ($p\\geq.05$)",
             fontsize=7.4, pad=4)
fig.savefig(os.path.join(FIG, "fig4_tiers.pdf")); plt.close(fig)
print(f"fig4  {len(tiers)} tiers")

# ============================================================ FIG 5 (new)
fig, ax = plt.subplots(figsize=(W, 2.05))
KS = [2, 3, 5, 10, 20, 30, 50]
print("\nfig5  n_eff/n by split")
for sp in D:
    ks = [k for k in KS if k <= len(D[sp]["R"])]
    ys = [comp(sp, k)[1] / D[sp]["N"] for k in ks]
    ax.plot(ks, ys, "-", marker=MK[sp], color=COL[sp], lw=1.6, ms=4.4,
            markeredgecolor="white", markeredgewidth=0.6,
            label=f"{LABEL[sp]} ($n$={D[sp]['N']}, {len(D[sp]['S'])} subs)")
    print(f"   {LABEL[sp]:<12} " + "  ".join(f"K={k}:{v:.2f}" for k, v in zip(ks, ys)))
ax.set_xscale("log"); ax.set_xticks(KS); ax.set_xticklabels([str(k) for k in KS])
ax.set_xlabel("size of comparison set (systems, log scale)")
ax.set_ylabel("$n_{eff}\\,/\\,n$")
ax.set_ylim(0, 1.02)
ax.legend(frameon=False, loc="upper left", handlelength=1.6, borderaxespad=0.3)
fig.savefig(os.path.join(FIG, "fig5_splits.pdf")); plt.close(fig)

# ============================================================ FIG 6 (new)
# What does retiring degenerate instances actually buy? Scores spread out, but
# the paired tests are unchanged -- they already ignore degenerate instances.
keep = set(np.array(TASKS)[np.array([0 < sum(1 for x in nm if t in res[x]) < K
                                     for t in TASKS])])
full = [(n2, len(r2) / N) for n2, r2 in top30]
retd = [(n2, len(res[n2] & keep) / len(keep)) for n2, _ in top30]
sig_full = sum(1 for i in range(29) if mcnemar_p(top30[i][0], top30[i + 1][0]) < 0.05)
sig_ret = sum(1 for i in range(29)
              if mcnemar_p(top30[i][0], top30[i + 1][0], keep) < 0.05)

fig, ax = plt.subplots(figsize=(W, 1.95))
for i in range(30):
    ax.plot([0, 1], [full[i][1] * 100, retd[i][1] * 100], "-",
            color=BLUE, alpha=0.5, lw=0.9, zorder=2)
ax.plot([0] * 30, [v * 100 for _, v in full], "o", color=BLUE, ms=3.4,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3)
ax.plot([1] * 30, [v * 100 for _, v in retd], "o", color=ORANGE, ms=3.4,
        markeredgecolor="white", markeredgewidth=0.5, zorder=3)
ax.set_xlim(-0.28, 1.55); ax.set_xticks([0, 1])
ax.set_xticklabels([f"all {N} instances", f"degenerate retired ({len(keep)})"])
ax.set_ylabel("score (%)")
ax.grid(axis="y")
fv = [v * 100 for _, v in full]; rv = [v * 100 for _, v in retd]
ax.annotate(f"spread {max(fv)-min(fv):.1f} pp", xy=(0, (max(fv)+min(fv))/2),
            xytext=(-0.26, (max(fv)+min(fv))/2), fontsize=7, color=BLUE,
            ha="left", va="center")
ax.annotate(f"spread {max(rv)-min(rv):.1f} pp", xy=(1, (max(rv)+min(rv))/2),
            xytext=(1.07, (max(rv)+min(rv))/2), fontsize=7, color=ORANGE,
            ha="left", va="center")
ax.set_title(f"retiring degenerate instances widens the scale but changes nothing\n"
             f"statistically: separable adjacent pairs {sig_full}/29 $\\rightarrow$ {sig_ret}/29",
             fontsize=7.2, pad=4, linespacing=1.3)
fig.savefig(os.path.join(FIG, "fig6_retirement.pdf")); plt.close(fig)
print(f"\nfig6  spread {(full[0][1]-full[-1][1])*100:.1f}pp -> "
      f"{(retd[0][1]-retd[-1][1])*100:.1f}pp;  separable {sig_full}/29 -> {sig_ret}/29")
print("\nall figures written to paper/figures/")
