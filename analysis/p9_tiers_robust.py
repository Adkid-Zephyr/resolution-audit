#!/usr/bin/env python3
"""P9 — robustness of the tier partition.

Two attacks a reviewer will make on Section 5:
  (a) "You ran 29 sequential tests at alpha=.05 with no multiple-comparison
       correction."
  (b) "Your tiers depend on the linkage rule you happened to pick."

Both are answered here. The direction matters: correction can only REMOVE
separations, so the reported tier count is an upper bound on separability.
"""
import glob, itertools, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "experiments", "evaluation", "verified")

res = {}
for f in sorted(glob.glob(os.path.join(ROOT, "*", "results", "results.json"))):
    d = json.load(open(f))
    if isinstance(d.get("resolved"), list):
        res[f.split(os.sep)[-3]] = set(d["resolved"])
RANKED = sorted(res.items(), key=lambda kv: -len(kv[1]))
TOP = RANKED[:30]
NAMES = [n for n, _ in TOP]


def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar(a, b):
    bo, co = len(res[a] - res[b]), len(res[b] - res[a])
    m = bo + co
    return 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(bo, co), m))


# ---------------------------------------------------- all pairwise p-values
pairs = list(itertools.combinations(NAMES, 2))
praw = {(a, b): mcnemar(a, b) for a, b in pairs}

# Holm-Bonferroni over the whole family of top-30 comparisons
order = sorted(praw, key=lambda k: praw[k])
M = len(order)
padj, running = {}, 0.0
for i, k in enumerate(order):
    v = min(1.0, (M - i) * praw[k])
    running = max(running, v)          # enforce monotonicity
    padj[k] = running


def P(a, b, corrected):
    k = (a, b) if (a, b) in praw else (b, a)
    return (padj if corrected else praw)[k]


def tiers(linkage, corrected):
    """linkage='leader'   : join if not separable from the tier's leading entry
       linkage='complete' : join only if not separable from EVERY tier member"""
    out, cur = [], [TOP[0]]
    for nm, rs in TOP[1:]:
        if linkage == "leader":
            sep = P(cur[0][0], nm, corrected) < 0.05
        else:
            sep = any(P(m, nm, corrected) < 0.05 for m, _ in cur)
        if sep:
            out.append(cur); cur = [(nm, rs)]
        else:
            cur.append((nm, rs))
    out.append(cur)
    return out


print("=" * 74)
print("MULTIPLE COMPARISONS OVER THE TOP-30 FAMILY")
print("=" * 74)
sig_raw = sum(1 for k in praw if praw[k] < 0.05)
sig_adj = sum(1 for k in padj if padj[k] < 0.05)
print(f"  all pairs in the top 30                  : {M}")
print(f"  separable, uncorrected (alpha=.05)       : {sig_raw}  ({sig_raw/M*100:.1f}%)")
print(f"  separable, Holm-Bonferroni corrected     : {sig_adj}  ({sig_adj/M*100:.1f}%)")
print(f"  smallest raw p over all {M} pairs        : {min(praw.values()):.3g}")

adj29 = [P(NAMES[i], NAMES[i + 1], True) for i in range(29)]
raw29 = [P(NAMES[i], NAMES[i + 1], False) for i in range(29)]
print(f"\n  adjacent pairs separable, uncorrected    : "
      f"{sum(1 for p in raw29 if p < 0.05)}/29")
print(f"  adjacent pairs separable, Holm           : "
      f"{sum(1 for p in adj29 if p < 0.05)}/29")
print(f"  smallest adjacent raw p                  : {min(raw29):.3g}")

print()
print("=" * 74)
print("TIER COUNT UNDER FOUR SPECIFICATIONS")
print("=" * 74)
print(f"  {'linkage':<12}{'correction':<14}{'tiers':>7}   sizes")
grid = {}
for lk in ("leader", "complete"):
    for corr in (False, True):
        t = tiers(lk, corr)
        grid[(lk, corr)] = t
        print(f"  {lk:<12}{'Holm' if corr else 'none':<14}{len(t):>7}   "
              f"{[len(x) for x in t]}")

print("\n  Tier boundaries (leader linkage, uncorrected) and their p-values:")
t = grid[("leader", False)]
idx = 0
for i, blk in enumerate(t[:-1]):
    idx += len(blk)
    a, b = t[i][0][0], t[i + 1][0][0]
    print(f"    boundary {i+1}: after rank {idx:>2}   raw p={P(a,b,False):.3g}   "
          f"Holm p={P(a,b,True):.3g}")

print()
print("=" * 74)
print("READING")
print("=" * 74)
lo = min(len(v) for v in grid.values())
hi = max(len(v) for v in grid.values())
print(f"  Tier count across all four specifications: {lo}-{hi}.")
print("  Correction can only remove separations, so the reported count is an")
print("  UPPER BOUND on how finely this benchmark can separate the top thirty.")
print("  A reviewer objecting to the lack of correction is objecting in the")
print("  direction that makes the paper's claim stronger, not weaker.")
