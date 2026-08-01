#!/usr/bin/env python3
"""P6 — convergence, profile attribution, and the release artefacts.

Produces every number in paper Sections 3.2 (nesting), 4.3 (profile lift) and
6.2 (multi-domain MDE), and writes the artefacts the paper promises:
  release/tiers_verified_top30.csv
  release/factorial_design.csv
"""
import csv, glob, itertools, json, math, os, random, re
from collections import defaultdict

import yaml

random.seed(20260730)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "experiments", "evaluation")
REL = os.path.join(HERE, "..", "release")
os.makedirs(REL, exist_ok=True)


def load(split):
    subs, uni = {}, set()
    for f in sorted(glob.glob(os.path.join(ROOT, split, "*", "results", "results.json"))):
        d = json.load(open(f))
        subs[f.split(os.sep)[-3]] = set(d.get("resolved", []))
        for k in ("resolved", "no_generation", "no_logs"):
            uni |= set(d.get(k, []))
    return subs, sorted(uni)


V, VT = load("verified")
N = len(VT)
RANKED = sorted(V.items(), key=lambda kv: -len(kv[1]))

# --------------------------------------------------------------- model/scaffold
MT = re.compile(r"(claude|gpt|gemini|o[134]\b|qwen|deepseek|glm|kimi|llama|doubao|"
                r"devstral|nova|sonnet|opus|haiku|mini|seed|swe-llama)", re.I)


def norm_model(m):
    m = str(m).strip().lower()
    if m.startswith("http"):
        return None
    m = m.split("/")[-1]
    m = re.sub(r"-20\d{6}$", "", m)
    m = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", m)
    for a, b in (("claude-3.5-", "claude-3-5-"), ("claude-3.7-", "claude-3-7-"),
                 ("claude-sonnet-4-5", "claude-4-5-sonnet"),
                 ("claude-opus-4-5", "claude-4-5-opus"),
                 ("claude-sonnet-4", "claude-4-sonnet"),
                 ("claude-opus-4", "claude-4-opus")):
        m = m.replace(a, b)
    return re.sub(r"-preview$", "", m)


def scaffold_of(sub):
    base = sub.split("_", 1)[1] if "_" in sub else sub
    keep = []
    for p in re.split(r"[_-]", base):
        if MT.search(p):
            break
        keep.append(p)
    s = "-".join(keep).lower() if keep else base.lower()
    return re.sub(r"-?v?\d+(\.\d+)*$", "", s) or s


TAG = {}
for f in sorted(glob.glob(os.path.join(ROOT, "verified", "*", "metadata.yaml"))):
    sub = f.split(os.sep)[-2]
    if sub not in V:
        continue
    try:
        y = yaml.safe_load(open(f)) or {}
    except Exception:
        continue
    ms = (y.get("tags") or {}).get("model") or []
    if isinstance(ms, list) and len(ms) == 1:
        m = norm_model(ms[0])
        if m:
            TAG[sub] = (scaffold_of(sub), m)


def med(v):
    v = sorted(v)
    return v[len(v) // 2] if v else float("nan")


# ============================================================ 3.2 nesting
print("=" * 74)
print("PAPER TABLE 3 (Sec. 3.2) — NESTING OF SOLUTION SETS")
print("=" * 74)
print("cov(A,B) = |A n B| / |B| for |A| >= |B|;  baseline E[cov] = |A|/n")
print()
BANDS = [("frontier (>=370)", 370, 10 ** 9), ("strong (300-369)", 300, 370),
         ("mid (200-299)", 200, 300), ("weak (100-199)", 100, 200)]
print(f"  {'band':<20}{'systems':>8}{'pairs':>7}{'median cov':>12}"
      f"{'baseline':>10}{'excess':>9}")
for lab, lo, hi in BANDS:
    g = [(n, r) for n, r in RANKED if lo <= len(r) < hi]
    if len(g) < 2:
        continue
    cov, base = [], []
    for (na, ra), (nb, rb) in itertools.combinations(g, 2):
        A, B = (ra, rb) if len(ra) >= len(rb) else (rb, ra)
        if not B:
            continue
        cov.append(len(A & B) / len(B))
        base.append(len(A) / N)
    print(f"  {lab:<20}{len(g):>8}{len(cov):>7}{med(cov):>12.3f}"
          f"{med(base):>10.3f}{med(cov)-med(base):>+9.3f}")

print("\n  across bands (stronger vs weaker):")
for i in range(len(BANDS) - 1):
    gi = [(n, r) for n, r in RANKED if BANDS[i][1] <= len(r) < BANDS[i][2]]
    gj = [(n, r) for n, r in RANKED if BANDS[i+1][1] <= len(r) < BANDS[i+1][2]]
    if not gi or not gj:
        continue
    cov = [len(a & b) / len(b) for _, a in gi for _, b in gj if b]
    print(f"    {BANDS[i][0].split()[0]:<9} vs {BANDS[i+1][0].split()[0]:<9}"
          f"  median cov={med(cov):.3f}")

print("\n  complementarity (union vs best single):")
best = len(RANKED[0][1])
for K in (2, 3, 5, 10):
    u = set()
    for n, r in RANKED[:K]:
        u |= r
    print(f"    union of top-{K:<3}= {len(u):>3}/{N}   best single = {best}"
          f"   gain = +{len(u)-best}")

# ============================================================ 4.3 profile
print()
print("=" * 74)
print("PAPER Sec. 4.3 — PROFILE OVERLAP LIFT (capability-matched)")
print("=" * 74)
print("lift = |A n B| / (|A||B|/n);  1.0 = independent.  Pairs with score gap <= 40.")
print()
GAP = 40
buckets = defaultdict(list)
for a, b in itertools.combinations(sorted(TAG), 2):
    (sa, ma), (sb, mb) = TAG[a], TAG[b]
    if abs(len(V[a]) - len(V[b])) > GAP:
        continue
    exp = len(V[a]) * len(V[b]) / N
    if exp <= 0:
        continue
    L = len(V[a] & V[b]) / exp
    if sa == sb and ma != mb:
        buckets["same scaffold, different model"].append(L)
    elif ma == mb and sa != sb:
        buckets["same model, different scaffold"].append(L)
    elif ma != mb and sa != sb:
        buckets["both differ"].append(L)
    else:
        buckets["same scaffold and model (repeats)"].append(L)

ORDER = ["same scaffold, different model", "same model, different scaffold",
         "both differ", "same scaffold and model (repeats)"]
print(f"  {'pair type':<40}{'pairs':>7}{'median lift':>13}")
for k in ORDER:
    if buckets[k]:
        print(f"  {k:<40}{len(buckets[k]):>7}{med(buckets[k]):>13.3f}")

SS = buckets["same scaffold, different model"]
MM = buckets["same model, different scaffold"]
obs = med(SS) - med(MM)
pool = SS + MM
P = 20000
cnt = 0
for _ in range(P):
    random.shuffle(pool)
    if med(pool[:len(SS)]) - med(pool[len(SS):]) >= obs:
        cnt += 1
print(f"\n  difference of medians = {obs:+.3f}")
print(f"  one-sided permutation test (P={P}) : p = {cnt/P:.4f}")
print("  -> suggestive only: same-scaffold cell has few pairs and correlates")
print("     with shared team / time window (stated in the paper's limitations).")

# ============================================================ 6.2 MDE
print()
print("=" * 74)
print("PAPER Sec. 6.2 — MINIMUM DETECTABLE DIFFERENCE BY SUITE SIZE")
print("=" * 74)
za, zb = 1.959964, 0.8416212


def mde(n, p=0.65):
    lo, hi = 0.0, 0.35
    for _ in range(300):
        d = (lo + hi) / 2
        p2 = min(p + d, 0.999)
        pb = (p + p2) / 2
        if za * math.sqrt(2 * pb * (1 - pb) / n) + \
           zb * math.sqrt((p * (1 - p) + p2 * (1 - p2)) / n) <= d:
            hi = d
        else:
            lo = d
    return hi


print("  two-proportion test, alpha=.05 two-sided, power=.80, baseline 65%\n")
for lab, n in (("WorkBuddy office", 50), ("WorkBuddy security", 60),
               ("WorkBuddy web", 70), ("WorkBuddy code", 80),
               ("WorkBuddy pooled", 260), ("SWE-bench Lite", 300),
               ("SWE-bench Verified", 500)):
    print(f"    {lab:<22} n={n:<5} MDE = {mde(n)*100:>5.1f} pp")

# ============================================================ artefacts
def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar_p(a, b):
    bo, co = len(V[a] - V[b]), len(V[b] - V[a])
    m = bo + co
    return 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(bo, co), m))


top30 = RANKED[:30]
tiers, cur = [], [top30[0]]
for nm, rs in top30[1:]:
    if mcnemar_p(cur[0][0], nm) < 0.05:
        tiers.append(cur)
        cur = [(nm, rs)]
    else:
        cur.append((nm, rs))
tiers.append(cur)

p1 = os.path.join(REL, "tiers_verified_top30.csv")
with open(p1, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["tier", "leaderboard_rank", "submission", "resolved", "n", "pct"])
    r = 0
    for ti, t in enumerate(tiers, 1):
        for nm, rs in t:
            r += 1
            w.writerow([ti, r, nm, len(rs), N, f"{len(rs)/N*100:.1f}"])

p2 = os.path.join(REL, "factorial_design.csv")
with open(p2, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["submission", "scaffold_normalised", "model_normalised", "resolved", "n"])
    for sub in sorted(TAG):
        s, m = TAG[sub]
        w.writerow([sub, s, m, len(V[sub]), N])

print()
print("=" * 74)
print("RELEASE ARTEFACTS")
print("=" * 74)
print(f"  {p1}")
print(f"      {sum(len(t) for t in tiers)} systems in {len(tiers)} tiers")
print(f"  {p2}")
print(f"      {len(TAG)} submissions with a normalised (scaffold, model) pair")
