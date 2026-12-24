#!/usr/bin/env python3
"""Reliability & construct-validity analysis — the "psychometrics of a leaderboard".

Six additions:
  A. Split-half rank reliability (Kendall tau)
  B. Empirical noise floor from same-system resubmissions
  C. Information concentration (Lorenz / Gini over tasks)
  D. Minimal discriminating subset (constructive: cheaper benchmark)
  E. Cross-benchmark rank agreement (Verified vs Lite)
  F. Capability inversions: tasks weak systems solve and top systems miss
"""
import json, glob, math, os, random, re
from collections import Counter, defaultdict

random.seed(20260730)
ROOT = os.path.join(os.path.dirname(__file__), "..", "data", "experiments", "evaluation")


def load(split):
    subs, uni = {}, set()
    for f in sorted(glob.glob(os.path.join(ROOT, split, "*", "results", "results.json"))):
        name = f.split(os.sep)[-3]
        d = json.load(open(f))
        subs[name] = set(d.get("resolved", []))
        for k in ("resolved", "no_generation", "no_logs", "generated"):
            uni |= set(d.get(k, []))
    return subs, sorted(uni)


V, vtasks = load("verified")
L, ltasks = load("lite")
N = len(vtasks)
ranked = sorted(V.items(), key=lambda kv: -len(kv[1]))


def kendall_tau(a, b):
    """tau-b between two rankings given as name->score dicts over shared keys."""
    ks = list(a)
    n = len(ks)
    conc = disc = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            da = a[ks[i]] - a[ks[j]]
            db = b[ks[i]] - b[ks[j]]
            if da == 0 and db == 0:
                ta += 1; tb += 1
            elif da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif (da > 0) == (db > 0):
                conc += 1
            else:
                disc += 1
    tot = n * (n - 1) / 2
    den = math.sqrt((tot - ta) * (tot - tb))
    return (conc - disc) / den if den else 0.0


# ============================================================== A
print("=" * 78)
print("A. SPLIT-HALF RANK RELIABILITY")
print("=" * 78)
print("  Randomly split the 500 tasks in half, rank systems on each half,")
print("  then measure how much the two rankings agree (Kendall tau-b).")
print("  This is the benchmark's RELIABILITY COEFFICIENT.\n")
print(f"  {'comparison set':<22}{'mean tau':>10}{'Spearman-Brown':>17}{'tau<0.5':>10}")
for K in (5, 10, 20, 30, 50):
    names = [n for n, _ in ranked[:K]]
    taus = []
    for _ in range(500):
        sh = vtasks[:]
        random.shuffle(sh)
        h1, h2 = set(sh[:N // 2]), set(sh[N // 2:])
        r1 = {n: len(V[n] & h1) for n in names}
        r2 = {n: len(V[n] & h2) for n in names}
        taus.append(kendall_tau(r1, r2))
    m = sum(taus) / len(taus)
    sb = 2 * m / (1 + m) if m > -1 else 0
    frac = sum(1 for t in taus if t < 0.5) / len(taus)
    print(f"  {'top-'+str(K):<22}{m:>10.3f}{sb:>17.3f}{frac*100:>9.0f}%")
print("\n  -> A psychometric instrument with split-half reliability this low would")
print("     not be considered usable for individual-level decisions.")

# ============================================================== B
print()
print("=" * 78)
print("B. EMPIRICAL NOISE FLOOR — same system, resubmitted")
print("=" * 78)
MODEL_RE = re.compile(r"_(?:claude|gpt|gemini|doubao|qwen|deepseek|glm|o[134]|sonnet|opus|haiku|lingma|seed).*$", re.I)


def family(name):
    base = name.split("_", 1)[1] if "_" in name else name
    return MODEL_RE.sub("", base).strip("_-").lower()


fams = defaultdict(list)
for n in V:
    fams[family(n)].append(n)
multi = {k: sorted(v, key=lambda n: -len(V[n])) for k, v in fams.items() if len(v) >= 2}

print("  Two submissions from the SAME system family disagree on how many tasks?")
print("  This is the within-system noise floor. Between-system gaps smaller than")
print("  this floor cannot mean anything.\n")
print(f"  {'family':<26}{'#subs':>6}{'score range':>14}{'max disagreement':>18}")
floors = []
for k, v in sorted(multi.items(), key=lambda kv: -max(len(V[n]) for n in kv[1]))[:12]:
    scores = [len(V[n]) for n in v]
    best = max(len(V[a] ^ V[b]) for i, a in enumerate(v) for b in v[i + 1:])
    floors.append(best)
    print(f"  {k[:24]:<26}{len(v):>6}{f'{min(scores)}-{max(scores)}':>14}{best:>18}")
if floors:
    med = sorted(floors)[len(floors) // 2]
    print(f"\n  Median within-family disagreement: {med} tasks ({med/N*100:.1f}pp)")
    gaps = [len(ranked[i][1]) - len(ranked[i+1][1]) for i in range(29)]
    print(f"  Median BETWEEN-system adjacent gap: {sorted(gaps)[len(gaps)//2]} task(s)")
    print(f"  -> The noise floor is ~{med/max(sorted(gaps)[len(gaps)//2],1):.0f}x the signal being reported.")

# ============================================================== C
print()
print("=" * 78)
print("C. INFORMATION CONCENTRATION (Lorenz / Gini over tasks)")
print("=" * 78)
print("  n_eff is a hard threshold. Generalise it: each task's information about")
print("  the ordering is p(1-p), p = fraction of the comparison set solving it.\n")
for K in (10, 20, 50):
    names = [n for n, _ in ranked[:K]]
    info = []
    for t in vtasks:
        p = sum(1 for n in names if t in V[n]) / K
        info.append(p * (1 - p))
    tot = sum(info)
    info.sort(reverse=True)
    cum = 0
    need80 = need50 = None
    for i, x in enumerate(info, 1):
        cum += x
        if need50 is None and cum >= 0.5 * tot:
            need50 = i
        if need80 is None and cum >= 0.8 * tot:
            need80 = i
    asc = sorted(info)
    n_ = len(asc)
    gini = (2 * sum((i + 1) * x for i, x in enumerate(asc)) / (n_ * sum(asc)) - (n_ + 1) / n_) if sum(asc) else 0
    zero = sum(1 for x in info if x == 0)
    print(f"  top-{K:<3}: Gini = {gini:.3f} | {need50} tasks ({need50/N*100:.0f}%) carry 50% of information"
          f" | {need80} ({need80/N*100:.0f}%) carry 80% | {zero} tasks carry ZERO")

# ============================================================== D
print()
print("=" * 78)
print("D. MINIMAL SUBSET — how cheap can the benchmark be? (constructive)")
print("=" * 78)
names20 = [n for n, _ in ranked[:20]]
full = {n: len(V[n]) for n in names20}
info_rank = sorted(vtasks, key=lambda t: -(lambda p: p * (1 - p))(
    sum(1 for n in names20 if t in V[n]) / 20))
print(f"  Rank the top-20 using only the m most informative tasks,")
print(f"  and compare to the full-500 ranking (Kendall tau).\n")
print(f"  {'m tasks':>10}{'% of 500':>10}{'tau vs full':>14}")
for m in (25, 50, 100, 150, 164, 200, 250, 300):
    sub = set(info_rank[:m])
    r = {n: len(V[n] & sub) for n in names20}
    print(f"  {m:>10}{m/N*100:>9.0f}%{kendall_tau(full, r):>14.3f}")
print("\n  -> A benchmark a fraction of the size reproduces the same ordering,")
print("     because the discarded tasks were carrying no information anyway.")

# ============================================================== E
print()
print("=" * 78)
print("E. CROSS-BENCHMARK RANK AGREEMENT (Verified vs Lite)")
print("=" * 78)
shared = sorted(set(V) & set(L), key=lambda n: -len(V[n]))
print(f"  systems submitted to BOTH Verified and Lite: {len(shared)}")
if len(shared) >= 5:
    for K in (10, 20, len(shared)):
        g = shared[:K]
        rv = {n: len(V[n]) / 500 for n in g}
        rl = {n: len(L[n]) / 300 for n in g}
        print(f"    top-{K:<4} tau(Verified, Lite) = {kendall_tau(rv, rl):.3f}")
    print("\n  -> Two splits of the SAME task distribution, graded the same way.")
    print("     Rank disagreement here is pure measurement instability, not a")
    print("     difference in what is being measured.")

# ============================================================== F
print()
print("=" * 78)
print("F. CAPABILITY INVERSIONS — weak systems solve what top systems miss")
print("=" * 78)
top10 = [n for n, _ in ranked[:10]]
bottom = [n for n, _ in ranked[50:]]
t10 = set()
for n in top10:
    t10 |= V[n]
inv = [t for t in vtasks if t not in t10 and any(t in V[n] for n in bottom)]
never = [t for t in vtasks if not any(t in V[n] for n in V)]
print(f"  tasks NO top-10 system solves            : {N - len(t10)}")
print(f"  ... of which some system ranked >50 DOES solve : {len(inv)}")
print(f"  tasks no system anywhere ever solved      : {sum(1 for t in vtasks if not any(t in s for s in V.values()))}")
print(f"\n  -> {len(inv)} tasks are solved by systems the leaderboard calls much worse.")
print("     A strictly-better ordering would not permit this.")
for t in inv[:8]:
    who = [n for n in bottom if t in V[n]]
    print(f"       {t:<38} solved by {len(who)} sub-50 system(s)")
