#!/usr/bin/env python3
"""P0 FEASIBILITY GATE.

Question: on the PUBLIC SWE-bench Verified leaderboard, how many of the 500
tasks actually discriminate between the systems being compared?

n_eff (effective discriminating sample size) is defined RELATIVE TO A
COMPARISON SET S of systems:
    n_eff(S) = |{tasks solved by at least one system in S and not by all}|
Tasks solved by everyone or by no one carry zero information about the
ordering of S, yet they sit in the denominator of every reported score.

Gate criterion: n_eff/n must be clearly < 1, and must SHRINK as the
comparison set narrows to the systems people actually compare (the top of
the leaderboard). If n_eff/n stays near 1, the paper's thesis is dead.
"""
import json, glob, math, os
from collections import Counter

BASE = os.path.join(os.path.dirname(__file__), "..", "data", "experiments",
                    "evaluation", "verified")

subs = {}
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    name = f.split(os.sep)[-3]
    d = json.load(open(f))
    subs[name] = set(d.get("resolved", []))

# Universe of task ids: union of everything any submission ever mentioned.
universe = set()
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    d = json.load(open(f))
    for k in ("resolved", "no_generation", "no_logs", "generated"):
        universe |= set(d.get(k, []))
N = len(universe)

print("=" * 78)
print("P0 GATE — SWE-bench Verified, public leaderboard submissions")
print("=" * 78)
print(f"  submissions          : {len(subs)}")
print(f"  task universe (union): {N}")

ranked = sorted(subs.items(), key=lambda kv: -len(kv[1]))
print(f"  score range          : {len(ranked[0][1])} .. {len(ranked[-1][1])}")
print()
print("  Top 15 by resolved:")
for i, (n, r) in enumerate(ranked[:15], 1):
    print(f"    {i:>3}. {len(r):>3}/{N}  {len(r)/N*100:>5.1f}%  {n}")


def neff(names):
    """Effective discriminating sample size for a comparison set."""
    sets = [subs[n] for n in names]
    k = len(sets)
    cnt = Counter()
    for t in universe:
        cnt[sum(1 for s in sets if t in s)] += 1
    all_solve = cnt[k]
    none_solve = cnt[0]
    return N - all_solve - none_solve, all_solve, none_solve


print()
print("=" * 78)
print("1. n_eff AS THE COMPARISON SET NARROWS")
print("=" * 78)
print(f"{'comparison set':<34}{'n_eff':>8}{'n_eff/n':>10}{'all-solve':>12}{'none-solve':>12}")
rows = []
for k in (len(ranked), 50, 30, 20, 10, 5, 3, 2):
    names = [n for n, _ in ranked[:k]]
    ne, a, z = neff(names)
    rows.append((k, ne, ne / N))
    label = f"all {k} systems" if k == len(ranked) else f"top-{k} systems"
    print(f"{label:<34}{ne:>8}{ne/N:>10.2f}{a:>12}{z:>12}")

print()
print("-> n_eff/n for the systems people ACTUALLY compare (top-10/top-5) is the")
print("   number that matters. Leaderboard readers compare neighbours, not")
print("   2023 RAG baselines.")

# ---------------------------------------------------------------- MDE
za, zb = 1.959964, 0.8416212


def mde_unpaired(n, p=0.65):
    lo, hi = 0.0, 0.35
    for _ in range(300):
        d = (lo + hi) / 2
        p2 = min(p + d, 0.999)
        pb = (p + p2) / 2
        se0 = math.sqrt(2 * pb * (1 - pb) / n)
        se1 = math.sqrt((p * (1 - p) + p2 * (1 - p2)) / n)
        if za * se0 + zb * se1 <= d:
            hi = d
        else:
            lo = d
    return hi


print()
print("=" * 78)
print("2. MDE COMPUTED ON n VS ON n_eff")
print("=" * 78)
print(f"{'comparison set':<24}{'n used':>10}{'MDE':>10}   {'  (pp needed to detect)'}")
print(f"{'nominal (n=500)':<24}{N:>10}{mde_unpaired(N)*100:>9.1f}pp")
for k, ne, ratio in rows:
    if k in (20, 10, 5):
        print(f"{'top-'+str(k)+' -> n_eff':<24}{ne:>10}{mde_unpaired(ne)*100:>9.1f}pp")

# ------------------------------------------------- adjacent-pair McNemar
def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))


def mcnemar(a, b):
    A, B = subs[a], subs[b]
    bo = len(A - B)
    co = len(B - A)
    m = bo + co
    if m == 0:
        return bo, co, 1.0
    return bo, co, min(1.0, 2 * binom_cdf(min(bo, co), m))


print()
print("=" * 78)
print("3. ADJACENT LEADERBOARD PAIRS — ARE THEY DISTINGUISHABLE?")
print("=" * 78)
for K in (30, 20, 10):
    top = ranked[:K]
    sig = 0
    tot = 0
    gaps = []
    for i in range(len(top) - 1):
        a, b = top[i][0], top[i + 1][0]
        bo, co, p = mcnemar(a, b)
        gap = len(subs[a]) - len(subs[b])
        gaps.append(gap)
        tot += 1
        if p < 0.05:
            sig += 1
    print(f"\n  Among the top-{K}: {tot} adjacent pairs")
    print(f"    statistically distinguishable (p<.05) : {sig}/{tot} ({sig/tot*100:.0f}%)")
    print(f"    NOT distinguishable                   : {tot-sig}/{tot} ({(tot-sig)/tot*100:.0f}%)")
    print(f"    median adjacent gap                   : {sorted(gaps)[len(gaps)//2]} tasks "
          f"({sorted(gaps)[len(gaps)//2]/N*100:.1f}pp)")

print()
print("  Detail — top-15 adjacent pairs:")
print(f"    {'rank':<6}{'gap':>5}{'A-only':>8}{'B-only':>8}{'p':>10}  verdict")
for i in range(14):
    a, b = ranked[i][0], ranked[i + 1][0]
    bo, co, p = mcnemar(a, b)
    gap = len(subs[a]) - len(subs[b])
    v = "distinguishable" if p < 0.05 else "NOT distinguishable"
    print(f"    {i+1}v{i+2:<4}{gap:>5}{bo:>8}{co:>8}{p:>10.3g}  {v}")

# ----------------------------------------------------- how far apart to be real
print()
print("=" * 78)
print("4. HOW FAR APART MUST TWO SYSTEMS RANK TO BE DISTINGUISHABLE?")
print("=" * 78)
top = ranked[:20]
for lag in (1, 2, 3, 4, 5):
    sig = tot = 0
    for i in range(len(top) - lag):
        _, _, p = mcnemar(top[i][0], top[i + lag][0])
        tot += 1
        sig += p < 0.05
    print(f"  rank distance {lag}: {sig}/{tot} pairs distinguishable ({sig/tot*100:>3.0f}%)")

print()
print("=" * 78)
print("GATE VERDICT")
print("=" * 78)
top10_ratio = [r for k, ne, r in rows if k == 10][0]
print(f"  n_eff/n at top-10 = {top10_ratio:.2f}")
print("  PASS if clearly < 1 and shrinking with a narrower comparison set.")
