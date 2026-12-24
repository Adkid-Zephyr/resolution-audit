#!/usr/bin/env python3
"""Extended analysis — additional conclusions beyond the P0 gate.

Adds: bootstrap rank stability, required-n inversion, saturation over time,
repo concentration of discriminating tasks, oracle headroom, and the
score-gap-vs-disagreement dissociation.
"""
import json, glob, math, os, random
from collections import Counter, defaultdict

random.seed(20260730)
BASE = os.path.join(os.path.dirname(__file__), "..", "data", "experiments",
                    "evaluation", "verified")

subs, universe = {}, set()
for f in sorted(glob.glob(os.path.join(BASE, "*", "results", "results.json"))):
    name = f.split(os.sep)[-3]
    d = json.load(open(f))
    subs[name] = set(d.get("resolved", []))
    for k in ("resolved", "no_generation", "no_logs", "generated"):
        universe |= set(d.get(k, []))
tasks = sorted(universe)
N = len(tasks)
ranked = sorted(subs.items(), key=lambda kv: -len(kv[1]))

za, zb = 1.959964, 0.8416212


def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p**i * (1 - p)**(n - i) for i in range(k + 1))


# ================================================================ 1
print("=" * 78)
print("1. BOOTSTRAP RANK STABILITY — is the #1 spot real?")
print("=" * 78)
TOP = 15
names = [n for n, _ in ranked[:TOP]]
sets = {n: subs[n] for n in names}
B = 5000
rank_dist = {n: Counter() for n in names}
top1 = Counter()
for _ in range(B):
    samp = [tasks[random.randrange(N)] for _ in range(N)]
    sc = {n: sum(1 for t in samp if t in sets[n]) for n in names}
    order = sorted(names, key=lambda n: -sc[n])
    top1[order[0]] += 1
    for i, n in enumerate(order, 1):
        rank_dist[n][i] += 1

print(f"  B={B} task-level bootstrap resamples over the top-{TOP} systems\n")
print(f"  {'system':<52}{'obs':>5}{'P(rank1)':>10}{'95% rank interval':>20}")
for n, r in ranked[:TOP]:
    c = rank_dist[n]
    exp = []
    for k in sorted(c):
        exp += [k] * c[k]
    lo, hi = exp[int(0.025 * len(exp))], exp[int(0.975 * len(exp))]
    print(f"  {n[:50]:<52}{len(r):>5}{top1[n]/B*100:>9.1f}%{f'[{lo}, {hi}]':>20}")

print(f"\n  -> The nominal #1 holds rank 1 in only {top1[ranked[0][0]]/B*100:.0f}% of resamples.")
print(f"  -> {sum(1 for n in names if top1[n]/B > 0.01)} of the top-{TOP} systems reach rank 1 in >1% of resamples.")

# ================================================================ 2
print()
print("=" * 78)
print("2. REQUIRED n TO RESOLVE THE GAPS ACTUALLY BEING REPORTED")
print("=" * 78)


def required_n(delta_pp, p=0.75):
    """Unpaired two-proportion: n per group to detect delta at 80% power."""
    d = delta_pp / 100.0
    p2 = p + d
    pb = (p + p2) / 2
    return math.ceil((za * math.sqrt(2 * pb * (1 - pb)) + zb * math.sqrt(p * (1 - p) + p2 * (1 - p2)))**2 / d**2)


gaps = [(len(ranked[i][1]) - len(ranked[i + 1][1])) for i in range(29)]
med = sorted(gaps)[len(gaps) // 2]
print(f"  {'observed adjacent gap':<34}{'tasks needed':>16}")
for g_tasks in (1, 2, 4, 6, 12):
    pp = g_tasks / N * 100
    print(f"  {f'{g_tasks} task(s) = {pp:.1f}pp':<34}{required_n(pp):>16,}")
print(f"\n  -> Median adjacent gap in the top-30 is {med} task(s) = {med/N*100:.1f}pp,")
print(f"     which needs n = {required_n(med/N*100):,} tasks to resolve.")
print(f"     SWE-bench Verified has {N}. Shortfall: {required_n(med/N*100)/N:.0f}x.")

# ================================================================ 3
print()
print("=" * 78)
print("3. SATURATION OVER TIME — is the benchmark losing discriminating power?")
print("=" * 78)


def neff_of(nms):
    ss = [subs[n] for n in nms]
    k = len(ss)
    c = Counter(sum(1 for s in ss if t in s) for t in tasks)
    return N - c[k] - c[0], c[k], c[0]


by_year = defaultdict(list)
for n, r in subs.items():
    by_year[n[:4]].append(n)
print(f"  {'cohort':<10}{'#subs':>7}{'best':>7}{'top-10 n_eff':>15}{'n_eff/n':>10}{'all-solve':>12}")
for y in sorted(by_year):
    grp = sorted(by_year[y], key=lambda n: -len(subs[n]))[:10]
    if len(grp) < 3:
        continue
    ne, a, z = neff_of(grp)
    print(f"  {y:<10}{len(by_year[y]):>7}{len(subs[grp[0]]):>7}{ne:>15}{ne/N:>10.2f}{a:>12}")
print("\n  -> As systems get stronger, more tasks move into 'everyone solves it',")
print("     so the benchmark's discriminating subset shrinks year over year.")

# ================================================================ 4
print()
print("=" * 78)
print("4. WHERE DOES THE REMAINING SIGNAL LIVE? (repo concentration)")
print("=" * 78)
top10 = [n for n, _ in ranked[:10]]
s10 = [subs[n] for n in top10]
cnt = {t: sum(1 for s in s10 if t in s) for t in tasks}
disc = [t for t in tasks if 0 < cnt[t] < 10]


def repo(t):
    return t.split("__")[0]


all_r = Counter(repo(t) for t in tasks)
disc_r = Counter(repo(t) for t in disc)
print(f"  {'repo':<22}{'all tasks':>11}{'discriminating':>16}{'share of signal':>18}")
for r, c in disc_r.most_common(8):
    print(f"  {r:<22}{all_r[r]:>11}{c:>16}{c/len(disc)*100:>17.1f}%")
print(f"\n  total discriminating tasks (top-10): {len(disc)}")
t3 = sum(c for _, c in disc_r.most_common(3))
print(f"  -> Top 3 repos carry {t3/len(disc)*100:.0f}% of ALL remaining discriminating signal.")
print("     The leaderboard is, in effect, ranking systems on a handful of codebases.")

# ================================================================ 5
print()
print("=" * 78)
print("5. ORACLE HEADROOM — selection beats ranking")
print("=" * 78)
for K in (2, 3, 5, 10, 20):
    u = set()
    for n, _ in ranked[:K]:
        u |= subs[n]
    print(f"  union of top-{K:<3}: {len(u):>3}/{N} ({len(u)/N*100:.1f}%)   "
          f"best single: {len(ranked[0][1])}  gain: +{len(u)-len(ranked[0][1])}")
print("\n  -> Combining two systems gains more than the entire top-30 ranking spread.")

# ================================================================ 6
print()
print("=" * 78)
print("6. SCORE GAP vs BEHAVIOURAL DISAGREEMENT (the dissociation)")
print("=" * 78)
print(f"  {'pair':<12}{'score gap':>11}{'disagreements':>15}{'ratio':>9}")
for i in range(10):
    a, b = ranked[i][0], ranked[i + 1][0]
    gap = abs(len(subs[a]) - len(subs[b]))
    dis = len(subs[a] ^ subs[b])
    print(f"  {f'#{i+1} v #{i+2}':<12}{gap:>11}{dis:>15}{(dis/max(gap,1)):>9.0f}x")
tot_gap = len(ranked[0][1]) - len(ranked[29][1])
print(f"\n  Rank 1 vs rank 30: score gap = {tot_gap} tasks, "
      f"disagreements = {len(subs[ranked[0][0]] ^ subs[ranked[29][0]])} tasks")
print("  -> Systems disagree on an order of magnitude more tasks than their")
print("     scores differ by. Rank adjacency hides large behavioural divergence.")
