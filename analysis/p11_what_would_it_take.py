#!/usr/bin/env python3
"""P11 — how much benchmark would it take to separate the frontier?

Section 6.1 advises adding instances that break the nesting rather than
instances that add count. This script turns that advice into arithmetic.

For a paired (McNemar) comparison with m discordant instances and imbalance
d = |b - c|, separation at alpha=.05 needs roughly d >= 1.96*sqrt(m). Scaling a
benchmark by a factor k while preserving its discordance and imbalance rates
sends m -> k*m and d -> k*d, so the requirement becomes

        k*d >= 1.96*sqrt(k*m)   <=>   k >= (1.96^2) * m / d^2 .

That is the multiplier needed if the new instances look like the old ones. The
alternative is instances with a higher imbalance rate, which is what "breaking
the nesting" means quantitatively.
"""
import glob, json, math, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "experiments", "evaluation", "verified")

res, uni = {}, set()
for f in sorted(glob.glob(os.path.join(ROOT, "*", "results", "results.json"))):
    d = json.load(open(f))
    if isinstance(d.get("resolved"), list):
        res[f.split(os.sep)[-3]] = set(d["resolved"])
        for k in ("resolved", "no_generation", "no_logs", "generated"):
            uni |= set(d.get(k, []))
N = len(uni)
RANKED = sorted(res.items(), key=lambda kv: -len(kv[1]))
TOP = RANKED[:30]
Z = 1.959964

print("=" * 74)
print("WHAT WOULD IT TAKE TO SEPARATE ADJACENT ENTRIES?")
print("=" * 74)
print(f"  benchmark size n = {N}\n")
print(f"  {'pair':<9}{'discordant m':>13}{'imbalance d':>13}{'k needed':>11}{'instances':>13}")
rows = []
for i in range(10):
    a, b = TOP[i][0], TOP[i + 1][0]
    bo, co = len(res[a] - res[b]), len(res[b] - res[a])
    m, d = bo + co, abs(bo - co)
    if d == 0:
        rows.append((i + 1, m, d, None, None))
        print(f"  #{i+1}v#{i+2:<5}{m:>13}{d:>13}{'infinite':>11}{'--':>13}")
        continue
    k = Z ** 2 * m / d ** 2
    rows.append((i + 1, m, d, k, k * N))
    print(f"  #{i+1}v#{i+2:<5}{m:>13}{d:>13}{k:>11.0f}{k*N:>13,.0f}")

fin = [r for r in rows if r[3] is not None]
if fin:
    med = sorted(r[3] for r in fin)[len(fin) // 2]
    print(f"\n  median multiplier over the pairs that are separable in principle: "
          f"{med:,.0f}x")
    print(f"  i.e. about {med*N:,.0f} instances of the same character")
ties = sum(1 for r in rows if r[3] is None)
print(f"  {ties} of the first {len(rows)} adjacent pairs are exactly tied, so no amount")
print("  of more-of-the-same would ever separate those.")

# --------------------------------------------------------------- alternative
print()
print("=" * 74)
print("THE ALTERNATIVE: INSTANCES THAT BREAK THE NESTING")
print("=" * 74)
print("  Adding instances with a higher imbalance rate r = d/m is the only way to")
print("  bring the requirement down. Holding the pair's current m/n fixed:\n")
# reference: the pair whose required multiplier is the median, i.e. a typical
# rather than a degenerate case
ref = sorted(fin, key=lambda r: r[3])[len(fin) // 2]
i = ref[0] - 1
m0, d0 = ref[1], ref[2]
r0 = d0 / m0
print(f"  reference pair #{ref[0]} vs #{ref[0]+1} (the median case): m={m0} discordant "
      f"of {N}, imbalance rate r={r0:.3f}")
print(f"\n  {'new-instance imbalance rate r':<32}{'discordant needed':>19}{'new instances':>16}")
for r in (0.05, 0.10, 0.20, 0.30, 0.50):
    m_need = Z ** 2 / r ** 2
    inst = m_need / (m0 / N)
    print(f"  {r:<32.2f}{m_need:>19.0f}{inst:>16,.0f}")
print("\n  -> An instance is useful here only if the two systems disagree on it AND")
print("     the disagreement leans one way. Instances both systems solve, or both")
print("     fail, or split evenly, move nothing. This is the quantitative content")
print("     of 'add instances that break the nesting'.")

# ------------------------------------------------------ cross-split check
print()
print("=" * 74)
print("SANITY: DOES THE SAME PICTURE HOLD ON LITE?")
print("=" * 74)
lroot = os.path.join(HERE, "..", "data", "experiments", "evaluation", "lite")
lres, luni = {}, set()
for f in sorted(glob.glob(os.path.join(lroot, "*", "results", "results.json"))):
    d = json.load(open(f))
    if isinstance(d.get("resolved"), list):
        lres[f.split(os.sep)[-3]] = set(d["resolved"])
        for k in ("resolved", "no_generation", "no_logs", "generated"):
            luni |= set(d.get(k, []))
LN = len(luni)
LT = sorted(lres.items(), key=lambda kv: -len(kv[1]))[:11]
ks = []
for i in range(10):
    a, b = LT[i][0], LT[i + 1][0]
    bo, co = len(lres[a] - lres[b]), len(lres[b] - lres[a])
    m, d = bo + co, abs(bo - co)
    if d:
        ks.append(Z ** 2 * m / d ** 2)
if ks:
    print(f"  Lite (n={LN}): median multiplier {sorted(ks)[len(ks)//2]:,.0f}x "
          f"over {len(ks)} of 10 adjacent pairs with a non-zero imbalance")
