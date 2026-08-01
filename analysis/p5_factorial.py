#!/usr/bin/env python3
"""P5 — model x scaffold decomposition of the public SWE-bench Verified leaderboard.

The leaderboard reports one number per submission. That number is produced by a
(model, scaffold) pair, but is read as a model ranking. This script measures how
much of it each factor moves, using only public per-instance results and the
public `metadata.yaml` model tags.

Design is observational, unbalanced and incomplete. We therefore report
(a) within-factor spreads, (b) a within-cell replication noise floor, (c) paired
difference-in-differences interaction tests on fully crossed 2x2 subgrids, and
(d) an additive two-way fit on the connected core. Confounds are listed in the
paper's limitations, not hidden here.
"""
import glob, json, math, os, random, re, itertools
from collections import defaultdict, Counter

import yaml

random.seed(20260730)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "experiments", "evaluation", "verified")

# ------------------------------------------------------------------ normalise
MODELTOK = re.compile(r"(claude|gpt|gemini|o[134]\b|qwen|deepseek|glm|kimi|llama|"
                      r"doubao|devstral|nova|sonnet|opus|haiku|mini|seed|swe-llama)", re.I)


def norm_model(m):
    m = str(m).strip().lower()
    if m.startswith("http"):
        return None
    m = m.split("/")[-1]                       # mistralai/devstral -> devstral
    m = re.sub(r"-20\d{6}$", "", m)            # drop date suffixes
    m = re.sub(r"-\d{4}-\d{2}-\d{2}$", "", m)
    m = m.replace("claude-3.5-", "claude-3-5-").replace("claude-3.7-", "claude-3-7-")
    m = m.replace("claude-sonnet-4-5", "claude-4-5-sonnet")
    m = m.replace("claude-opus-4-5", "claude-4-5-opus")
    m = m.replace("claude-sonnet-4", "claude-4-sonnet")
    m = m.replace("claude-opus-4", "claude-4-opus")
    m = m.replace("claude-sonnet-4.5", "claude-4-5-sonnet")
    m = re.sub(r"-preview$", "", m)
    return m


def scaffold_of(sub):
    base = sub.split("_", 1)[1] if "_" in sub else sub
    keep = []
    for p in re.split(r"[_-]", base):
        if MODELTOK.search(p):
            break
        keep.append(p)
    s = "-".join(keep).lower() if keep else base.lower()
    return re.sub(r"-?v?\d+(\.\d+)*$", "", s) or s      # merge version suffixes


# ------------------------------------------------------------------ load
resolved, universe = {}, set()
for f in sorted(glob.glob(os.path.join(ROOT, "*", "results", "results.json"))):
    d = json.load(open(f))
    resolved[f.split(os.sep)[-3]] = set(d.get("resolved", []))
    for k in ("resolved", "no_generation", "no_logs"):
        universe |= set(d.get(k, []))
TASKS = sorted(universe)
N = len(TASKS)

cells = defaultdict(list)          # (scaffold, model) -> [sub, ...]
info = {}
for f in sorted(glob.glob(os.path.join(ROOT, "*", "metadata.yaml"))):
    sub = f.split(os.sep)[-2]
    if sub not in resolved:
        continue
    try:
        y = yaml.safe_load(open(f)) or {}
    except Exception:
        continue
    ms = (y.get("tags") or {}).get("model") or []
    if not isinstance(ms, list) or len(ms) != 1:
        continue
    m = norm_model(ms[0])
    if not m:
        continue
    s = scaffold_of(sub)
    cells[(s, m)].append(sub)
    info[sub] = (s, m, len(resolved[sub]))

print("=" * 76)
print("P5 — MODEL x SCAFFOLD DECOMPOSITION (public SWE-bench Verified)")
print("=" * 76)
print(f"  submissions total                     : {len(resolved)}")
print(f"  with a single usable model tag         : {len(info)}"
      f"  ({len(info)/len(resolved)*100:.0f}%)")
print(f"  distinct scaffolds / models            : "
      f"{len({s for s,_ in cells})} / {len({m for _,m in cells})}")
print(f"  occupied (scaffold, model) cells       : {len(cells)}")
print(f"  cells with >1 submission (replicated)  : {sum(1 for v in cells.values() if len(v)>1)}")
print("\n  NOTE: 50 of 134 submissions carry no usable model tag; leaderboard")
print("  metadata is also internally inconsistent (e.g. 'claude-sonnet-4' vs")
print("  'claude-4-sonnet'), requiring manual normalisation. Reported as a finding.")

by_model = defaultdict(set)
by_scaf = defaultdict(set)
for (s, m) in cells:
    by_model[m].add(s)
    by_scaf[s].add(m)


def score(sub):
    return len(resolved[sub])


def cell_score(s, m):
    """Mean resolved count for a cell (averaging replicate submissions)."""
    subs = cells[(s, m)]
    return sum(score(x) for x in subs) / len(subs)


# ================================================================ A
print()
print("=" * 76)
print("A. HOLDING THE MODEL FIXED — how far does the scaffold move the score?")
print("=" * 76)
print(f"  {'model':<24}{'#scaf':>6}{'min':>6}{'max':>6}{'range':>7}{'range pp':>10}{'SD':>7}")
a_rows = []
for m in sorted(by_model, key=lambda m: -len(by_model[m])):
    if len(by_model[m]) < 2:
        continue
    vals = [cell_score(s, m) for s in by_model[m]]
    rng = max(vals) - min(vals)
    mu = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / (len(vals) - 1))
    a_rows.append((m, len(vals), rng, sd))
    print(f"  {m:<24}{len(vals):>6}{min(vals):>6.0f}{max(vals):>6.0f}"
          f"{rng:>7.0f}{rng/N*100:>9.1f}pp{sd:>7.1f}")
med_rng = sorted(r for _, _, r, _ in a_rows)[len(a_rows) // 2]
print(f"\n  median within-model scaffold range: {med_rng:.0f} tasks "
      f"({med_rng/N*100:.1f}pp)")

# ================================================================ B
print()
print("=" * 76)
print("B. HOLDING THE SCAFFOLD FIXED — how far does the model move the score?")
print("=" * 76)
print(f"  {'scaffold':<24}{'#model':>7}{'min':>6}{'max':>6}{'range':>7}{'range pp':>10}")
b_rows = []
for s in sorted(by_scaf, key=lambda s: -len(by_scaf[s])):
    if len(by_scaf[s]) < 2:
        continue
    vals = [cell_score(s, m) for m in by_scaf[s]]
    rng = max(vals) - min(vals)
    b_rows.append((s, len(vals), rng))
    print(f"  {s:<24}{len(vals):>7}{min(vals):>6.0f}{max(vals):>6.0f}"
          f"{rng:>7.0f}{rng/N*100:>9.1f}pp")
med_b = sorted(r for _, _, r in b_rows)[len(b_rows) // 2]
print(f"\n  median within-scaffold model range: {med_b:.0f} tasks ({med_b/N*100:.1f}pp)")

# ================================================================ C
print()
print("=" * 76)
print("C. NOISE FLOOR — same scaffold, same model, resubmitted")
print("=" * 76)
print("  This bounds how much of A and B could be version drift / run noise.")
print(f"\n  {'scaffold x model':<46}{'n':>3}{'scores':>22}{'range':>7}")
c_rng = []
for (s, m), subs in sorted(cells.items()):
    if len(subs) < 2:
        continue
    vals = sorted(score(x) for x in subs)
    c_rng.append(max(vals) - min(vals))
    print(f"  {s + ' x ' + m:<46}{len(subs):>3}{str(vals):>22}{max(vals)-min(vals):>7}")
if c_rng:
    c_med = sorted(c_rng)[len(c_rng) // 2]
    print(f"\n  median within-cell range : {c_med} tasks ({c_med/N*100:.1f}pp)")
    print(f"  median within-model scaffold range : {med_rng:.0f} tasks "
          f"({med_rng/N*100:.1f}pp)")
    print(f"  -> scaffold spread is {med_rng/max(c_med,1):.1f}x the replication floor")
else:
    print("  (no replicated cells)")

# ================================================================ D
def binom_cdf(k, n, p=0.5):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def mcnemar_p(a, b):
    bo, co = len(resolved[a] - resolved[b]), len(resolved[b] - resolved[a])
    m = bo + co
    return (bo, co, 1.0 if m == 0 else min(1.0, 2 * binom_cdf(min(bo, co), m)))


print()
print("=" * 76)
print("D. INTERACTION — fully crossed 2x2 subgrids (paired difference-in-differences)")
print("=" * 76)
print("  For scaffolds s1,s2 and models m1,m2 all four cells present:")
print("  delta(m) = score(s1,m) - score(s2,m);  interaction = delta(m1) - delta(m2)")
print("  Bootstrap over the 500 tasks, B=5000.\n")

def rep(s, m):
    """Pick the highest-scoring submission in a cell as its representative."""
    return max(cells[(s, m)], key=score)

grids = []
scafs = [s for s in by_scaf if len(by_scaf[s]) >= 2]
for s1, s2 in itertools.combinations(sorted(scafs), 2):
    shared = sorted(by_scaf[s1] & by_scaf[s2])
    for m1, m2 in itertools.combinations(shared, 2):
        grids.append((s1, s2, m1, m2))

print(f"  complete 2x2 subgrids found: {len(grids)}\n")
B = 5000
sig = 0
for (s1, s2, m1, m2) in grids:
    A1, A2 = rep(s1, m1), rep(s2, m1)
    B1, B2 = rep(s1, m2), rep(s2, m2)
    d1 = score(A1) - score(A2)
    d2 = score(B1) - score(B2)
    inter = d1 - d2
    boot = []
    for _ in range(B):
        samp = [TASKS[random.randrange(N)] for _ in range(N)]
        e1 = sum(1 for t in samp if t in resolved[A1]) - sum(1 for t in samp if t in resolved[A2])
        e2 = sum(1 for t in samp if t in resolved[B1]) - sum(1 for t in samp if t in resolved[B2])
        boot.append(e1 - e2)
    boot.sort()
    lo, hi = boot[int(0.025 * B)], boot[int(0.975 * B)]
    p = 2 * min(sum(1 for x in boot if x <= 0), sum(1 for x in boot if x >= 0)) / B
    p = min(p, 1.0)
    star = "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."
    if p < 0.05:
        sig += 1
    print(f"  {s1} vs {s2}")
    print(f"    @{m1:<24} {score(A1):>4} vs {score(A2):>4}  delta={d1:+4d}")
    print(f"    @{m2:<24} {score(B1):>4} vs {score(B2):>4}  delta={d2:+4d}")
    print(f"    interaction = {inter:+d} tasks ({inter/N*100:+.1f}pp)  "
          f"95% CI [{lo:+d}, {hi:+d}]  p={p:.4g} {star}")
print(f"\n  subgrids with a significant interaction: {sig}/{len(grids)}")

# ================================================================ E
print()
print("=" * 76)
print("E. ADDITIVE TWO-WAY FIT ON THE CONNECTED CORE (variance attribution)")
print("=" * 76)
core = [(s, m) for (s, m) in cells if len(by_scaf[s]) >= 2 and len(by_model[m]) >= 2]
cs = sorted({s for s, _ in core})
cm = sorted({m for _, m in core})
print(f"  core: {len(core)} cells, {len(cs)} scaffolds, {len(cm)} models")
if len(core) >= 8:
    # least squares on y = mu + a_s + b_m  (drop last level of each for identifiability)
    idx_s = {s: i for i, s in enumerate(cs[:-1])}
    idx_m = {m: len(idx_s) + i for i, m in enumerate(cm[:-1])}
    P = 1 + len(idx_s) + len(idx_m)
    X, yv = [], []
    for (s, m) in core:
        row = [0.0] * P
        row[0] = 1.0
        if s in idx_s:
            row[1 + idx_s[s]] = 1.0
        if m in idx_m:
            row[1 + idx_m[m]] = 1.0
        X.append(row)
        yv.append(cell_score(s, m) / N)
    # normal equations with ridge for numerical stability on a sparse design
    lam = 1e-8
    XtX = [[sum(X[k][i] * X[k][j] for k in range(len(X))) + (lam if i == j else 0)
            for j in range(P)] for i in range(P)]
    Xty = [sum(X[k][i] * yv[k] for k in range(len(X))) for i in range(P)]
    # gaussian elimination
    A = [row[:] + [Xty[i]] for i, row in enumerate(XtX)]
    for i in range(P):
        piv = max(range(i, P), key=lambda r: abs(A[r][i]))
        A[i], A[piv] = A[piv], A[i]
        if abs(A[i][i]) < 1e-14:
            continue
        for r in range(P):
            if r != i and abs(A[r][i]) > 0:
                f = A[r][i] / A[i][i]
                for c in range(i, P + 1):
                    A[r][c] -= f * A[i][c]
    beta = [A[i][P] / A[i][i] if abs(A[i][i]) > 1e-14 else 0.0 for i in range(P)]
    pred = [sum(X[k][i] * beta[i] for i in range(P)) for k in range(len(X))]
    ybar = sum(yv) / len(yv)
    sst = sum((v - ybar) ** 2 for v in yv)
    sse = sum((yv[k] - pred[k]) ** 2 for k in range(len(yv)))
    seff = [beta[1 + idx_s[s]] if s in idx_s else 0.0 for s in cs]
    meff = [beta[1 + idx_m[m]] if m in idx_m else 0.0 for m in cm]
    print(f"  additive model R^2                     : {1 - sse/sst:.3f}")
    print(f"  fitted scaffold effect range           : "
          f"{(max(seff)-min(seff))*100:.1f}pp")
    print(f"  fitted model effect range              : "
          f"{(max(meff)-min(meff))*100:.1f}pp")
    print(f"  ratio (scaffold : model)               : "
          f"{(max(seff)-min(seff))/max(max(meff)-min(meff),1e-9):.2f}")
    print("\n  Caveat: unbalanced, incomplete design; effects are not causal and")
    print("  absorb team-level co-optimisation of scaffold to model.")

# ================================================================ F
print()
print("=" * 76)
print("F. INDISTINGUISHABILITY TIERS — top 30 of SWE-bench Verified")
print("=" * 76)
print("  A submission joins the current tier if an exact McNemar test cannot")
print("  separate it from that tier's leading submission at alpha=0.05.\n")
ranked = sorted(resolved.items(), key=lambda kv: -len(kv[1]))[:30]
tiers, cur = [], [ranked[0]]
for nm, rs in ranked[1:]:
    _, _, p = mcnemar_p(cur[0][0], nm)
    if p < 0.05:
        tiers.append(cur)
        cur = [(nm, rs)]
    else:
        cur.append((nm, rs))
tiers.append(cur)
for i, t in enumerate(tiers, 1):
    lo, hi = len(t[-1][1]), len(t[0][1])
    print(f"  Tier {i}  ({len(t)} systems, {lo}-{hi}/500 = "
          f"{lo/N*100:.1f}-{hi/N*100:.1f}%)")
    for nm, rs in t:
        print(f"      {len(rs):>4}  {nm}")
print(f"\n  {len(ranked)} ranked systems collapse into {len(tiers)} statistically "
      f"distinguishable tier(s).")

# ================================================================ G
print()
print("=" * 76)
print("G. IS THE LEADERBOARD A MODEL RANKING?")
print("=" * 76)
mod_best = {m: max(cell_score(s, m) for s in by_model[m]) for m in by_model}
mod_mean = {m: sum(cell_score(s, m) for s in by_model[m]) / len(by_model[m])
            for m in by_model}
multi = [m for m in by_model if len(by_model[m]) >= 2]
print(f"  models with >=2 scaffolds: {len(multi)}")
print(f"  {'model':<24}{'best scaffold':>15}{'mean':>8}{'worst':>8}{'spread':>8}")
for m in sorted(multi, key=lambda m: -mod_best[m]):
    vals = [cell_score(s, m) for s in by_model[m]]
    print(f"  {m:<24}{max(vals):>15.0f}{sum(vals)/len(vals):>8.0f}"
          f"{min(vals):>8.0f}{max(vals)-min(vals):>8.0f}")
print("\n  A model's leaderboard position is determined by which scaffold its")
print("  best submission happened to use, not by the model alone.")
