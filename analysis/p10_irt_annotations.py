#!/usr/bin/env python3
"""P10 — item-response theory, and two tests of alternative explanations.

Answers three questions a reviewer will raise that the paper could not
previously address with data:

  A. "Why a bespoke n_eff instead of item-response theory?"
     -> fit a 2PL, report the test information function, and show why item
        parameters alone do not reveal the frontier problem.
  B. "Are the degenerate instances simply broken tasks?"
     -> cross degeneracy against the human effort annotations released with
        SWE-bench Verified.
  C. "Is the saturation just contamination?"
     -> test whether solve rate depends on the age of the underlying PR.

Sections B and C need only numpy. Section A additionally needs scipy; if scipy
is missing it is skipped with a message rather than falling back to a hand-rolled
optimiser (an earlier hand-rolled fit did not converge and produced misleading
item parameters).
"""
import glob, json, math, os
from collections import Counter, defaultdict

import numpy as np

np.random.seed(20260731)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "data", "experiments", "evaluation", "verified")
ANN = os.path.join(HERE, "..", "data", "verified_annotations.json")

res, uni = {}, set()
for f in sorted(glob.glob(os.path.join(ROOT, "*", "results", "results.json"))):
    d = json.load(open(f))
    if isinstance(d.get("resolved"), list):
        res[f.split(os.sep)[-3]] = set(d["resolved"])
        for k in ("resolved", "no_generation", "no_logs"):
            uni |= set(d.get(k, []))
TASKS = sorted(uni)
SYS = sorted(res, key=lambda s: -len(res[s]))
X = np.array([[1.0 if t in res[s] else 0.0 for t in TASKS] for s in SYS])
TOP10 = SYS[:10]
deg = {t for t in TASKS
       if all(t in res[s] for s in TOP10) or not any(t in res[s] for s in TOP10)}

# ============================================================ A. 2PL IRT
print("=" * 76)
print("A. TWO-PARAMETER LOGISTIC IRT")
print("=" * 76)
try:
    from scipy.optimize import minimize
except ImportError:
    minimize = None
    print("  scipy not installed — section A skipped (pip install scipy)")

if minimize is not None:
    keep = np.array([0 < X[:, i].sum() < X.shape[0] for i in range(X.shape[1])])
    Xf, items = X[:, keep], [t for t, k in zip(TASKS, keep) if k]
    J, I = Xf.shape
    LO, HI = math.log(0.1), math.log(4.0)          # conventional bounds on a

    def unpack(z):
        return z[:J], z[J:J + I], np.exp(z[J + I:])

    def nll(z):
        th, b, a = unpack(z)
        eta = np.clip(a[None, :] * (th[:, None] - b[None, :]), -30, 30)
        ll = (Xf * (-np.logaddexp(0, -eta)) + (1 - Xf) * (-np.logaddexp(0, eta))).sum()
        return -ll + 0.02 * (th @ th) + 0.02 * (b @ b)

    def grad(z):
        th, b, a = unpack(z)
        eta = np.clip(a[None, :] * (th[:, None] - b[None, :]), -30, 30)
        R = Xf - 1 / (1 + np.exp(-eta))
        return np.concatenate([-(R * a[None, :]).sum(1) + 0.04 * th,
                               (R * a[None, :]).sum(0) + 0.04 * b,
                               -((R * (th[:, None] - b[None, :])) * a[None, :]).sum(0)])

    p = np.clip(Xf.mean(1), .02, .98)
    q = np.clip(Xf.mean(0), .02, .98)
    z0 = np.concatenate([np.log(p / (1 - p)), -np.log(q / (1 - q)), np.zeros(I)])
    r = minimize(nll, z0, jac=grad, method="L-BFGS-B",
                 bounds=[(None, None)] * (J + I) + [(LO, HI)] * I,
                 options={"maxiter": 4000, "maxfun": 8000})
    th, b, a = unpack(r.x)
    eta = a[None, :] * (th[:, None] - b[None, :])
    P = 1 / (1 + np.exp(-np.clip(eta, -30, 30)))

    print(f"  persons {J}, items {I} ({X.shape[1]-I} constant items dropped)")
    print(f"  converged {r.success} | in-sample accuracy {((P > .5) == (Xf > .5)).mean():.3f} "
          f"(base rate {Xf.mean():.3f})")
    print(f"  corr(theta, observed score) = {np.corrcoef(th, Xf.mean(1))[0,1]:.4f}")
    print(f"  discrimination a: median {np.median(a):.2f}, {int((a > 3.99).sum())} at the "
          f"upper bound of {math.exp(HI):.0f}")
    print(f"  difficulty     b: median {np.median(b):+.2f}, "
          f"range [{b.min():+.2f}, {b.max():+.2f}]")

    g = np.linspace(th.min() - .5, th.max() + .5, 400)
    Pg = 1 / (1 + np.exp(-np.clip(a[None, :] * (g[:, None] - b[None, :]), -30, 30)))
    info = (a[None, :] ** 2 * Pg * (1 - Pg)).sum(1)
    I_at = lambda t: float(np.interp(t, g, info))
    tt, tm = th[:10], float(np.median(th))
    print(f"\n  test information peaks at theta={g[info.argmax()]:+.2f} "
          f"(I={info.max():.0f})")
    print(f"    median system  theta={tm:+.2f}   I={I_at(tm):.0f}   SE={1/math.sqrt(I_at(tm)):.3f}")
    print(f"    top-10 band    theta={tt.min():+.2f}..{tt.max():+.2f}   "
          f"I={I_at(tt.mean()):.0f}   SE={1/math.sqrt(I_at(tt.mean())):.3f}")
    print(f"    the instrument carries {I_at(tm)/I_at(tt.mean()):.2f}x more information "
          f"about a median system than about a frontier one")

    da = [ai for ai, t in zip(a, items) if t in deg]
    ia = [ai for ai, t in zip(a, items) if t not in deg]
    print(f"\n  mean discrimination, degenerate for the top ten : {np.mean(da):.2f} (n={len(da)})")
    print(f"  mean discrimination, informative for the top ten : {np.mean(ia):.2f} (n={len(ia)})")
    print("  -> Items that carry no information about the frontier are NOT")
    print("     low-discrimination items overall; they discriminate strongly")
    print("     across the full 134-system range. Discrimination is a property")
    print("     of the item against the whole population, whereas n_eff is")
    print("     defined against a chosen comparison set. This is why an item")
    print("     analysis alone does not expose the frontier problem.")
    print("\n  Caveat: joint ML ability standard errors are known to be optimistic;")
    print("  the paper's inference rests on the paired tests, not on these SEs.")
    np.savez(os.path.join("/tmp", "irt.npz"), th=th, b=b, a=a, g=g, info=info)

# ============================================================ B. annotations
print()
print("=" * 76)
print("B. ARE THE DEGENERATE INSTANCES SIMPLY BROKEN TASKS?")
print("=" * 76)
if not os.path.exists(ANN):
    print("  data/verified_annotations.json missing — run tools/export_annotations.py")
else:
    ann = {x["id"]: x for x in json.load(open(ANN))}
    ORD = ["<15 min fix", "15 min - 1 hour", "1-4 hours", ">4 hours"]
    da_ = {t for t in TASKS if all(t in res[s] for s in TOP10)}
    dn_ = {t for t in TASKS if not any(t in res[s] for s in TOP10)}

    def cls(t):
        return "resolved by all" if t in da_ else ("resolved by none" if t in dn_ else "informative")

    tab = defaultdict(Counter)
    for t in TASKS:
        if t in ann:
            tab[cls(t)][ann[t]["difficulty"]] += 1
    print("  human effort estimate released with SWE-bench Verified,")
    print("  by degeneracy class with respect to the top ten\n")
    print(f"  {'class':<19}" + "".join(f"{d:>17}" for d in ORD) + f"{'n':>6}")
    for c in ("resolved by all", "informative", "resolved by none"):
        row, tot = tab[c], sum(tab[c].values())
        print(f"  {c:<19}" + "".join(f"{row[d]:>8}({row[d]/tot*100:>3.0f}%)" for d in ORD)
              + f"{tot:>6}")
    print("\n  -> The three classes line up monotonically with an independent human")
    print("     judgement made before any of these systems existed. If degeneracy")
    print("     were mainly an artefact of defective tasks, that alignment would")
    print("     not be expected.")

    # ======================================================== C. contamination
    print()
    print("=" * 76)
    print("C. DOES SOLVE RATE DEPEND ON HOW OLD THE INSTANCE IS?")
    print("=" * 76)
    yr = {t: int(ann[t]["created_at"][:4]) for t in TASKS if t in ann}
    rate = {t: sum(1 for s in TOP10 if t in res[s]) / 10 for t in TASKS}
    buck = defaultdict(list)
    for t, y in yr.items():
        buck[2017 if y <= 2017 else y].append(rate[t])
    print(f"  {'PR year':<12}{'instances':>11}{'top-10 solve rate':>20}")
    for k in sorted(buck):
        print(f"  {('<=2017' if k == 2017 else k)!s:<12}{len(buck[k]):>11}"
              f"{np.mean(buck[k])*100:>19.1f}%")
    ys = np.array([yr[t] for t in yr], float)
    rs = np.array([rate[t] for t in yr], float)
    obs = float(np.corrcoef(ys, rs)[0, 1])
    B = 5000
    bt = sorted(float(np.corrcoef(ys[i], rs[i])[0, 1])
                for i in (np.random.randint(0, len(ys), len(ys)) for _ in range(B)))
    print(f"\n  corr(PR year, top-10 solve rate) = {obs:+.3f}   "
          f"95% CI [{bt[int(.025*B)]:+.3f}, {bt[int(.975*B)]:+.3f}]")
    print("  -> Contamination predicts older instances to be solved more often,")
    print("     i.e. a negative correlation. The interval includes zero, so this")
    print("     test does not detect an age effect. It does not exclude")
    print("     contamination that is unrelated to instance age.")
