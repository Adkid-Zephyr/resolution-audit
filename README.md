# Reproduction package

Analysis for [Coding Agents Have Converged](https://arxiv.org/abs/2609.17394).

## Revised calculations

The 264 historical verdict files are pinned by relative path and SHA-256 in
`release/inputs.json`. Ten count-only Multimodal summaries are excluded from
per-instance tests. We use the original released 61-row mapping in
`release/factorial_design.csv` rather than re-reading mutable metadata.
The upstream download revision postdates collection but all 264 files are
checked against the study hashes before analysis. Use a clean checkout.

* Lite includes 300 cases, including pallets__flask-5063. The top-ten mean is 54.1%.
* KR-20 uses the full item set and population variance for both terms. Verified
  top-10/20/50 estimates are 0.414, 0.705 and 0.937.
* The factorial analysis uses 100,000 paired task bootstrap draws per contrast,
  cell means for the primary results and best cells for sensitivity. The family
  of nine contrasts gives six and five Holm rejections respectively.
* Keeping 209 tasks selected on the top 20 changes ten of the original 29 adjacent
  discordance counts in the top 30. Across 435 pairs the raw count changes from
  194 to 154, and the Holm count from 41 to 30. Both adjacent counts remain zero.
* The earlier analysis remains available at commit aaf8b63.

Everything here runs on **public data only**: the per-instance evaluation results
that were released with the selected SWE-bench submissions
(<https://github.com/SWE-bench/experiments>). No API keys, no model access and no
private data are required, and nothing needs to be re-run on a GPU.

## Quick start

```bash
./fetch_data.sh                      # fetch and verify the pinned public results
pip install -r requirements.txt
python3 analysis/p3_final.py         # Table 2: degeneracy, null control, KR-20
python3 analysis/p5_factorial.py     # Sec. 4: model x scaffold, tiers
python3 analysis/p6_convergence.py   # Sec. 3.2 nesting, Sec. 4.3 profile, MDE
python3 analysis/p9_tiers_robust.py  # Sec. 5: Holm correction + linkage check
python3 analysis/p10_irt_annotations.py   # Sec. 3.3: IRT, task quality, contamination
python3 analysis/p11_what_would_it_take.py  # Sec. 6.1: the design criterion
python3 analysis/fig2_redesign.py    # Fig. 2 (solve matrix, asserts 285/51/164)
python3 analysis/fig4_redesign.py    # Fig. 4 (retirement counterfactual)
```

`p10` additionally needs `scipy` for the IRT fit; without it that one section is
skipped and the other two still run. `data/verified_annotations.json` (human
effort estimates and PR dates, from the public `princeton-nlp/SWE-bench_Verified`
dataset) ships with this package; `tools/export_annotations.py` regenerates it.

See p3_final.py for the item statistics and p5_factorial.py for the interaction and removal checks. Random
seeds are fixed, so bootstrap and permutation results are reproducible exactly.

## What is where

| script | paper section |
|---|---|
| `p3_final.py` | Table 2 — degenerate instances, independence control, KR-20 |
| `p5_factorial.py` | Sec. 4 — model x scaffold spreads, interaction, tier construction |
| `p6_convergence.py` | Sec. 3.2 nesting, Sec. 4.3 profile lift, Sec. 6.2 MDE |
| `p9_tiers_robust.py` | Sec. 5 — Holm-Bonferroni and linkage-rule robustness |
| `p10_irt_annotations.py` | Sec. 3.4 — 2PL IRT, task-quality and contamination tests |
| `p11_what_would_it_take.py` | Sec. 6.1 — how much benchmark separation would cost |
| `p8_figures_v2.py` | Figures 2-6 |
| `p0_neff_gate.py`, `p2b_extended.py`, `p2c_reliability.py` | supporting analyses |

## Released data

| file | contents |
|---|---|
| `release/tiers_verified_top30.csv` | full tier membership for the SWE-bench Verified top thirty |
| `release/factorial_design.csv` | the 61 submissions with a normalised (scaffold, model) pair |

## Notes on the input data

* Ten of the twenty-two Multimodal submissions record `resolved` as an integer
  count rather than a list of instance identifiers and cannot support
  per-instance analysis; they are skipped, and the count is reported.
* Model tags require manual normalisation (`claude-sonnet-4` and
  `claude-4-sonnet` denote the same model). The mapping is in
  `norm_model()` in `p5_factorial.py` and `p8_figures_v2.py`.
* Scaffold names are derived from submission directory names; the derivation is
  `scaffold_of()` in the same files, and the resulting assignment is released in
  full in `release/factorial_design.csv` so it can be checked.

## Validation

CI checks Python syntax, the released CSV schemas, annotation uniqueness, and
cross-file submission membership without downloading the upstream dataset. Full
paper reproduction still requires `./fetch_data.sh` as shown above.
