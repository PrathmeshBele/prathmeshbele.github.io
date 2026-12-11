> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 7 of 7. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-6-of-7.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

## 14. Process lessons

- **Write predictions before data, and score them as written.** Many failed as written for understood reasons (E: all four learned hypotheses; Phase 3.0: 8 of 27), and the failures taught as much as the successes.
- **Exact oracles first.** Every main finding was first seen, or confirmed, with an oracle. They also check the code itself: an exact sampler must reproduce the data through every sampler (the trust gates in C, D, E and F).
- **Check the weights.** The unwarmed EMA produced two false findings in B.
- **Floors and calibrated gates.** A naive pass rule would have failed perfect samples 96% of the time in D, and about 84% of the time in F's exact-draw gate as written.
- **One change at a time.** B's training-protocol comparison changed several things at once and could not attribute its gain.
- **Independent review.** Gemini debates (and an independent Claude reviewer when Gemini was unavailable) found real problems in plans, code and readings before results were final.


---

**About the appendices.** Appendices A–C keep the full tables of the 4 December brief unchanged. A few words there differ from the main text: NFE means network calls; "nominal N" is the number of steps per stage; "categorical" means labels; "continuous discrepancy" means the error in the numbers; "correlation Frobenius error" is the size of the difference between the generated and true 32 × 32 correlation matrices; "covariance log-det gap" compares the overall volume (log-determinant) of the generated and true covariance matrices.

## Appendix A: Additional evidence for Dataset A

### Full exact-oracle step sweep

Each cell is **agreement (%) / joint TV**. The oracle evaluations use 4,000 generated samples and a 10,000-row reference. Values are reported point estimates without a repeated-run uncertainty band; tiny differences among near-perfect oracles should not be ranked. Source: A milestone report, Phase 2.

| N | Exact joint | Exact factorized | Exact sequential |
| ---: | ---: | ---: | ---: |
| 1 | 99.95 / 0.002 | 50.15 / 0.498 | 99.98 / 0.007 |
| 2 | 99.98 / 0.002 | 95.10 / 0.049 | 100.00 / 0.009 |
| 4 | 100.00 / 0.007 | 99.10 / 0.009 | 100.00 / 0.015 |
| 8 | 100.00 / 0.009 | 99.85 / 0.007 | 100.00 / 0.008 |
| 16 | 100.00 / 0.012 | 100.00 / 0.022 | 100.00 / 0.012 |
| 32 | 99.98 / 0.015 | 100.00 / 0.008 | 100.00 / 0.015 |
| 64 | 100.00 / 0.012 | 100.00 / 0.011 | 100.00 / 0.009 |

At N=1, sliced W1 is 0.022 / 0.050 / 0.032 for joint / factorized / sequential oracles, respectively. Together with Table A1, this shows small continuous-marginal discrepancy despite the factorized oracle’s failed pairing.

### Raw and EMA weight comparison

Raw values average 12 runs; EMA values average one sampling seed for each of the three trained models. This is a weight diagnostic, not an equal-repeat uncertainty comparison. Source: A corrected Phase 4 re-evaluation.

| Weights | N | Agreement (%) | Joint TV | Coordinate W1 | Sliced W1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 16 | 99.96 | 0.0143 | 0.0854 | 0.0789 |
| EMA | 16 | 99.90 | 0.0205 | 0.4108 | 0.3926 |
| Raw | 64 | 99.99 | 0.0140 | 0.0591 | 0.0547 |
| EMA | 64 | 99.98 | 0.0253 | 0.5933 | 0.5527 |

**Figure A4. Reverse trajectories at N=16.** All three rows end in recognizable category-paired clusters. This figure illustrates multi-step recovery, not the N=1 failures shown in Figure A3. It is an archived illustrative run. Source: A Figure 8.

![A exact joint factorized and learned reverse dynamics at N16](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig8_three_way_reverse_dynamics.png)

## Appendix B: Full Dataset B result grid

All tables use **NFE=64**: parallel N=64, cascade and interleaved N=32. Raw weights, EMA in brackets. Each cell uses one trained model and three evaluation repeats. References come from the 5,000-row reference sets (a 20,000-row diagnostic gives 27.22% and 13.53% for the whole-vector references). Source: B report §6. The original EMA tables at NFE=32 are in the archived B report.

### Mean-column agreement

| β | ρ | Reference | Parallel N=64 | Cascade N=32 | Interleaved N=32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 25.24 | 24.90 (24.88) | 24.98 (25.01) | 25.15 (25.00) |
| 0 | 0.5 | 54.84 | 53.72 (54.59) | 56.94 (58.45) | 55.81 (56.43) |
| 0 | 1 | 84.92 | 85.36 (84.33) | 87.13 (87.39) | 86.23 (85.40) |
| 0.5 | 0 | 25.24 | 24.93 (24.91) | 24.92 (25.01) | 25.17 (24.98) |
| 0.5 | 0.5 | 54.84 | 51.00 (53.26) | 53.78 (56.41) | 52.14 (53.97) |
| 0.5 | 1 | 84.92 | 79.75 (81.19) | 81.10 (83.14) | 80.18 (81.08) |
| 1 | 0 | 25.24 | 25.01 (24.86) | 24.99 (24.78) | 25.00 (25.08) |
| 1 | 0.5 | 54.84 | 37.90 (35.87) | 38.89 (41.13) | 38.49 (36.21) |
| 1 | 1 | 84.92 | 55.58 (58.30) | 56.85 (60.81) | 56.55 (58.17) |

### Whole-vector agreement

| β | ρ | Reference | Parallel N=64 | Cascade N=32 | Interleaved N=32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5 | 12.80 | 12.61 (11.19) | 14.91 (15.98) | 14.07 (12.47) |
| 0 | 1 | 26.02 | 27.19 (24.95) | 32.68 (33.76) | 30.60 (28.08) |
| 0.5 | 0.5 | 12.80 | 6.26 (6.57) | 7.02 (8.12) | 6.53 (6.33) |
| 0.5 | 1 | 26.02 | 15.73 (18.20) | 18.13 (22.17) | 16.61 (17.95) |
| 1 | 0.5 | 12.80 | 0.17 (0.05) | 0.13 (0.12) | 0.16 (0.03) |
| 1 | 1 | 26.02 | 0.95 (1.40) | 1.21 (2.11) | 0.91 (1.25) |

### Continuous fidelity: sliced W1 over its floor, and VR

Floors are 0.03282 at β=0, 0.03743 at β=0.5 and 0.08622 at β=1: descriptive baselines, not calibrated z-scores. At β=1 VR is inflated by wrong labels, which mix clusters inside each label's group.

| β | ρ | W1/floor: P | C | I | VR: P | C | I |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1.8 (9.5) | 2.2 (8.7) | 2.2 (8.8) | 0.94 (0.49) | 0.88 (0.52) | 0.88 (0.53) |
| 0 | 0.5 | 1.6 (10.1) | 2.0 (8.9) | 2.1 (9.2) | 0.94 (0.46) | 0.88 (0.48) | 0.88 (0.49) |
| 0 | 1 | 1.6 (8.3) | 1.8 (6.9) | 2.0 (7.5) | 0.93 (0.52) | 0.86 (0.54) | 0.87 (0.55) |
| 0.5 | 0 | 2.3 (10.0) | 3.3 (9.6) | 3.3 (9.6) | 0.91 (0.50) | 0.84 (0.52) | 0.84 (0.52) |
| 0.5 | 0.5 | 2.3 (9.8) | 3.1 (9.2) | 3.2 (9.4) | 0.91 (0.51) | 0.82 (0.52) | 0.83 (0.52) |
| 0.5 | 1 | 2.3 (9.5) | 2.4 (7.9) | 2.9 (8.8) | 0.89 (0.50) | 0.84 (0.54) | 0.83 (0.53) |
| 1 | 0 | 4.2 (4.0) | 6.4 (6.4) | 6.3 (6.4) | 0.81 (0.65) | 0.68 (0.57) | 0.69 (0.57) |
| 1 | 0.5 | 4.2 (6.4) | 6.1 (7.6) | 6.3 (8.3) | 0.80 (0.56) | 0.67 (0.48) | 0.67 (0.48) |
| 1 | 1 | 4.3 (7.1) | 4.7 (6.0) | 6.2 (8.5) | 0.80 (0.53) | 0.72 (0.54) | 0.68 (0.47) |

With raw weights, parallel has the lowest W1 and the highest VR in all 18 (setting, NFE) comparisons at NFE 32 and 64, and the cascade has the highest agreement in every dependent setting. Under the old synchronous protocol (EMA), parallel N=64 whole-vector agreement at β=1, ρ=1 was 1.13%, so the β=1 failure predates the asymmetric training change.

### The clean-marginal control

At β=0.5, ρ=1, sampling the exact clean conditional yields 85.02% agreement and W1 0.0415. Independently drawing exact terminal modality marginals yields 24.97% agreement and W1 0.0420. This directly demonstrates dependence loss with a good continuous marginal in B. It is a clean-terminal control, not an exact noisy-time oracle for β>0. Source: B report §4.

## Appendix C: Diagnostic extensions for Dataset B

### Directional factorization

β=0.5, ρ=1; **EMA weights** (not re-scored); three evaluation seeds × 5,000 rows. This extension uses its own 5,000-row reference: **85.03% mean-column agreement and 26.58% whole-vector agreement**. Its values should not be substituted into the primary-grid rows. Source: B report §7.1 (the full table with ± values is in the archived technical B report, §11.1).

| NFE | Sampler | Nominal N | Agreement | Whole-vector agreement | Sliced W1 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Parallel joint | 16 | 79.73 ± 0.09% | 15.69 ± 0.62% | 0.3499 ± 0.0006 |
| 16 | Discrete-first, C → X | 8 | 86.75 ± 0.13% | 31.31 ± 0.61% | 0.2984 ± 0.0021 |
| 16 | Interleaved | 8 | 82.87 ± 0.07% | 21.96 ± 0.27% | 0.3800 ± 0.0002 |
| 16 | Continuous-first, learned X → C | 8 | 68.58 ± 0.16% | 4.70 ± 0.23% | 0.4374 ± 0.0040 |
| 16 | Continuous-first, exact p(C given X) | 16 | 77.23 ± 0.06% | 12.01 ± 0.28% | 0.3699 ± 0.0029 |
| 32 | Parallel joint | 32 | 80.55 ± 0.12% | 17.34 ± 0.64% | 0.3393 ± 0.0038 |
| 32 | Discrete-first, C → X | 16 | 84.36 ± 0.10% | 25.22 ± 0.17% | 0.2813 ± 0.0024 |
| 32 | Interleaved | 16 | 81.50 ± 0.21% | 18.74 ± 0.35% | 0.3360 ± 0.0033 |
| 32 | Continuous-first, learned X → C | 16 | 69.72 ± 0.19% | 5.57 ± 0.30% | 0.3699 ± 0.0029 |
| 32 | Continuous-first, exact p(C given X) | 32 | 77.19 ± 0.22% | 12.25 ± 0.72% | 0.3526 ± 0.0025 |

The two continuous-first rows at the same N share identical W1 values by construction: the exact p(C given X) control reuses the coordinates X generated by the learned continuous-first run and changes only how the categories are drawn. For the exact p(C given X) control, the continuous sampler costs N network calls and the final category draw is analytic. NFE excludes that analytic computation. Continuous-first learned generation uses two N-step stages. Its training support differs from the discrete-first cascade, so this is not an isolated ordering test.

**Figure B5. Directional diagnostics across nominal step budgets.** The horizontal axis is N, not matched NFE. Use the table for compute-matched comparisons; the figure additionally shows correlation and covariance discrepancy. Source: B Figure 29.

![B directional factorization agreement and continuous diagnostics](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig29_dataset_b_directional_factorizations.png)

### Density-weighted conditional candidate selection

β=0.5, ρ=1; **EMA weights** (not re-scored); one evaluation seed, so the values are point estimates. Reference agreement is **85.03% / 26.58%** for mean-column / whole-vector agreement. An independent clean control scores 84.92% / 26.02% with W1 0.0374; those are control-sample estimates, not a replacement reference. Source: B report §7.2 (correlation and covariance columns: archived technical B report, §11.2).

| Candidate count M | Agreement | Whole-vector agreement | Sliced W1 | Correlation Frobenius error | Covariance log-det gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 84.43% | 24.62% | 0.2820 | 0.945 | 18.60 |
| 2 | 86.42% | 30.30% | 0.3197 | 1.153 | 21.82 |
| 4 | 88.23% | 35.18% | 0.3385 | 1.267 | 23.66 |
| 8 | 89.42% | 39.26% | 0.3624 | 1.495 | 25.52 |

**Figure B6. More candidates sharpen agreement while worsening W1 and increasing cost.** The implementation uses 16M network evaluations per row (16 steps for each of M candidates), so M is not a matched-compute comparison. Effective sample size rises much more slowly than the candidate count. Reported times are specific to the recorded execution. Source: B Figure 30.

![B candidate selection agreement discrepancy effective sample size and runtime](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig30_dataset_b_candidate_resampling.png)

### Standardized-coordinate retraining

ρ=1 in both targets; each unstandardized/standardized cell has one training seed, final step 35,000 EMA, and three evaluation seeds. VR lists the individual repeat values unless marked pooled; the other metrics average repeats. The unstandardized β=0 cascade N=64 W1 was not supplied in the archived report table. Source: B report §7.3 (per-seed values: archived technical B report, §12).

| Cell / sampler | N | Unstandardized VR by evaluation seed | Standardized VR by evaluation seed |
| --- | ---: | --- | --- |
| β0 cascade | 16 | 0.538 / 0.549 / 0.540 | 0.486 / 0.494 / 0.492 |
| β0 cascade | 32 | 0.545 / 0.545 / 0.543 | **0.467 / 0.475 / 0.470** |
| β0 cascade | 64 | 0.509 / 0.507 / 0.514 | 0.426 / 0.429 / 0.427 |
| β0 parallel | 32 | 0.551 / 0.556 / 0.543 | 0.487 / 0.492 / 0.477 |
| β0 parallel | 64 | 0.514 / 0.513 / 0.518 | 0.436 / 0.436 / 0.439 |
| β0.5 cascade | 16 | 0.540 / 0.550 / 0.533 | 0.534 / 0.535 / 0.529 |
| β0.5 cascade | 32 | 0.547 / 0.542 / 0.541 | 0.525 / 0.525 / 0.533 |
| β0.5 parallel | 32 | 0.528 (pooled) | 0.524 / 0.538 / 0.521 |

| Cell / sampler | N | Agreement unstd. → std (%) | Whole-vector unstd. → std (%) | W1 unstd. → std |
| --- | ---: | ---: | ---: | ---: |
| β0 cascade | 16 | 88.58 → 89.94 | 37.32 → 42.11 | 0.2084 → 0.2357 |
| β0 cascade | 32 | 87.39 → 88.94 | 33.76 → 38.88 | 0.2264 → 0.2688 |
| β0 cascade | 64 | 86.4 → 88.02 | 30.9 → 36.05 | — → 0.3157 |
| β0 parallel | 32 | 84.43 → 85.92 | 25.57 → 29.37 | 0.2481 → 0.2873 |
| β0 parallel | 64 | 84.33 → 85.86 | 24.95 → 28.90 | 0.2730 → 0.3276 |
| β0.5 cascade | 16 | 84.19 → 85.91 | 24.65 → 29.05 | 0.2833 → 0.2840 |
| β0.5 cascade | 32 | 83.14 → 84.67 | 22.17 → 25.88 | 0.2939 → 0.3063 |
| β0.5 parallel | 32 | 80.31 → 82.33 | 16.85 → 20.55 | 0.3390 → 0.3320 |

The β=0 cascade N=32 standardized VR fails the pre-registered ≥0.80 success criterion and lies below the 0.60 failure threshold. Because feature rescaling changes the effective loss balance, the result does not isolate scale from loss weighting.

**Re-scored with raw weights (29 November).** β=0 cascade, raw weights with EMA in brackets; mean of 3 evaluation seeds. The failure above was an EMA effect.

| Cascade N | Unstandardized VR | Standardized VR | Unstandardized agreement (%) | Standardized agreement (%) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.761 (0.542) | 0.750 (0.491) | 88.56 (88.58) | 88.92 (89.94) |
| 32 | 0.861 (0.545) | 0.849 (0.471) | 87.13 (87.39) | 87.46 (88.94) |
| 64 | 0.922 (0.510) | 0.913 (0.427) | 86.34 (86.44) | 86.40 (88.02) |

### Synchronous versus asymmetric training

Parallel N=64, matched target and training seed 42; **EMA weights** (the synchronous models were not re-scored). Source: B report §6 (ratios; the W1 values are in the archived technical B report, §6). This comparison bundles training-support, RNG, and validation changes.

| β / ρ | Synchronous W1 | Asymmetric W1 | Asymmetric / synchronous |
| --- | ---: | ---: | ---: |
| 0 / 1 | 0.2460 | 0.2730 | 1.11 |
| 0.5 / 0 | 0.3991 | 0.3756 | 0.94 |
| 0.5 / 0.5 | 0.3182 | 0.3676 | 1.16 |
| 0.5 / 1 | 0.2998 | 0.3557 | 1.19 |
| 1 / 1 | 0.3566 | 0.6088 | 1.71 |

### Continuous correlations and reverse trajectories

**Figure B7. A single-condition correlation diagnostic (EMA weights).** Reference and generated 32×32 correlations at β=0.5, ρ=1; parallel N=16, evaluation seed 11001, final step-35,000 asymmetric checkpoint. This is not a seed or sampler average. Source: central asymmetric run, Figure 15.

![B continuous correlation matrices and absolute differences](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig15_dataset_b_correlation_comparison.png)

**Figure B8. Reverse trajectories in a two-coordinate projection (EMA weights).** Central target; parallel and discrete-first cascade, both at N=16. This means NFE=16 for parallel and 32 for cascade, so the figure is not compute matched. The cascade’s coordinates are generated after its categories have been sampled. A two-dimensional projection cannot establish full 32-dimensional fidelity. Source: B Figure 18.

![B projected reverse trajectories](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig18_dataset_b_reverse_trajectories.png)


---

## Appendix D: Phase 3.0 predictions

The GO 0 predictions were written on 5 December, before any data was read; their scoring rules were fixed on 9 December, before any estimate was read. Source: Phase 3.0 report §9.

| Id | Prediction (shortened) | Result |
| --- | --- | --- |
| P-G0-1 | DP-DDIM-lead abs keeps < 0.8 at N = 100 on both tasks | **holds** (0.48, 0.52) |
| P-G0-2 | its primary cell is UNDER at 8, 10 and 16 on both tasks | **holds** |
| P-G0-3 | FM-Euler-u abs is GO on both tasks | **holds** |
| P-G0-4 | native keeps more than abs at N 16, and native is GO, on both tasks | **fails**: native keeps more (0.77 against 0.35 and 0.38), but Square native is UNCLEAR |
| P-G0-5 | z-scores keep more than DP's normaliser in all 4 action spaces, both tasks | **holds** (8 of 8) |
| P-G0-6 | step increments under z-scores keep ≥ 0.8 at N 16 on at least one task | **holds** (0.84, 0.85) |
| P-G0-7 | no solver/schedule warning fires | **fails** (§9.5) |
| P-G0-8 | Consistency Policy's teacher sampler over-disperses at some N in 8–16 | **fails**: R is 0.0008–0.005 (abs); its pinned code starts from unit noise instead of noise at σ_max = 80 |
| P-G0-9 | Square keeps less than Can (abs, N 16) | **fails** (0.38 against 0.35) |
| P-G0-10 | each MH group keeps more than its task's PH set | **fails** (1 of 6) |
| P-G0-11 | at least one Tier A GO on each task | **holds** |
| P-REP-0 | the one-step simulator check raises no mismatch flag | **holds** (rerun) |

**The other Phase 3.0 predictions.** Hold: P-ENV-1 and 2 (pinned code and environments), P-DATA-1 and 2 (demo counts and lengths), P-REP-1 and 2 (fresh observations; open-loop replay succeeds in at least 80% of PH demos), P-TOK-3 and 4 (MH regrasps more than PH; timing uncertainty in at least 10% of steps), P-D2-1 to 3 (second-domain audit). Fail: P-REP-3 (DP's first absolute action), P-TOK-1 and 2 (Square's subtask labels). Split: P-G0-0 (closed-form check passed, estimator check failed).

---

## Sources

Every number in this report comes from the documents below or from the research log entries they name.

- **Dataset A:** [A report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md): oracle sweep, derivations, and the corrected multi-seed raw/EMA evaluation (Table A2, Figure A2). The older archived Figure 9 shows different numbers and is not used.
- **Dataset B:** [B report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) (rewritten 29 November; the β = 1 values at 32 calls come from `outputs/dataset_b/raw_vs_ema_grid/asym_beta_1.0_rho_1.0/results.json`), with its [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-1-of-2.md). The raw-weight numbers come from an inference-only re-scoring of the saved checkpoints (`scripts/dataset_b_raw_vs_ema.py`; log `EXP-20261129-B-RAWEMA`). The earlier technical version is in `docs/archive/`.
- **Dataset C:** [C report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md): every C number except the floors in Table C4, which come from the archived technical version (`docs/archive/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22.md`). Figures C5 and C7 were replotted from that version's tables (C7 shows the parallel sampler's validity as 0.974, where the current report prints 0.976). Figures C2, C3, C4 and C6 are its Figures 37, 32, 33 and 32g. The C report's appendix describes the audits and the independent verification.
- **Literature (A–C):** Claude deep research and Neon deep research. The variance numbers in §2.3 come from a closed-form calculation with this project's schedule (B report §5.4); the "missing term added back" row comes from the [D plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md).
- **Dataset D:** [D report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_MILESTONE_REPORT.md) (all oracle-phase numbers), [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md), [data report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_DATA_REPORT.md) (Figures D1 and D2 are its Figures D2 and D5) and [plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md).
- **Dataset E:** [E report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) (every E number unless marked; Figures E1–E9 are its Figures E1, E6, E12, E14, E8, E16, E10, E11 and E20), with the [data](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_DATA_REPORT.md), [oracle-phase](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) and [learned-phase](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md) reports, the [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md), the [problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md), the literature review and the [rollout gallery](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ROLLOUT_GALLERY-part-1-of-2.md) (Animations E-A and E-C are its J-core row 0 of kinds A and E).
- **Phase 3.0:** [Phase 3.0 report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-1-of-2.md) (verdicts, method, competitors, anticipation, predictions; Figures P3 and P4 are its Figures 4 and 5), the [meeting pack](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_MEETING_PACK.md) (Figures P1, P2 and P5 are its Figures 1, 2 and 3; Table P2; the lower-floor table, log `EXP-20261209-P3-FLOOR-EXPLORATORY`; the HDP check), the [3.1 budget request](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_1_BUDGET_REQUEST.md) and the [plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-1-of-3.md). Log: `EXP-20261209-P3-GO0-VERDICTS`, `EXP-20261209-P3-BUILD-COMPARISON`, `EXP-20261209-P3-REPLAY-FRESH`.
- **Blueprint 1 and Dataset F:** [statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/BLUEPRINT1_STATEMENT.md), [F spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-1-of-3.md), [F gate note](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_GATE_NOTE.md) (verdict, cells, follow-ups; Figure F1), the barrier table `outputs/dataset_f/barrier_table.md`, and Table F1 from the log. Log: `EXP-20261209-F-GRID`, `REVIEW-20261209-F-VERDICT`, `EXP-20261210-F-PREMEETING`, `EXP-20261210-F-PREMEETING-2`, `EXP-20261210-F-STRUCTURED-BRANCH`.
- **Option 2:** [plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/OPTION2_PLAN.md) and log `EXP-20261210-OPT2-A1` (Table O1).
- **Meeting figures:** [16 December figures](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/MEETING_FIGURES_DEC16.md).

Figures keep their original numbers inside the images. This report uses A1–A4, B1–B8, C1–C7, D1–D2, E1–E9, P1–P5 and F1 for their role here. Figures in `assets/` were redrawn from reported numbers or illustrate the design; no figure shows a new experiment.

> End of the document.
