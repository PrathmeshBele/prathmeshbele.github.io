> Plain text version of "Dataset B Final Milestone Report: Nonlinear Mixed Tabular Diffusion", part 2 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-1-of-4.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-3-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20.html)

### Variance deficits remain after classification recovery

For each observed four-coordinate block g and category k, the saved variance ratio is `trace(Cov_generated[X_g|C_g=k])/trace(Cov_reference[X_g|C_g=k])`. The following ratios are medians over the 32 group/category combinations and three repeats. Conditioning on only C_g is a partial-conditional diagnostic after cross-group nonlinear mixing.

| Asymmetric sampler | N | NFE | Agreement (%) | Median conditional variance ratio | Whole-vector agreement (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| parallel_factorized | 1 | 1 | 25.13 | 0.000369 | 0.00 |
| sequential_cascade | 1 | 2 | 96.75 | 0.101673 | 74.21 |
| parallel_factorized | 32 | 32 | 80.31 | 0.528047 | 16.85 |
| sequential_cascade | 16 | 32 | 84.19 | 0.540922 | 24.65 |
| sequential_cascade | 32 | 64 | 83.14 | 0.542287 | 22.17 |
| interleaved | 16 | 32 | 81.46 | 0.523253 | 18.77 |

At beta zero/rho one, asymmetric cascade N=1 retains a median ratio of only **0.000252**, directly demonstrating near-zero within-category block variance in that linear setting. At the central nonlinear target, the N=1 ratio is larger because variation over the other categorical entries can also affect a block; it is still substantially below reference.

MSE predicts a conditional mean at the uninformative continuous endpoint, and the final Gaussian bridge has zero variance. This explains why a one-step neural update is not an exact conditional draw. The new measured covariance ratios support variance-shrinkage concerns. They also show that **multi-step generation does not fully restore target variance**: central ratios remain around 0.52–0.54 at the tested higher budgets. Agreement close to reference is therefore insufficient evidence of a solved joint distribution.

The law of total covariance shows how point-estimate reverse transitions can underestimate posterior uncertainty:
$$\mathrm{Cov}(X_s \mid X_t, C_t) = \mathbb{E}_{X_0 \mid X_t, C_t}\left[\mathrm{Cov}(X_s \mid X_t, X_0)\right] + \mathrm{Cov}_{X_0 \mid X_t, C_t}\left(\mathbb{E}[X_s \mid X_t, X_0]\right)$$
A bridge parameterized by a point prediction $\hat{X}_0 = \mathbb{E}_\theta[X_0 \mid X_t, C_t]$ keeps only the first term, the bridge noise variance. It drops the second term, which comes from posterior uncertainty in $X_0$. This explains the severe shrinkage at N=1, where the omitted term is the whole posterior spread.

**Exact-oracle decomposition at β=0.** At β=0 the flow is the identity. Given clean categories, the noisy posterior is then closed-form:
- at ρ=1, a Gaussian per block;
- at ρ=0.5, a two-branch mixture (paired Gaussian, or independent per-group mixtures).

An exact denoiser was passed through the *unchanged* cascade sampler code in two variants:
- a **posterior-mean oracle**: the standard reverse step with the exact $\mathbb{E}[X_0 \mid X_t, C]$, i.e. a perfect version of what the network is trained to output;
- a **posterior-sampling oracle**: draws $X_0$ from the exact posterior at each step.

They are compared with the learned asymmetric cascade at the same cells. Oracle values are mean ± SD over 3 seeds × 5,000 rows; learned values are the means of the saved evaluation repeats. Source: `outputs/dataset_b/report_audit/beta0_oracle_variance_test.json`, from `scripts/diagnostics/beta0_oracle_variance_test.py`.

| Cell | $N$ | Posterior-mean oracle: VR / agreement / vector | Learned cascade: VR / agreement / vector | Posterior-sampling oracle: VR / agreement / vector |
| :--- | ---: | :---: | :---: | :---: |
| β0/ρ1 (ref 85.03 / 26.58) | 1 | 0.000 / 96.81 / 74.47 | 0.000 / 96.76 / 74.12 | 1.007 / 85.10 / 27.17 |
| | 4 | 0.430 / 93.95 / 60.47 | 0.369 / 93.46 / 57.71 | 1.004 / 85.23 / 27.30 |
| | 16 | 0.774 / 88.69 / 37.96 | 0.542 / 88.58 / 37.32 | 1.010 / 85.10 / 27.27 |
| | 32 | 0.880 / 87.09 / 32.53 | 0.543 / 87.39 / 33.76 | 1.009 / 85.03 / 26.50 |
| | 64 | 0.940 / 86.29 / 30.14 | — | 1.011 / 85.10 / 26.82 |
| β0/ρ0.5 (ref 54.74 / 13.12) | 1 | 0.000 / 84.27 / 20.92 | 0.000 / 84.20 / 20.83 | 1.003 / 55.07 / 13.71 |
| | 4 | 0.421 / 69.59 / 30.19 | 0.335 / 70.39 / 27.11 | 1.003 / 54.89 / 13.51 |
| | 16 | 0.779 / 59.83 / 18.97 | 0.495 / 60.01 / 17.63 | 1.000 / 55.39 / 13.49 |
| | 32 | 0.882 / 57.34 / 16.19 | 0.487 / 58.45 / 15.98 | 1.001 / 55.29 / 13.23 |
| | 64 | 0.936 / 56.91 / 15.29 | — | 1.002 / 54.74 / 13.29 |

VR = median conditional trace-variance ratio; agreement and vector agreement in %. Learned cascade N=64 was not evaluated, because of the NFE cap.

Three conclusions follow:
1. **The sampler, noise process and metric are sound.** The posterior-sampling oracle reproduces the target at every N: VR ≈ 1.00, with agreement and vector agreement at the reference.
2. **The cascade's agreement overshoot is a property of the posterior-mean reverse kernel, not a learned-model defect.** The exact posterior-mean oracle overshoots by the same amount as the learned model at every budget, for example 88.69% vs 88.58% at ρ=1, N=16. The overshoot decays only slowly with N (86.29% at N=64) and disappears with posterior sampling. This is the omitted second term of the law of total covariance: it shrinks within-cluster spread and moves points away from decision boundaries.
3. **The large-N variance deficit is learned-denoiser error.** With an exact mean, VR rises towards 1 as N grows (0.77 → 0.88 → 0.94). The learned cascade instead plateaus at about 0.54 (ρ=1) and 0.49 (ρ=0.5). At N=16 roughly half the shortfall is discretization and half is denoiser error; by N=32 the denoiser accounts for most of it.

Further observations:
- The deficit does not depend on the nonlinearity. The median ratio at ρ=1 is 0.52/0.51/0.53 for parallel N=64 and 0.54/0.54/0.54 for cascade N=32 at β=0/0.5/1, and it also appears in the synchronous models. Flow curvature and conditioning therefore cannot explain it.
- The learned model matches the exact-mean oracle on *agreement* while falling short on *variance*. Its errors therefore mostly preserve which side of the Bayes boundary points fall on, while contracting their spread.
- One candidate cause was that the continuous features are not standardized (reference feature SD ≈ 1.6 at β=0.5), yet they enter a variance-preserving process with a unit-variance prior. This was tested and rejected (§12): standardized training lowered VR.

## 6. Full asymmetric 3×3 grid at matched NFE=32

Each cell below uses training seed 42. P32 denotes parallel N=32; C16 cascade N=16; I16 interleaved N=16. Each uses 32 denoiser calls per trajectory. Agreement is a two-sided reference diagnostic; being numerically larger is not necessarily better.

| beta | rho | Reference agreement (%) | P32 agreement (%) | C16 agreement (%) | I16 agreement (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.0 | 25.24 | 24.79 ± 0.09 | 25.07 ± 0.22 | 24.99 ± 0.05 |
| 0.0 | 0.5 | 54.84 | 54.20 ± 0.24 | 60.01 ± 0.04 | 57.54 ± 0.31 |
| 0.0 | 1.0 | 84.92 | 84.43 ± 0.04 | 88.58 ± 0.05 | 86.10 ± 0.13 |
| 0.5 | 0.0 | 25.24 | 24.96 ± 0.16 | 25.10 ± 0.22 | 25.18 ± 0.19 |
| 0.5 | 0.5 | 54.84 | 52.28 ± 0.31 | 58.21 ± 0.24 | 54.91 ± 0.15 |
| 0.5 | 1.0 | 84.92 | 80.31 ± 0.28 | 84.19 ± 0.18 | 81.46 ± 0.08 |
| 1.0 | 0.0 | 25.24 | 25.07 ± 0.25 | 25.04 ± 0.35 | 25.16 ± 0.23 |
| 1.0 | 0.5 | 54.84 | 35.75 ± 0.27 | 42.25 ± 0.18 | 36.57 ± 0.07 |
| 1.0 | 1.0 | 84.92 | 57.89 ± 0.12 | 61.91 ± 0.16 | 58.91 ± 0.17 |

Whole-vector agreement, the branch- and joint-sensitive counterpart (all eight columns match the Bayes rule), is shown for the dependent cells. The reference is computed on 20,000 exact rows; at ρ=0 both reference and samplers are ≈0. Source: `outputs/dataset_b/report_audit/vector_agreement_grid.json`, from `scripts/diagnostics/vector_agreement_grid.py`.

| beta | rho | Reference vector agreement (%) | P32 (%) | C16 (%) | I16 (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.5 | 13.53 | 10.46 ± 0.28 | 17.63 ± 0.36 | 13.28 ± 0.62 |
| 0.0 | 1.0 | 27.22 | 25.57 ± 0.58 | 37.32 ± 0.50 | 29.88 ± 0.60 |
| 0.5 | 0.5 | 13.53 | 5.75 ± 0.67 | 8.63 ± 0.35 | 6.64 ± 0.21 |
| 0.5 | 1.0 | 27.22 | 16.85 ± 0.74 | 24.65 ± 0.83 | 18.77 ± 0.34 |
| 1.0 | 0.5 | 13.53 | 0.05 ± 0.04 | 0.16 ± 0.09 | 0.06 ± 0.02 |
| 1.0 | 1.0 | 27.22 | 1.12 ± 0.09 | 2.21 ± 0.22 | 1.53 ± 0.06 |

The sampler closest to the reference changes with the cell: parallel at β0/ρ1, interleaved at β0/ρ0.5, cascade at β0.5. The cascade overshoots whenever the target is linear (β=0). At β=1 every sampler almost completely fails to reproduce joint category vectors, at under 10% of the reference rate. That failure is much starker than the mean-column deficit suggests.

The corresponding continuous discrepancies are:

| beta | rho | P32 sliced W1 | C16 sliced W1 | I16 sliced W1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.0 | 0.0 | 0.2868 ± 0.0025 | 0.2827 ± 0.0011 | 0.2801 ± 0.0012 |
| 0.0 | 0.5 | 0.3012 ± 0.0022 | 0.2783 ± 0.0022 | 0.2843 ± 0.0010 |
| 0.0 | 1.0 | 0.2481 ± 0.0026 | 0.2084 ± 0.0026 | 0.2328 ± 0.0008 |
| 0.5 | 0.0 | 0.3627 ± 0.0039 | 0.3791 ± 0.0043 | 0.3764 ± 0.0011 |
| 0.5 | 0.5 | 0.3548 ± 0.0033 | 0.3528 ± 0.0057 | 0.3630 ± 0.0005 |
| 0.5 | 1.0 | 0.3390 ± 0.0029 | 0.2833 ± 0.0042 | 0.3326 ± 0.0012 |
| 1.0 | 0.0 | 0.5459 ± 0.0096 | 0.8262 ± 0.0115 | 0.8247 ± 0.0038 |
| 1.0 | 0.5 | 0.7138 ± 0.0079 | 0.8652 ± 0.0106 | 0.9284 ± 0.0025 |
| 1.0 | 1.0 | 0.7529 ± 0.0070 | 0.6571 ± 0.0144 | 0.9190 ± 0.0046 |

![Figure 20: Matched-compute full-grid discrepancies](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig20_dataset_b_agreement_ablations.png)

*Figure 20: Refreshed for all nine asymmetric cells at NFE=32. Top: signed agreement minus reference, in percentage points; positive values denote excess agreement. Bottom: W1 divided by the target-matched empirical floor. The ratios are descriptive multiples, not calibrated goodness-of-fit scores. This figure makes agreement overconcentration and continuous error visible together.*

The grid qualifies the central result:

- **Linear/full dependence (beta zero/rho one):** P32 agreement is 84.43%, close to the 84.92% reference. C16 gives 88.58%, an overshoot of 3.66 points, although C16 has lower W1 (0.2084 versus 0.2481). Whole-vector agreement shows the same overshoot more strongly: 37.3% against 27.2% (P32: 25.6%). Cascade improves one diagnostic while moving another away from target.
- **Moderate nonlinearity/partial dependence (beta 0.5/rho 0.5):** I16 agreement is 54.91%, close to the 54.845% reference. C16 overshoots to 58.21%; P32 undershoots to 52.28%. W1 is similar across methods (0.3528–0.3630), well above the 0.0374 floor. This cell does not support a uniform cascade ranking. Mean-column agreement cannot see the row-level branch (§4), so whole-vector agreement is needed here:
   - Whole-vector agreement: reference 13.5%, C16 8.6%, I16 6.6%, P32 5.8%.
   - On this branch-sensitive metric cascade is closest, but all three samplers reproduce less than 65% of the reference branch structure.
   - Generating C first is itself exact, since p(C) is the correct marginal. The cascade's mean-column overshoot comes from its p(X|C) stage, and at β=0 it is reproduced by an exact posterior-mean denoiser (§5: 59.83% oracle vs 60.01% learned at N=16, β0/ρ0.5). The overshoot is therefore a property of the point-estimate reverse kernel rather than a learned failure to represent the independent branch. Whether the same holds at β=0.5 could not be checked, since no exact oracle exists there.
   - How interleaved's near-reference mean-column agreement arises is not established.
- **High nonlinearity/partial dependence (beta one/rho 0.5):** C16 improves agreement to 42.25% versus P32 at 35.75%, but worsens W1 to 0.8652 versus 0.7138. Both remain far from reference agreement 54.845%. Whole-vector agreement is essentially zero for all samplers (≤0.16% vs 13.5%).
- **High nonlinearity/full dependence (beta one/rho one):** At NFE=64, P64, C32, and I32 give agreement 58.30%, 60.81%, and 58.17%, and W1 0.6088, 0.5133, and 0.7351 respectively. C32 improves both these diagnostics relative to P64, but remains 24.11 percentage points below reference. *Mechanistic Hypothesis:* At $\beta=1.0$, Jacobian condition numbers reach 363.35 on probe rows, which can starve compressed directions under unweighted Euclidean MSE. Furthermore, by Jensen's inequality on curved manifolds, $F_\beta(\mathbb{E}[Z_0]) \neq \mathbb{E}[F_\beta(Z_0)]$, suggesting that predicting the conditional mean $\mathbb{E}[X_0 \mid X_t, C_t]$ may pull reverse trajectories off curved density ridges into lower-density interiors. These curvature and condition-number effects remain plausible mechanistic hypotheses rather than uniquely isolated causes of the high-$\beta$ degradation. The loss of *joint* structure in this cell is not caused by the asymmetric training change: whole-vector agreement is 1.13% for the synchronous parallel N=64 sampler and 1.40% for the asymmetric one, against 27.2% reference. The conditional variance deficit is the same at β=0 as at β=1 (§5), so curvature does not explain that deficit either; what drives the high-β joint failure remains open.
- **Independent targets (rho zero):** At NFE=32, generated agreement spans 24.79%–25.18% across the three nonlinearities and three samplers, compatible with the 25% null. Low covariance-entropy proxy gaps are consistent with this result. Neither chance-like classification nor covariance summaries certify full generated independence. At beta one/rho zero, cascade and interleaved continuous fidelity is markedly worse than parallel (W1 0.8262 and 0.8247 vs 0.5459, about 51% worse), even though there is no dependence to model.
- **Training-protocol cost:** parallel N=64 sliced W1, synchronous vs asymmetric training, same target and seed:

  | beta/rho | Synchronous | Asymmetric | Ratio |
  | --- | ---: | ---: | ---: |
  | 0/1 | 0.2460 | 0.2730 | 1.11 |
  | 0.5/0 | 0.3991 | 0.3756 | 0.94 |
  | 0.5/0.5 | 0.3182 | 0.3676 | 1.16 |
  | 0.5/1 | 0.2998 | 0.3557 | 1.19 |
  | 1/1 | 0.3566 | 0.6088 | 1.71 |

  Asymmetric training buys supported cascade conditioning at a parallel-W1 cost in four of five cells, which is large at high β. The asymmetric protocol also changed RNG streams and validation references, so the cause is not isolated. The table is reproduced by `scripts/diagnostics/sync_vs_asym_w1.py`.

Increasing N does not monotonically improve every diagnostic. For the central cascade, agreement descends from above reference at N=8 to below reference at N=16/32; W1 is smallest at N=16 among the saved cascade budgets. At high beta, W1 can improve with more steps while target-agreement discrepancy worsens. No universal optimal step count is established, and the full curves remain available.

## 7. Corrected synchronous controls and uncertainty across training seeds

The corrected seed-42 synchronous results, with final-step EMA weights and matching references, are retained here to document the original models rather than discard them:

| beta | rho | Reference (%) | Parallel N=64 agreement (%) | Parallel N=64 W1 | Cascade N=32 agreement (%) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.0 | 1.0 | 84.92 | 84.76 ± 0.13 | 0.2460 ± 0.0011 | 68.26 ± 0.02 |
| 0.5 | 0.0 | 25.24 | 24.83 ± 0.12 | 0.3991 ± 0.0005 | 25.05 ± 0.12 |
| 0.5 | 0.5 | 54.84 | 52.76 ± 0.22 | 0.3182 ± 0.0003 | 34.64 ± 0.29 |
| 0.5 | 1.0 | 84.92 | 81.03 ± 0.16 | 0.2998 ± 0.0003 | 63.80 ± 0.49 |
| 1.0 | 1.0 | 84.92 | 56.62 ± 0.38 | 0.3566 ± 0.0031 | 42.50 ± 0.38 |

At the central target, averaging each model's three sampling repeats before computing variation over training seeds 42/10/99 gives:

| Sampler | N | Mean agreement (%) ± training-seed SD (pp) | Mean sliced W1 ± training-seed SD |
| --- | ---: | ---: | ---: |
| parallel_factorized | 16 | 79.82 ± 0.24 | 0.3187 ± 0.0043 |
| parallel_factorized | 64 | 81.21 ± 0.33 | 0.2952 ± 0.0091 |
| sequential_cascade | 32 | 61.81 ± 1.78 | 0.4437 ± 0.0059 |
| sequential_cascade | 64 | 62.10 ± 2.02 | 0.4626 ± 0.0068 |

The asymmetric grid has no corresponding independent-training-seed replication. Existing synchronous multi-seed results remain useful evidence about that baseline, but cannot be transferred into a robustness claim for asymmetric training.

## 8. Noise-grid, geometry, and cost diagnostics

The 30-point denoising grid spans six continuous noise times and five categorical noise times, with both raw and scale-normalized coordinate MSE. For the central model at `(t_X,t_C)=(1,0)`, normalized MSE falls from 0.7499 under synchronous training to 0.6255 under asymmetric training; at `(0.5,0)` it falls from 0.2153 to 0.1925. At `(0.5,0.5)` it is similar (0.2088 versus 0.2101). These observations are consistent with improved off-diagonal conditioning, with the training-protocol caveat already stated.

Bounded float64 flow checks have inverse reconstruction errors at most about 1.6e-14 on 256 reference rows. On the four saved Jacobian probe rows, maximum condition numbers are 1.00, 11.85, and 363.35 for beta zero/half/one. These probes document increasing coordinate conditioning difficulty on that subset; they are not global bounds or proof that conditioning is the dominant source of generative error. In particular, one scalar denoising-MSE summary cannot explain all downstream sampling behavior.

Evaluation uses one warmup batch per sampler/budget and explicit device synchronization around sampling. Recorded inference times exclude CPU transfer, metrics, and plotting. Actual per-batch model calls were checked against N or 2N, including tail batches. Most asymmetric runs were evaluated on T4; the beta zero/rho half and beta half/rho half cells used Titan RTX. Wall times should be compared within a fixed checkpoint/device, not ranked across those hardware classes without normalization.

The stored successful learned-sampling records sum to **6.99 hours** of synchronized sampling intervals: 3.23 hours for synchronous models and 3.76 hours for asymmetric models. This excludes warmup, training, failed/unsaved work, and other overhead, and is not a complete GPU accounting bill. The 1,000-step warm profile measured 0.2688 seconds/step on an A100 MIG device and projected 23.52 training GPU-hours for nine runs on that device; the actual T4/Titan training mix differs, so the projection is not the measured total study cost.

## 9. Visual evidence and artifact interpretation

![Primary asymmetric sweep](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig14_dataset_b_step_budget_sweep.png)

*Primary sweep: agreement, W1, continuous target log-density, and synchronized sampling time. Equal N on this source plot means different NFE across samplers; Figure 19 provides the matched-NFE view. The cascade/interleaved curves stop at N=32 because of the NFE cap.*

![High-nonlinearity partial-dependence sweep](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig14_dataset_b_step_budget_sweep-a4480dc4.png)

*High-beta/partial-dependence counterexample: the cascade can be nearer reference agreement while its continuous marginal remains substantially distorted. The target log-density curve is a diagnostic, not a distribution-distance objective.*

![Asymmetric learned reverse trajectories](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig18_dataset_b_reverse_trajectories.png)

*Reverse trajectories: 1,200 generated rows projected to the first two continuous coordinates, categorical column zero, N=16, seed 42. Actual displayed continuous times are 1.00, 0.69, 0.38, and 0.00. The cascade row shows only its continuous stage: categories were already generated and are clean at the first panel. This is NFE=16 versus NFE=32, not matched compute, and a two-coordinate image cannot establish full joint fidelity. The current central Figure 18 is byte-identical to this asymmetric image.*

Each of the nine asymmetric directories contains `forward_corruption.png`, `reverse_trajectories.png`, `optimization_health.png`, and Figures 14–15. Ground-truth Figure 11 uses separately fitted two-dimensional PCA projections; Figure 12 shows ground-truth correlations/contingencies; Figure 13 illustrates dependence control. These are descriptive views, not additional independent experiments.

For each current Figure 15, consult `correlation_figure_condition` (and retained matrix data where present) in its result JSON for the exact sampler, budget, and evaluation seed. Do not infer provenance from a generic filename. Trajectory arrays themselves were not retained; no new neural trajectory sampling was performed for this report.

## 10. Completion, limitations, and reproducibility

The completed scope consists of corrected original controls, the requested single-seed full asymmetric grid, three sampler comparisons with matched NFE, three sampling repeats, exact clean-law controls, conditional variance/density diagnostics, a two-dimensional noise grid, and a recorded throughput profile. **No further data transfer or mandatory training run is required for this scope.**

The main limitations are:
- one asymmetric training seed;
- finite 5,000-row references and samples, and incomplete uncertainty over training and reference draws;
- a fixed training budget without a convergence study;
- unstandardized continuous inputs in the main grid (standardization was tested afterwards at two cells, §12, and did not help);
- the asymmetric protocol bundling several changes, so its effects are not attributed to a single cause;
- diagnostics that do not exhaust the joint law;
- exact noisy-time oracle comparisons only at β=0 (§5); none is available in closed form for β>0. TSTR/TRTR downstream utility was not evaluated, so no real-world utility claim is made. Persistent high-beta and variance errors are measured outcomes of the completed study. Stronger causal or cross-seed generalization claims would require additional work; they are not claimed here.

The previous draft's broad claims of universal cascade recovery, fully restored diversity, certified null independence, and identified curvature-driven score error are explicitly withdrawn. The supported contribution is a controlled synthetic comparison showing that training support and sampler ordering affect joint diagnostics, while classification recovery and continuous distributional fidelity can diverge.

To reproduce the numerical audit and refresh the existing Figures 19–20 from the returned records:

```bash
python scripts/audit_dataset_b_results.py
python -m pytest tests/ -q
```

The local interpreter was `/Users/<user>/miniconda3/envs/gnn_course/bin/python`, Python 3.11.16/PyTorch 2.15.0. **69 tests passed**, with one pytest-plugin deprecation warning, in 32.77 seconds. The audit verifies counts, means, SDs, NFE, provenance and target-reference statistics; it does not rerun scientific models. Source-file hashes and exact audit summaries are saved in the existing audit JSON.

Primary numerical evidence is under `outputs/dataset_b/asymmetric/` and the seven `outputs/dataset_b/beta_*/` directories. Evaluation job 1060625 confirms the corrected legacy evaluation, and pilot log 1060668_0 records the completed central pilot. The full-grid per-run JSONs and training summaries provide the returned evidence for the remaining cells. Dataset A artifacts and original scientific run records were not modified. No experiments or server jobs were launched during this final audit.

> End of part 2 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-3-of-4.md
