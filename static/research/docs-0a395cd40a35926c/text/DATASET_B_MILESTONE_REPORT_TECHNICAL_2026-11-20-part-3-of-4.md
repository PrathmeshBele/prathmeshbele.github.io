> Plain text version of "Dataset B Final Milestone Report: Nonlinear Mixed Tabular Diffusion", part 3 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-2-of-4.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-4-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20.html)

## 11. Phase 1 Extension: Directional Reverse Factorizations and Candidate Resampling

**Execution date:** November 14–15, 2026.  
**Hardware & Environment:** Apple M5 (MPS), PyTorch 2.14.1, `gnn_course_project` conda environment.  
**Model:** central asymmetric model (β=0.5, ρ=1.0, training seed 42), EMA weights (`ema_state_dict`).  
**Artifacts:** `outputs/dataset_b/asymmetric/phase1_directional_benchmark_v2.json` (merged), with per-run files `phase1_seed11001_full.json` and `phase1_seeds22002_33003_directional.json`; `figures/fig29_dataset_b_directional_factorizations.png`; `figures/fig30_dataset_b_candidate_resampling.png`.  
**Reproduce:**
```bash
python scripts/evaluate_directional_and_candidates.py --seeds 11001 --output_path outputs/dataset_b/asymmetric/phase1_seed11001_full.json
python scripts/evaluate_directional_and_candidates.py --seeds 22002 33003 --skip_candidates --output_path outputs/dataset_b/asymmetric/phase1_seeds22002_33003_directional.json
python scripts/diagnostics/merge_phase1_v2.py
python scripts/plot_directional_and_candidates.py
```

Phase 1 asks whether discrete-first generation ($C \to X$) is intrinsically preferable, or whether the best sampling order depends on how informative each modality is. It evaluates the two exact factorizations
$$p(X, C) = p(C) p(X \mid C) \quad \text{vs.} \quad p(X, C) = p(X) p(C \mid X)$$
alongside parallel and interleaved updates, plus a candidate-resampling heuristic ($M \in \{1, 2, 4, 8\}$).

**Protocol and uncertainty:**
- Each condition generates 5,000 rows, compared against a fixed 5,000-row reference sample (test-split seed).
- **Directional samplers and the masked-token test:** mean ± sample SD over 3 evaluation seeds (11001, 22002, 33003). These are sampling repeats for one trained model, not training-seed variation.
- **Candidate study (§11.2):** 1 evaluation seed (11001) × 5,000 rows, so no SD is reported. The effect it measures is large and monotonic in $M$.
- Within a seed, every sampler uses the same per-chunk random seeds (common random numbers), so the samplers' comparisons are correlated rather than independent.
- **Finite-sample floor:** an independent 5,000-row clean sample against the reference gives agreement 84.92%, whole-vector agreement 26.02%, sliced W1 0.0374, correlation Frobenius 0.643 and covariance log-det gap 0.042.
- Agreement is two-sided: bold marks the value closest to reference, not the highest.
- "Interleaved" is a two-pass update per step: a categorical update, then a continuous update conditioned on the new categories. It has no Langevin corrector step.
- Wall times are from seed 11001 only. Part of the seed-22002 run executed under battery power-saving, which inflated its timings without affecting its samples.

### 11.1 Directional Reverse Factorization Benchmark

Reference (5,000 rows): mean-column agreement **85.03%**, whole-vector agreement **26.58%**.

| Sampler | $N$ | NFE | Agreement (%) | Whole-vector agreement (%) | Sliced $\mathcal{W}_1$ | Correlation Frobenius | Covariance log-det gap | Wall time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Parallel Joint | 4 | 4 | 74.11 ± 0.11 | 8.77 ± 0.17 | 0.5529 ± 0.0027 | 1.173 ± 0.041 | 36.69 ± 0.04 | 24 |
|  | 8 | 8 | 77.95 ± 0.11 | 13.09 ± 0.48 | 0.4134 ± 0.0014 | 0.958 ± 0.023 | 26.46 ± 0.07 | 50 |
|  | 16 | 16 | 79.73 ± 0.09 | 15.69 ± 0.62 | 0.3499 ± 0.0006 | 0.881 ± 0.034 | 22.35 ± 0.11 | 92 |
|  | 32 | 32 | 80.55 ± 0.12 | 17.34 ± 0.64 | 0.3393 ± 0.0038 | 0.859 ± 0.039 | 22.02 ± 0.26 | 165 |
| Discrete-First ($C \to X$) | 4 | 8 | 90.59 ± 0.13 | 44.52 ± 0.36 | 0.3531 ± 0.0010 | 1.726 ± 0.024 | 25.87 ± 0.07 | 46 |
|  | 8 | 16 | 86.75 ± 0.13 | 31.31 ± 0.61 | 0.2984 ± 0.0021 | 1.208 ± 0.008 | 20.29 ± 0.13 | 104 |
|  | 16 | 32 | 84.36 ± 0.10 | 25.22 ± 0.17 | 0.2813 ± 0.0024 | 0.979 ± 0.033 | 18.68 ± 0.18 | 175 |
|  | 32 | 64 | 83.13 ± 0.19 | 22.21 ± 0.30 | 0.2967 ± 0.0026 | 0.920 ± 0.015 | 19.55 ± 0.11 | 350 |
| Interleaved ($C \leftrightarrow X$) | 4 | 8 | 86.87 ± 0.07 | 31.83 ± 0.47 | 0.4672 ± 0.0016 | 1.349 ± 0.005 | 31.30 ± 0.10 | 49 |
|  | 8 | 16 | 82.87 ± 0.07 | 21.96 ± 0.27 | 0.3800 ± 0.0002 | 0.981 ± 0.027 | 24.40 ± 0.15 | 99 |
|  | 16 | 32 | 81.50 ± 0.21 | 18.74 ± 0.35 | 0.3360 ± 0.0033 | 0.833 ± 0.043 | 21.38 ± 0.29 | 177 |
|  | 32 | 64 | 81.11 ± 0.02 | 17.91 ± 0.38 | 0.3354 ± 0.0023 | 0.821 ± 0.005 | 21.61 ± 0.19 | 332 |
| Continuous-First Learned ($X \to C$) | 4 | 8 | 66.19 ± 0.20 | 3.37 ± 0.34 | 0.5780 ± 0.0029 | 1.071 ± 0.017 | 39.61 ± 0.23 | 49 |
|  | 8 | 16 | 68.58 ± 0.16 | 4.70 ± 0.23 | 0.4374 ± 0.0040 | 0.989 ± 0.006 | 29.17 ± 0.36 | 92 |
|  | 16 | 32 | 69.72 ± 0.19 | 5.57 ± 0.30 | 0.3699 ± 0.0029 | 0.942 ± 0.007 | 24.78 ± 0.16 | 448* |
|  | 32 | 64 | 69.94 ± 0.25 | 5.39 ± 0.14 | 0.3526 ± 0.0025 | 0.930 ± 0.024 | 24.26 ± 0.12 | 353 |
| Continuous-First Oracle ($X \to$ exact $p(C\mid X)$) | 4 | 4 | 74.11 ± 0.23 | 8.73 ± 0.35 | 0.5780 ± 0.0029 | 1.071 ± 0.017 | 39.61 ± 0.23 | — |
|  | 8 | 8 | 76.28 ± 0.12 | 11.51 ± 0.29 | 0.4374 ± 0.0040 | 0.989 ± 0.006 | 29.17 ± 0.36 | — |
|  | 16 | 16 | 77.23 ± 0.06 | 12.01 ± 0.28 | 0.3699 ± 0.0029 | 0.942 ± 0.007 | 24.78 ± 0.16 | — |
|  | 32 | 32 | 77.19 ± 0.22 | 12.25 ± 0.72 | 0.3526 ± 0.0025 | 0.930 ± 0.024 | 24.26 ± 0.12 | — |

*The oracle reuses the learned continuous-first $X$, so its sampling time is included in the learned row. \*This entry includes a transient stall; the other continuous-first timings are about twice the parallel timings at equal N, as expected.*

![Figure 29: Directional Reverse Factorizations Comparison](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig29_dataset_b_directional_factorizations.png)

*Figure 29: Mean ± SD over 3 evaluation seeds; most error bars are smaller than the markers. The dotted line in panel (a) is the reference agreement.*

#### Matched-NFE Comparison
Two-stage samplers need 2 network evaluations per nominal step, so fair comparisons match total NFE. The oracle needs only $N$ NFEs because its categorical stage is analytic.

| Budget | Sampler | Nominal $N$ | Agreement (%) | Whole-vector agreement (%) | Sliced $\mathcal{W}_1$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **NFE = 16** | Parallel Joint | 16 | 79.73 ± 0.09 | 15.69 ± 0.62 | 0.3499 ± 0.0006 |
|  | Discrete-First ($C \to X$) | 8 | **86.75 ± 0.13** | 31.31 ± 0.61 | **0.2984 ± 0.0021** |
|  | Interleaved ($C \leftrightarrow X$) | 8 | 82.87 ± 0.07 | **21.96 ± 0.27** | 0.3800 ± 0.0002 |
|  | Continuous-First Learned ($X \to C$) | 8 | 68.58 ± 0.16 | 4.70 ± 0.23 | 0.4374 ± 0.0040 |
|  | Continuous-First Oracle ($X \to$ exact $p(C\mid X)$) | 16 | 77.23 ± 0.06 | 12.01 ± 0.28 | 0.3699 ± 0.0029 |
| **NFE = 32** | Parallel Joint | 32 | 80.55 ± 0.12 | 17.34 ± 0.64 | 0.3393 ± 0.0038 |
|  | Discrete-First ($C \to X$) | 16 | **84.36 ± 0.10** | **25.22 ± 0.17** | **0.2813 ± 0.0024** |
|  | Interleaved ($C \leftrightarrow X$) | 16 | 81.50 ± 0.21 | 18.74 ± 0.35 | 0.3360 ± 0.0033 |
|  | Continuous-First Learned ($X \to C$) | 16 | 69.72 ± 0.19 | 5.57 ± 0.30 | 0.3699 ± 0.0029 |
|  | Continuous-First Oracle ($X \to$ exact $p(C\mid X)$) | 32 | 77.19 ± 0.22 | 12.25 ± 0.72 | 0.3526 ± 0.0025 |

**Reading the comparison.** With 3 seeds, the sampling SDs are 0.1–0.2 pp for agreement and ≤0.004 for W1. That is far smaller than the gaps between samplers, so the ordering below is not a sampling artifact for this trained model:
- **Discrete-first** gives the lowest W1 at both budgets and is closest to the reference on both agreement metrics at NFE=32: 84.36 ± 0.10% against 85.03%, and 25.22 ± 0.17% against 26.58%.
- At NFE=16 (N=8), discrete-first overshoots the reference (86.75 ± 0.13%). At N=4 it reaches 90.59 ± 0.13%, the overconcentration pattern of §5.
- **Interleaved** sits between discrete-first and parallel on agreement, with W1 close to parallel.
- **Continuous-first** is worst on every metric. Even with the exact categorical posterior (the oracle), its agreement stays at about 77%, because its learned $X$ marginal is the poorest (highest W1).
- All samplers remain far above the finite-sample floor on W1 (7–15×) and on the covariance gap.

#### Diagnostic Insights
1. **Error decomposition for continuous-first (N=16).**
   - For any $X$, sampling $C \sim p(C \mid X)$ from the exact posterior gives expected agreement $\mathbb{E}[\max_k \pi_k(X)]$, the same as clean data with true labels. On clean data this is the reference value, 85.03%.
   - **Learned $X$ + exact posterior:** 77.23 ± 0.06%. The deficit of about 7.8 pp is due entirely to distortion of the learned continuous marginal $p_\theta(X)$.
   - **Learned $X$ + learned categorical stage:** 69.72 ± 0.19%. The additional 7.5 pp comes from the learned categorical reverse process.
   - **Training support for continuous-first.** Continuous-first sampling runs at times $(t_X, 1)$ and $(0, t_C)$, where the asymmetric training mixture has no explicit endpoint mass. Under the linear masking schedule (survival $1-t$), only about 1.7% of training rows are fully masked with $t_X < 0.5$, and 0.7% with $t_X < 0.2$; all of them come from the independent-times branch. The learned continuous-first variant therefore runs with weaker training support than the discrete-first cascade, whose $(1, t_C)$ and $(t_X, 0)$ times are explicitly supported. Its deficit is not evidence that the $X \to C$ ordering is intrinsically worse.
2. **Categorical denoiser on masked tokens only.**  
   Unmasked tokens trivially reveal their labels, so aggregate token accuracy overstates conditioning quality. The categorical denoiser is scored at $t_X = 0$ on masked tokens only, with masks drawn from the forward process. Values are mean ± SD over 3 seeds × 5,000 rows.
   - Generated $X_{\text{gen}}$ (continuous-first stage, $N=16$) has no ground-truth categories. It is scored against labels drawn from the exact posterior $p(C \mid X_{\text{gen}})$, and against the Bayes labels.
   - Clean $X$ (an independent clean sample) is scored against its true labels.

   | $t_C$ | Conditioning context and labels | Masked fraction | Masked accuracy | Masked CE | Overall accuracy |
   | :---: | :--- | :---: | :---: | :---: | :---: |
   | 0.2 | Clean $X$, true labels | 20.0% | 82.25 ± 0.22% | 0.432 ± 0.004 | 96.45 ± 0.06% |
   |  | $X_{\text{gen}}$, labels $\sim p(C \mid X_{\text{gen}})$ | 20.0% | 73.63 ± 0.75% | 0.604 ± 0.011 | 94.72 ± 0.17% |
   |  | $X_{\text{gen}}$, Bayes labels | 20.0% | 87.84 ± 0.42% | 0.422 ± 0.002 | 97.57 ± 0.08% |
   | 0.5 | Clean $X$, true labels | 50.0% | 82.25 ± 0.20% | 0.431 ± 0.004 | 91.12 ± 0.08% |
   |  | $X_{\text{gen}}$, labels $\sim p(C \mid X_{\text{gen}})$ | 50.0% | 74.02 ± 0.39% | 0.599 ± 0.004 | 87.00 ± 0.19% |
   |  | $X_{\text{gen}}$, Bayes labels | 50.0% | 88.14 ± 0.10% | 0.418 ± 0.002 | 94.07 ± 0.06% |
   | 0.8 | Clean $X$, true labels | 80.0% | 82.36 ± 0.05% | 0.427 ± 0.002 | 85.90 ± 0.06% |
   |  | $X_{\text{gen}}$, labels $\sim p(C \mid X_{\text{gen}})$ | 80.0% | 74.06 ± 0.03% | 0.596 ± 0.001 | 79.26 ± 0.06% |
   |  | $X_{\text{gen}}$, Bayes labels | 80.0% | 88.16 ± 0.19% | 0.416 ± 0.002 | 90.53 ± 0.16% |

   **Finding:** the categorical denoiser stays informative on generated continuous samples.
   - Against posterior-sampled labels, the ceiling for any predictor is $\mathbb{E}[\max_k \pi_k(X_{\text{gen}})] = 77.06 \pm 0.21\%$. The denoiser reaches about 74%, close to it.
   - It agrees with the Bayes label about 88% of the time, at CE ≈ 0.42, the same CE as on clean data (0.43).
   - So the continuous-first deficit is not explained by the categorical denoiser failing under distribution shift in $X_{\text{gen}}$.
   - The remaining gap of about 7.5 pp between exact and learned categorical stages is not identified. Candidate causes are logit miscalibration accumulated over the unmasking trajectory, and the training-support gap above.
   - For comparison, scoring the same predictions against labels from unrelated reference rows gives chance-level masked accuracy (25–26%, CE ≈ 3.4–3.5), the expected result for unpaired labels (`scripts/diagnostics/masked_token_test.py`).
3. **Shared row-level dependence branch at intermediate $\rho$.**  
   At $\rho < 1.0$, Dataset B controls dependence with one row-level Bernoulli switch $B \sim \text{Bern}(\rho)$. The joint posterior is $p_\rho(C \mid X) = \rho \prod_g p(K_g \mid X) + (1-\rho) 4^{-8}$, so sampling column by column independently would destroy the row-level branch.
   - The joint row-level sampler `compute_exact_posterior_c_given_x` was verified with whole-vector agreement: 13.89%, against 13.53% for reference data and 0.82% for the incorrect per-column sampler (20,000 rows; table in §4).
   - Mean-column agreement cannot make this distinction: 55.01% vs 54.99%.

---

### 11.2 Density-Weighted Conditional Selection (Candidate Preference Heuristic)

**Single evaluation seed (11001) × 5,000 rows; no SD.**

To test whether candidate selection can steer reverse trajectories toward target modes, $M$ proposals targeting $p(X \mid C=c)$ were generated per target row at $N=16$ steps, with the reference categories as targets. One proposal was kept with probability proportional to the exact clean joint density, $w_i \propto p(C=c, X^{(i)})$, computed in `sample_with_candidate_resampling` via `compute_clean_log_density_torch`. With $c$ fixed and $\rho=1$, this weight is proportional to $p(X^{(i)} \mid C=c)$. NFE per row is $16M$.

| Candidates ($M$) | $M$ | Agreement | Whole-vector agreement | Sliced $\mathcal{W}_1$ | Correlation Frobenius | Covariance log-det gap | Mean ESS | Wall time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $M = 1$ (standard conditional generation) | 1 | 84.43% | 24.62% | 0.2820 | 0.945 | 18.60 | 1.00 / 1 | 83 |
| $M = 2$ | 2 | 86.42% | 30.30% | 0.3197 | 1.153 | 21.82 | 1.24 / 2 | 167 |
| $M = 4$ | 4 | 88.23% | 35.18% | 0.3385 | 1.267 | 23.66 | 1.62 / 4 | 347 |
| $M = 8$ | 8 | 89.42% | 39.26% | 0.3624 | 1.495 | 25.52 | 2.11 / 8 | 677 |

![Figure 30: Candidate Resampling Study](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig30_dataset_b_candidate_resampling.png)

#### Finite-M Candidate Selection Mathematics & Density-Squaring Effect
For a proposal distribution $q(x)$ and non-negative weight function $w(x)$, selecting one of $M$ independent proposals with probability proportional to its weight produces the finite-$M$ marginal density:
$$p_M(x) = M q(x) \, \mathbb{E}_{X_2, \dots, X_M} \left[ \frac{w(x)}{w(x) + \sum_{j=2}^M w(X_j)} \right]$$
For $M=1$, $p_1(x) = q(x)$ identically. Under mild regularity conditions, as $M \to \infty$ this density approaches the limiting target:
$$p_\infty(x) \propto q(x) w(x)$$

In standard importance sampling from an unconditional proposal $q(x) = p(x)$, the weight $w(x) = p(C=c \mid x)$ would recover the target conditional, since $p(x)\,p(C=c \mid x) \propto p(x \mid C=c)$.

In this benchmark, proposals were already generated conditionally, $q(x) \approx p(x \mid C=c)$, and weighted by $w(x) \propto p(x \mid C=c)$. As $M$ increases, the selection density therefore approaches a **density-squared** limit:
$$p_\infty(x) \propto q(x)\,p(x \mid C=c) \approx p(x \mid C=c)^2$$
At β=0, where the flow is the identity, this exactly halves each Gaussian block's covariance. For β>0 the squared Jacobian factor modulates it, but the target remains systematically narrower than the true conditional and peaked at component cores.

This formulation explains the empirical trade-offs:
- **Progressive mode centering:** density-squared selection favours high-density component cores, which lie deep inside their own Bayes decision regions. Increasing $M$ from 1 to 8 drives agreement from **84.43% to 89.42%** and whole-vector agreement from 24.62% to 39.26%. Both overshoot their reference values (85.03% and 26.58%).
- **Tail truncation:** down-weighting peripheral samples compresses the continuous distribution:
  - sliced $\mathcal{W}_1$ worsens by **+28.5%** (0.282 → 0.362);
  - correlation Frobenius error worsens by **+58.2%** (0.945 → 1.495);
  - the covariance gap widens from **18.60 to 25.52**.
- **Sublinear effective sample size:** mean ESS reaches only **2.11 of 8** at $M=8$, because the weights concentrate on the proposal nearest the mode.

**Conclusion:** density-weighted selection on conditional proposals shows the danger of naive candidate filtering. It inflates category agreement by cutting off distributional tails, and continuous divergence grows as a result. A valid resampling scheme must use weights equal to target/proposal; for conditional proposals targeting $p(x \mid c)$, the correct weight is uniform. This experiment serves as a negative control for hybrid particle methods. A variant weighted by $p(C=c \mid x)$ was not evaluated.

---

## 12. Standardized-X Retrain (Review Item C1/C6)

**Date:** November 15, 2026. **Cluster job:** 1144605 (Slurm array; Tesla T4, the same GPU class as the baselines).  
**Artifacts:** `outputs/dataset_b/asymmetric_standardized/beta_{0.0,0.5}_rho_1.0_seed_42/` (main sweep plus `supp_cascade_n64/`) and `outputs/dataset_b/asymmetric_standardized/baseline_supp_cascade_n64/` (matched cascade N=64 for the raw-unit β0 baseline). The pre-registration and the full table are in RESEARCH_LOG `EXP-20261115-B-C6`.  
**Launcher:** `sbatch --array=0-2 scripts/submit_c6_standardized.sh`. Compute was about 11 T4 GPU-hours.

### 12.1 Question and design

The §5 oracle test located the large-N variance plateau in the learned denoiser. The leading hypothesis was a scale mismatch: unstandardized X (feature SDs 0.93–2.28, nonzero means) enters a VP process that assumes a unit-variance prior.

- **The one change:** `--standardize_continuous`. The model trains and samples on (X − mean)/std per feature, using statistics from 200,000 clean rows (seed 6006). Samplers return X in data units, so every metric is in the same units as before.
- **Held fixed:** the target law, seed 42, 35k steps, batch size, optimizer, EMA, architecture, the `asymmetric_mixture_v1` time mixture, and the training rows, noise draws, times, initial weights and evaluation protocol. These were checked bitwise; the default raw-unit code path was also verified unchanged.
- **Cells:** β0/ρ1 (the decisive cell, since an exact oracle exists there) and β0.5/ρ1 (relative comparison).
- **Pre-registered criteria:** β0 cascade VR at N=32 of ≥ 0.80 is success, ≤ 0.60 is failure, and anything between is partial.
- **Known confound, declared in advance:** in standardized units the continuous MSE is scaled by 1/σ². At β0 this gives it about 1.4–1.7× less weight relative to the categorical cross-entropy. Changing the units therefore also changes the modality loss balance.

### 12.2 Results

Both runs completed 35,000 steps, with final training loss 0.878 (β0) and 0.885 (β0.5). VR values are listed per evaluation seed; the other metrics are the mean over the three seeds.

| Cell / sampler | N | Raw VR | **Standardized VR** | Agreement raw → std (%) | Vector agreement raw → std (%) | Sliced W1 raw → std |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| β0 cascade | 16 | 0.538/0.549/0.540 | 0.486/0.494/0.492 | 88.58 → 89.94 | 37.32 → 42.11 | 0.2084 → 0.2357 |
| β0 cascade | 32 | 0.545/0.545/0.543 | **0.467/0.475/0.470** | 87.39 → 88.94 | 33.76 → 38.88 | 0.2264 → 0.2688 |
| β0 cascade | 64 | 0.509/0.507/0.514 | 0.426/0.429/0.427 | 86.4 → 88.02 | 30.9 → 36.05 | — → 0.3157 |
| β0 parallel | 32 | 0.551/0.556/0.543 | 0.487/0.492/0.477 | 84.43 → 85.92 | 25.57 → 29.37 | 0.2481 → 0.2873 |
| β0 parallel | 64 | 0.514/0.513/0.518 | 0.436/0.436/0.439 | 84.33 → 85.86 | 24.95 → 28.90 | 0.2730 → 0.3276 |
| β0.5 cascade | 16 | 0.540/0.550/0.533 | 0.534/0.535/0.529 | 84.19 → 85.91 | 24.65 → 29.05 | 0.2833 → 0.2840 |
| β0.5 cascade | 32 | 0.547/0.542/0.541 | 0.525/0.525/0.533 | 83.14 → 84.67 | 22.17 → 25.88 | 0.2939 → 0.3063 |
| β0.5 parallel | 32 | 0.528 (pooled) | 0.524/0.538/0.521 | 80.31 → 82.33 | 16.85 → 20.55 | 0.3390 → 0.3320 |

The references are 84.92% mean-column agreement and 27.2% vector agreement (5,000- and 20,000-row estimates; see §4). The exact posterior-mean oracle at β0 gives VR 0.774 at N=16, 0.880 at N=32 and 0.940 at N=64 (§5).

**Verdict: FAILURE under the pre-registered criteria.** β0 cascade VR at N=32 is 0.47, below the 0.60 failure threshold and below the raw-unit model's 0.545. Standardization did not close any of the gap to the oracle.

### 12.3 Interpretation

1. **Scale is not the cause.** VR fell in every sampler at every budget in the decisive β0 cell (by 0.05–0.09) and in most comparisons at β0.5 (by 0.00–0.03).
2. **The model moved along a trade-off rather than improving.** Standardization lowered continuous dispersion and raised categorical sharpness together. Mean-column agreement rose 1.4–2.0 pp and vector agreement 4–5 pp, further above reference in both cases, while sliced W1 worsened in all but one comparison. This is the direction expected when the continuous loss loses relative weight: the shared network spends more of its capacity on the categorical head. So the two modalities are coupled through the loss balance, and the per-modality loss weights are an implicit hyperparameter that controls this trade-off.
3. **The plateau is robust, and it declines with N.** In both runs and both protocols, learned VR peaks around N=16–32 and then *falls* at N=64 (raw 0.545 → 0.51; standardized 0.47 → 0.43). The exact-mean oracle rises monotonically over the same range. Each learned reverse step therefore contracts the spread slightly more than the exact step does, and more steps add more of that contraction. The deficit is β-independent (§5), protocol-independent (synchronous and asymmetric) and unit-independent (§12).
4. **What remains untested.** The confound cannot be separated with these two runs. A run that restores the original loss balance would test whether standardization helps once the reweighting is removed: for example, standardized X with the continuous loss weighted by the mean feature variance. That run was not performed. Training seeds (C-opt2) and the protocol ablation (C-opt1) were deliberately skipped, so the comparison is single-seed.

---

## 13. Synthesis: What Datasets A and B Show About Hybrid Diffusion

The four-dataset program (A: parity mixture; B: nonlinear mixed tables; C: graph topology and geometry; D: alternating sequential generation) is designed to find the weak links of hybrid continuous–discrete diffusion and to choose a thesis problem from them. This section states what A and B established, with each claim tied to the evidence above. It then lists the open problems that C and D should test.

### 13.1 Established weak links

| # | Weak link | Evidence | Status |
| :-- | :--- | :--- | :--- |
| W1 | **Factorized reverse steps lose cross-modal dependence at few steps.** Independent per-modality updates within a step cannot represent the coupling. | A: the exact factorized oracle drops to 50% agreement at N=1 with near-perfect marginals. B: parallel N=1 gives 25% agreement. | Well understood; it fades with N on A. It is the motivation for ordered samplers, not itself a thesis problem. |
| W2 | **Samplers need matching training support.** A cascade queries mismatched noise times (1, t_C) and (t_X, 0) that synchronous training never sees. | B §5: an off-support cascade gives 63.96% agreement and a supported one 84.19%. Continuous-first, with weak support, is worst (§11). | Fixable by asymmetric training, at a cost (W3). |
| W3 | **Supporting more conditionals costs marginal fidelity** in a shared network of fixed capacity. | B §6: asymmetric training raises parallel W1 in 4 of 5 cells, up to 1.71× at β1. | Measured; the cause is not isolated, because the protocol bundled several changes. |
| W4 | **The point-estimate (posterior-mean) reverse kernel over-concentrates.** It omits the posterior-covariance term in the law of total covariance. | B §5: the exact-mean oracle reproduces the learned agreement overshoot to about 1 pp; posterior sampling removes it (VR 1.00). §11.2: naive candidate reweighting amplifies the same effect. | Mechanism proven at β0; it decays only slowly with N. |
| W5 | **The learned denoiser under-disperses and the shortfall compounds across steps.** VR plateaus at about 0.54 and then declines with N, while the exact-mean oracle rises to 0.94. | B §5, §12: the plateau does not depend on β, protocol or units. | **Open, and the cause is unknown.** Scale is ruled out; loss balance is implicated (§12.3). |
| W6 | **The modalities are coupled through the loss balance.** Changing the relative weight of continuous MSE against categorical CE trades continuous dispersion for categorical sharpness. | B §12: a 1.4–1.7× down-weighting raised agreement and vector agreement and lowered VR and W1 fidelity. | Observed in one controlled contrast; it is direction-consistent across all comparisons. |
| W7 | **High nonlinearity destroys joint structure.** At β1, whole-vector agreement is 1–2% against a 27% reference, under both training protocols. | B §1, §6. | Open. Curvature does not explain the variance part (W5), and it is untested for the joint part. |
| W8 | **Standard metrics hide joint failure.** Marginals look perfect under collapse (A), mean-column agreement cannot see row-level structure (B §4), and agreement is two-sided, so higher is not better. | A, B §4. | A methodological result: use whole-vector and conditional-variance metrics, and an exact oracle wherever one exists. |

> End of part 3 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-4-of-4.md
