> Plain text version of "Dataset B Final Milestone Report: Nonlinear Mixed Tabular Diffusion", part 1 of 4. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-2-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20.html)

# Dataset B Final Milestone Report: Nonlinear Mixed Tabular Diffusion

**Status:** Completed for the declared experimental scope: corrected synchronous controls, a full 3×3 asymmetric-training grid with one training seed per cell, the directional-factorization extension (§11), and the standardized-X retrain C6 (§12, November 15, 2026). §13 gives the synthesis for the overall research program.  
**Final audit:** November 3, 2026 (Asia/Singapore).  
**Evidence:** 16 trained scientific models, 269 sampler/budget aggregates, 807 learned sampling-repeat records, and 96 clean-control records. Each record evaluates 5,000 rows: 4,515,000 evaluated generated pairs in total, including the clean controls. The short profiling model is excluded from these counts.  
**References:** [Dataset B specification](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-1-of-2.md), cluster guide, and completed numerical audit.
## 1. Final decision and principal findings

**The planned Dataset B experiments are complete. No additional checkpoints or mandatory experiments are needed to write this final report from the returned artifacts.** The numerical record supports a conditional improvement in sampling, together with substantial remaining distributional errors. It does not establish a universally superior sampler or complete recovery of the target law.

1. **The central supported-cascade comparison improves at equal neural compute.** At beta 0.5/rho 1, using the same asymmetric-trained EMA model and NFE=32, cascade N=16 achieves **84.19% ± 0.18 percentage points** agreement and sliced W1 **0.2833 ± 0.0042**, compared with parallel N=32 at **80.31% ± 0.28 points** and **0.3390 ± 0.0029**. Cascade is closer to the empirical 84.92% reference agreement and has 16.4% lower sliced W1. These are sampling-repeat SDs for one trained model.
2. **Training support matters, but the repair is not universal.** For the central seed-42 model, legacy synchronous cascade N=16 gives 63.96% agreement; the asymmetric model gives 84.19%. This is consistent with fixing unsupported conditioning. However, the training revisions also changed RNG handling, validation references, and checkpoint bookkeeping, so this before/after contrast does not isolate noise support alone. Comparisons among samplers using the same asymmetric weights provide the cleaner controlled evidence.
3. **Near-reference classification agreement can conceal underdispersion.** The central asymmetric cascade retains a median conditional trace-variance ratio of only **0.541 at N=16**, relative to reference, despite agreement within one percentage point of reference. Its sliced W1 remains **7.6 times** the empirical reference/test floor. At N=1 its variance ratio is 0.102 and agreement is 96.75%, demonstrating why agreement must not be maximized as a stand-alone quality score. An exact-oracle decomposition at β=0 (§5) attributes this to two separable causes:
   - The cascade's agreement overshoot and the small-N shrinkage come from the posterior-mean reverse kernel. An exact posterior-mean denoiser reproduces the learned agreement to within about 1 pp at every budget; posterior sampling removes it.
   - The large-N variance plateau (≈0.54 vs 0.94 for the exact-mean oracle at N=64) is learned-denoiser error.
   - The sampler, noise process and metric are validated: the posterior-sampling oracle gives a variance ratio of 1.00 at every N.
4. **Sampler rankings depend on the target and diagnostic.** At beta zero/rho one, cascade has lower W1 but excessive agreement relative to reference. At beta 0.5/rho 0.5, interleaved sampling is closest to reference mean-column agreement at NFE=32. However, mean-column agreement cannot detect the row-level dependence branch. On whole-vector agreement (reference 13.5%), cascade is closest (8.6%), then interleaved (6.6%), then parallel (5.8%); see §6. At beta one/rho 0.5, cascade improves agreement over parallel but worsens W1 at the same NFE. There is no single winner across all cells and metrics.
5. **High nonlinearity remains a meaningful failure case.** At beta one/rho one and NFE=64, cascade reaches 60.81% agreement versus an 84.92% reference, with W1 0.5133 versus a floor of 0.0862. The invertible transformation preserves clean-observation information; this deficit concerns learned generation. The experiments do not identify curvature drift, coordinate scale, denoiser error, or finite-step approximation as the unique cause. The training protocol is a strong confound:
   - In the same cell, the synchronous model's parallel N=64 sliced W1 is 0.3566, against 0.6088 for the asymmetric model (1.71×).
   - Across the five cells where both protocols were evaluated, asymmetric training raised parallel W1 in four (§6).
   - The asymmetric protocol bundled several changes, so this contrast does not isolate a cause either.
   - The *joint* failure, unlike the W1 cost, is present under both protocols. Whole-vector agreement at β1/ρ1 is 1.13% for the synchronous parallel N=64 sampler and 1.40% for the asymmetric one, against 27.2% reference. So the high-β loss of joint structure is not caused by the asymmetric training change. Because the variance deficit is β-independent (§5), flow curvature does not explain the joint failure either; its cause remains open.
6. **Asymmetric training has a continuous-fidelity cost.** Supported cascade conditioning comes with higher parallel-sampler W1 in four of five comparable cells, ranging from 11% to 71% worse (§6).
7. **Input scale is not the cause of the variance deficit (C6, §12).** Retraining with per-feature standardized X failed its pre-registered test: β0 cascade VR at N=32 was 0.47, against ≥ 0.80 for success and 0.545 for the raw-unit model. VR fell in every sampler and cell. The categories became sharper instead, with agreement further above the reference. This matches the reduced relative weight of the continuous loss under standardization. The variance deficit is a learned-denoiser property that persists across units, β, and training protocol.

This report replaces the previous mixture of obsolete 2,000-row results and newer results. Earlier statements that cascade degradation was “universally solved,” variance was fully restored, or independence was certified are superseded by the bounded conclusions here. With §12 complete, Dataset B is closed. §13 summarizes what Datasets A and B imply for the remaining datasets.

## 2. Coverage, provenance, and audit checks

The existing seven synchronous models remain useful controls: three training seeds (42, 10, 99) at beta 0.5/rho one, plus four seed-42 ablations. All were reevaluated using **final-step 35,000 EMA weights**, target-matched references, 5,000 rows, and evaluation seeds 11001/22002/33003. Their old best-checkpoint selections at 20,000 or 32,500 steps do not describe the current reported evaluations.

The asymmetric study covers all nine beta `{0,0.5,1}` × rho `{0,0.5,1}` cells, **training seed 42 only**, as requested to limit overhead. The central pilot is one of these nine, not another model or independent replication. Every scientific model uses 35,000 training steps and batch size 512, nominally 17.92 million online training draws. Across 16 scientific models this is 286.72 million training exposures, not necessarily unique observations.

Synchronous evaluations contain 14 sampler/budget combinations per model: parallel and cascade at N `{1,2,4,8,16,32,64}`. Asymmetric evaluations contain 19 combinations per model: parallel through N=64, cascade/interleaved through N=32, with **NFE capped at 64**. Thus cascade N=64 is available only for the synchronous stress test and must not be treated as matched to parallel N=64.

The updated audit script checked all 16 result files and their training summaries without loading or resampling neural models:

- Complete status, corrected-v2 protocol, final-model filename, step 35,000, EMA selection, architecture size, target configuration, seed, and frozen-parameter identity.
- The complete nine-cell asymmetric grid, expected condition/control counts, and unique checkpoint identities; no duplicate sampling-condition keys.
- Every saved numeric aggregate and sampling SD recomputed from its three repeat records, with finite numeric values and actual model-call counts matching nominal NFE.
- Asymmetric training setup in checkpoint metadata matching its training summary; all five diagnostic PNGs present for each returned run.
- Consistent server reference hashes for each target across runs. Independent local clean-reference reconstruction reproduced categorical/branch hashes exactly and W1, mean target log-density, and reference agreement within numerical tolerance. Continuous tensor byte hashes differ between the local and server CPU calculations, so byte-identical cross-platform continuous reconstruction is not claimed.

Core generator, metric, model, sampler, and forward-process source hashes agree across the returned evaluations and the current local sources. Two evaluator source revisions are recorded; their saved aggregates and NFE were checked directly. Older unaudited data under `outputs/dataset_b/eval/` are not used as additional evidence.

**Checkpoint availability:** Most asymmetric checkpoint files were not copied from the server. Only the `final_model.pt` files for the central β0.5/ρ1 cell and for β1/ρ1 are available locally under `outputs/dataset_b/asymmetric/`; the central one is used for the §11 diagnostics. The report uses the checkpoint identifiers and complete metadata embedded in evaluation JSONs, cross-checked against training summaries. It does not claim an independent execution or rehash of the absent new weight files. This limits binary replay verification, not analysis of the returned measurements. Keep those weights on the server for any future model replay.

## 3. Target law and experimental controls

Dataset B has eight categorical columns, four values each, and 32 continuous coordinates. For group g, draw a latent component K_g uniformly and a four-dimensional Gaussian block:

$$Z_g\mid K_g=k\sim\mathcal N(\mu_{g,k},\Sigma_{g,k}),\qquad X=F_\beta(Z).$$

Frozen parameters use seed 42. Means have scale one; covariance construction is `S=A A^T+0.25 I` followed by `Sigma=4*S/tr(S)`. The four fixed affine coupling layers have an analytic inverse and Jacobian. Beta zero is the identity. Positive-definite Gaussian components and an invertible flow give a **full-dimensional density**, rather than a lower-dimensional manifold.

Dependence is controlled by **one Bernoulli branch for the entire row**. With probability rho retain the paired categorical vector; otherwise independently redraw its eight entries. Therefore

$$p_\rho(c,x)=\rho p_{\rm paired}(c,x)+(1-\rho)p_C(c)p_X(x).$$

Both full marginal laws are invariant with rho. The categorical marginal factorizes; 65,536 possible categorical vectors do not constitute an arbitrary high-order categorical distribution. At intermediate rho, the shared branch nevertheless induces conditional cross-column structure.

Writing z=F_beta^{-1}(x), phi_gk for the component Gaussian density, and J for the inverse-Jacobian absolute determinant,

$$p_X(x)=J\prod_g\left[\tfrac14\sum_k\phi_{gk}(z_g)\right],\qquad
p_{\rm paired}(c,x)=J4^{-8}\prod_g\phi_{g,c_g}(z_g).$$

The full clean conditional is

$$p_\rho(c\mid x)=\rho\prod_g w_{g,c_g}(z_g)+(1-\rho)4^{-8},\quad
w_{g,k}=\frac{\phi_{gk}}{\sum_j\phi_{gj}}.$$

Multiplying the one-column conditionals `rho*w_gc+(1-rho)/4` would give a different full conditional at intermediate rho. Invertibility preserves `I(C;X)=I(C;Z)` for fixed rho. Mean-column reference agreement has the expectation `A(rho)=1/4+rho*(A(1)-1/4)`, but mutual information does not generally interpolate linearly. Exact clean densities and clean conditional generation do not supply an exact nonlinear noisy-time reverse oracle.

### Architecture and training support

All scientific models use the **16,632,640-parameter** 40-token feature-identity Transformer: width 384, six blocks, six attention heads, MLP ratio four, AdaLN-Zero conditioning, and separate continuous/categorical time embeddings. Outputs are feature-indexed clean-coordinate predictions and categorical logits. Token-order equivariance requires moving feature identities and feature-specific input/output parameters together; semantic columns are not freely interchangeable.

The optimizer is AdamW with peak learning rate 2.5e-4, weight decay 1e-4, 1,000-step warmup, cosine decay to 1.25e-5, and EMA decay 0.9999. The objective is clean-coordinate MSE plus categorical cross entropy with unit modality weights. Forward corruption uses cosine VP Gaussian noise and absorbing categorical masks.

Synchronous training supported `(t_X,t_C)=(t,t)`. The cascade needs `(1,t_C)` while generating categories and `(t_X,0)` while holding categories clean for continuous generation. The new shared denoiser uses the predeclared asymmetric mixture: 40% `(U,U)`, 30% independent `(U,V)`, 10% `(1,U)`, 15% `(U,0)`, and 5% exact `(1,0)`. U and V are uniform in `[0,1)`. Explicit endpoint mass is important because independent continuous draws almost never hit those boundaries exactly.

The new protocol also uses independent saved clean-data/noise/time RNG streams and target-matched validation/reference data. Auxiliary best checkpoints use fixed validation loss; comparisons here use the final EMA at the fixed budget. Increasing training budget or selecting a new architecture was not tested. Some final training diagnostics still improve, so reaching step 35,000 is not proof of convergence.

## 4. Metric definitions and uncertainty

**Agreement** is average per-column match with the exact clean-data Bayes decision rule, `sum_{i,g} 1[C_ig=Bayes_g(X_i)]/(8*n)`. Because $X = F_\beta(Z)$ is an invertible bijection, knowing $X$ is mathematically equivalent to knowing $Z = F_\beta^{-1}(X)$, and the Bayes decision rule is evaluated in closed form:
$$k_g^*(X) = \arg\max_{k \in \{0, 1, 2, 3\}} \mathcal{N}\left((F_\beta^{-1}(X))_g;\, \mu_{g,k},\, \Sigma_{g,k}\right)$$

#### Reference Agreement Baselines (84.92%, 54.85%, 25.00%):
1. **Gaussian tail overlap in $\mathbb{R}^4$ ($A(1.0)$):**  
   Conditional on category $k$, continuous coordinates in latent group $g$ are drawn from $\mathcal{N}(\mu_{g,k}, \Sigma_{g,k})$ in $\mathbb{R}^4$. Cluster means have separation scale $s_\mu = 1.0$ and covariances have trace 4 (average variance $\approx 1.0$ per dimension), so the four Gaussian components overlap. Even on genuine clean data, some samples fall in another component's Bayes decision region, which is why $A(1.0) < 100\%$.
   - $A(1.0)$ has no simple closed form here, so it is estimated empirically: **84.92%** (84.9175%) on the 5,000-row reference set. This is the value used throughout §§1–10.
   - Other finite-sample estimates of the same quantity appear in §11: 84.81% on the 1,000-row Phase 1 test sample, and 85.02–85.20% for clean data with exact posterior labels. They differ only by Monte Carlo error.
2. **Linear Interpolation Under Dependence $\rho$:**  
   Because dependence is governed by the row-level switch $B \sim \operatorname{Bernoulli}(\rho)$, where $B=0$ redraws independent uniform categories (chance accuracy $1/4 = 25.00\%$), the expected Bayes agreement follows the linear relationship:
   $$A(\rho) = \frac{1}{4} + \rho \cdot \left(A(1.0) - \frac{1}{4}\right)$$
   - At $\rho = 1.0$: $0.25 + 1.0 \times (0.8492 - 0.25) = \mathbf{84.92\%}$ (empirical 5,000-row reference: **84.9175%**)
   - At $\rho = 0.5$: $0.25 + 0.5 \times (0.8492 - 0.25) = \mathbf{54.85\%}$ (empirical 5,000-row reference: **54.845%**)
   - At $\rho = 0.0$: $0.25 + 0.0 = \mathbf{25.00\%}$ (empirical 5,000-row reference: **25.240%**)
3. **The Agreement Illusion:**  
   $A(\rho)$ is a two-sided reference target, not a score to be maximized. If a model generates agreement significantly above $84.92\%$ (e.g. single-step cascade reaching $96.75\%$), the generated $C \mid X$ relation is sharper than the Bayes posterior. One cause is conditional underdispersion of $X$: particles collapse onto centroid cores deep inside the decision region. For the cascade at N=1 this is supported by the measured variance ratio of 0.10. Excess agreement alone does not identify that cause, though, because over-confident categorical draws given $X$ would produce it as well.

Whole-vector agreement, also saved, requires all eight entries to agree and has chance baseline $4^{-8} \approx 1.53 \times 10^{-5}$. These metrics are not interchangeable. Both upward and downward discrepancies matter.

**Mean-column agreement is blind to the row-level branch.** Each column's marginal conditional is $\rho\,w_{g,c_g} + (1-\rho)/4$ whether or not the eight columns share one Bernoulli branch. So mean-column agreement is the same for the correct joint conditional $p_\rho(c \mid x)$ and for the incorrect product of per-column conditionals.

At β=0.5/ρ=0.5 (20,000 rows, exact posteriors):

| Categorical sampler given clean X | Mean-column agreement | Whole-vector agreement |
| --- | ---: | ---: |
| Reference data | 55.21% | 13.53% |
| Exact joint row-level $p_\rho(c \mid x)$ | 55.01% | 13.89% |
| Product of per-column conditionals (incorrect) | 54.99% | 0.82% |

Claims about whether a sampler reproduces the branch structure at $\rho<1$ therefore rely on whole-vector agreement. The table is reproduced by `scripts/diagnostics/branch_vector_agreement.py`.

**Sliced W1** uses 100 fixed random projections, projection seed 42, and observed-coordinate units. Its independent reference/test discrepancy is an empirical finite-sample floor, not a universal acceptance threshold:

| beta | Matched reference/test sliced W1 | Reference mean log p_X(X), nats/row |
| ---: | ---: | ---: |
| 0.0 | 0.03282 | -47.3420 |
| 0.5 | 0.03743 | -47.0735 |
| 1.0 | 0.08622 | -46.6266 |

`mean_log_likelihood` is `E_generated[log p_target(X)]`, not the learned model's held-out likelihood. High density scores can reward concentration. The saved `covariance_entropy_proxy_gap` uses regularized Gaussian block covariance log-determinants; it is not exact mutual information. Correlation Frobenius discrepancy is within-continuous-modality, and categorical pairwise TV is within-categorical-modality. Conditional means and covariances capture additional dependence but do not determine the full joint law.

Unless explicitly identified as training-seed SD, **± values below are sample SD across three evaluation repeats for the same trained model**. Row-bootstrap 95% intervals in the JSON preserve within-row categorical dependence, but condition on the fixed reference and trained weights. They do not include reference-set uncertainty or asymmetric training-seed variability. No formal sampler-superiority significance claim is made from three repeats.

## 5. Central configuration: controlled sampler comparison

At beta 0.5/rho one, NFE=32 pairs parallel N=32 with cascade/interleaved N=16. All methods within each training protocol use the same weights. Latencies below are synchronized batch-amortized measurements on Tesla T4, batch size 512, rather than individual-request latency.

| Training protocol / sampler | N | NFE | Agreement (%) | Sliced W1 | Subgroup mean error | ms/row |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synchronous / parallel | 32 | 32 | 80.24 ± 0.25 | 0.2964 ± 0.0036 | 0.3648 | 9.657 |
| Synchronous / cascade (off-support) | 16 | 32 | 63.96 ± 0.31 | 0.4452 ± 0.0039 | 0.8795 | 9.282 |
| Asymmetric / parallel | 32 | 32 | 80.31 ± 0.28 | 0.3390 ± 0.0029 | 0.4119 | 9.407 |
| Asymmetric / cascade | 16 | 32 | 84.19 ± 0.18 | 0.2833 ± 0.0042 | 0.2357 | 9.407 |
| Asymmetric / interleaved | 16 | 32 | 81.46 ± 0.08 | 0.3326 ± 0.0012 | 0.3667 | 9.406 |

The asymmetric cascade improves the central mean-column agreement discrepancy from 4.61 to 0.73 percentage points relative to reference, lowers W1 by 16.4%, and reduces subgroup mean discrepancy. Its wall time is essentially equal to parallel at this matched NFE. Interleaved sampling makes a smaller agreement improvement and has W1 close to parallel. The gains do not extend to every diagnostic: at the central comparison the cascade's continuous correlation error is larger than parallel's.

Synchronous-to-asymmetric parallel agreement is almost unchanged at NFE=32 (80.24% versus 80.31%), while its W1 rises from 0.2964 to 0.3390. Thus “invariant to training protocol” is too broad even at the central target. The before/after cascade gain is large, but the shared-weight comparison is the basis for sampler conclusions.

![Figure 19: Corrected central comparison and variance diagnostics](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig19_dataset_b_three_seed_summary.png)

*Figure 19: Refreshed from corrected results. All curves use training seed 42 and are plotted against NFE, not equal N. Error bars in agreement/W1 are sampling-repeat SD. The last panel pools the 32 category/group conditional trace-variance ratios over three repeats and shows their median; the log scale exposes strong single-step shrinkage. The historical filename includes “three_seed,” but this refreshed figure uses three evaluation seeds, not three asymmetric training seeds.*

### Exact clean controls distinguish marginal fidelity from dependence

At the same central target, the exact clean conditional control samples C uniformly, then one row-level retain/redraw branch for K given C, Gaussian blocks given K, and the fixed flow. The terminal product control draws C and X independently from their exact marginals. These controls use the known clean law and zero denoiser NFE; their CPU construction time is separately recorded.

| Clean terminal control | Agreement (%) | Sliced W1 |
| --- | ---: | ---: |
| exact_clean_conditional | 85.02 | 0.0415 |
| terminal_product_marginals | 24.97 | 0.0420 |

The product control preserves the continuous marginal at roughly reference-level W1 while losing category–geometry dependence. This is an exact clean-terminal marginal-factorization control for Dataset B. It is not a noisy-time reverse oracle and does not by itself explain errors in a learned multi-step sampler. Learned parallel N=1 also fails continuous fidelity, so its failure cannot be attributed to factorization alone.

> End of part 1 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-2-of-4.md
