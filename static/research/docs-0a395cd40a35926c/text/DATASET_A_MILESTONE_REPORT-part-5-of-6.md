> Plain text version of "Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds", part 5 of 6. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-4-of-6.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-6-of-6.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_A_MILESTONE_REPORT.html)

### Empirical & Mathematical Evidence for Robust Generalization

A critical question is whether the neural model has learned the underlying joint data distribution $p(X, C)$, rather than memorizing sample artifacts. While online sampling does not provide an absolute mathematical proof of exact density recovery, multiple independent empirical and theoretical indicators demonstrate strong generalization:

1. **Infinite Online Data Streaming (Absence of Finite-Dataset Memorization):**
   - Unlike benchmarks trained on a static dataset of fixed size $N_{\text{train}}$, this pipeline trains using `OnlineDatasetAStream`.
   - Every batch is generated *de novo* by sampling fresh noise vectors $\epsilon \sim \mathcal{N}(0, I_2)$ and independent diffusion timesteps $t \sim \mathcal{U}(0, 1)$.
   - Over 20,000 training steps, the network encountered **20,480,000 unique, non-repeating continuous observations**. With 1.26M parameters, the network cannot memorize 20.48 million continuous coordinates in $\mathbb{R}^2$ via static table lookup; it is compelled to learn smooth functional representations of the score and posterior distributions.
   - **Seed-independence caveat (code audit, 2 December 2026).** The stream draws its batches and noise times from the global torch random generator. Every training-time validation (every 2,000 steps) calls `NeuralHybridSampler.sample_unconditional(..., seed=1000 + step)`, which resets that same generator (`models/neural_sampler.py`, `torch.manual_seed(seed)`). After the first validation at step 2,000 the three seeds (22, 10, 99) therefore appear to draw the same training batches and noise times; the logged single-batch losses agree across seeds to under 0.001, although single-batch noise is about 0.07. The seeds differ in model initialisation and in the first 2,000 steps of data, so the seed-to-seed spreads in this report (for example ± 0.03% agreement) understate the variability that independent training data would give. Dataset A's code is frozen, so this was not changed. Within one run, batches are still not repeated.
2. **Convergence of Training Losses Toward Irreducible Aleatoric Bounds:**
   - The joint training loss (`HybridDiffusionLoss` in `losses/hybrid_loss.py`) decomposes into continuous mean squared error and categorical cross-entropy:
     $$\mathcal{L}(\theta) = \mathbb{E}_{t, X_0, C_0, \epsilon, C_t}\left[ \tfrac{1}{D}\|X_0 - \hat{X}_\theta(X_t, C_t, t)\|_2^2 + \mathcal{L}_{\text{CE}}(C_0, \hat{z}_\theta(X_t, C_t, t)) \right]$$
   - These two loss components possess distinct physical dimensions and units:
     - **Continuous MSE (squared error averaged over the $D=2$ coordinates, as in `F.mse_loss`):** Tracks the Bayes risk $\frac{1}{D}\mathbb{E}[\|X_0 - \mathbb{E}[X_0 \mid X_t, C_t]\|_2^2]$, which is $\approx 1.19$ (the raw model reaches 1.19 on fresh batches; single-batch values at step 20,000 are $\approx 1.21$).
     - **Categorical Cross-Entropy (nats):** Tracks the conditional entropy $\mathbb{E}[\mathcal{H}(C_0 \mid X_t, C_t)]$, settling at $\approx 0.219\text{ nats}$ at step 20,000.
   - Crucially, MSE (squared Euclidean distance) and Cross-Entropy (nats) are not dimensionally homogeneous and must not be described as a single homogeneous entropy in "nats". Their unweighted numerical sum plateaus at $\mathcal{L} \approx 1.41$ (single-batch values at step 20,000 are $1.431$–$1.432$; the exact Bayes value is $1.406$) because noise corruption imposes an irreducible conditional variance and entropy floor. This indicates that the network converges close to the Bayes-optimal denoiser (within about 2% on single batches) rather than collapsing toward an artificial zero-loss overfitting regime.
3. **Intra-Mode Covariance ($\widehat{\operatorname{Cov}} \approx 0.25 I_2$ for the ground truth):**
   - Empirical quadrant covariances in generated samples are close to, but somewhat below, the ground-truth cluster variance $\sigma^2 I_2 = 0.25 I_2$. For the raw-weight models the pooled within-quadrant standard deviation is $\widehat{\sigma} \approx 0.445$ at $N=16$ and $\approx 0.467$ at $N=64$ (variance about 20% and 13% low; the oracles give $\approx 0.50$). The mode-frequency sums agree: $0.972$ for the learned model against $0.942$ for the oracle inside the radius-1.2 window, which implies $\sigma \approx 0.45$ against $0.50$. The learned model is therefore mildly under-dispersed, but it has not collapsed. Mode collapse or severe overfitting to specific points would cause particles to condense into point masses with depleted variance.
4. **Trajectory Fidelity to the Analytical Reference:**
   - The learned neural reverse trajectories (Figure 8) and step-budget scaling profiles (Figure 9) reach the same four-mode structure as the analytical oracles at $N \ge 16$, but differ strongly at $N \le 4$ (Figure 9: agreement $49.3\%$, $85.8\%$, $97.6\%$ at $N = 1, 2, 4$; W1 $1.97$, $0.70$, $0.30$). Only final samples, snapshots and metric curves were compared; the intermediate velocity fields and unmasking schedules were not measured.
5. **Generated samples match held-out data (no memorisation possible):**
   - The training stream is seeded with the run seed (22, 10 or 99), and the evaluation reference is a separate split generated with `val_seed=2002` (training-time validation uses its first 2,000 of 20,000 rows, EMA weights, $N=16$).
   - At the final step the generated-vs-validation agreement ($99.9\%$–$99.95\%$) and joint contingency TV ($0.008$–$0.0165$) are at the finite-sample floor. No training-set generated-sample metric was computed, so a train–validation gap was not measured.


![Figure 7B: Neural Reverse Trajectory Snapshots](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig7_neural_reverse_trajectories.png)
*Figure 7B: Learned neural model reverse denoising particles contracting from isotropic Gaussian prior noise ($t=1.00$) through intermediate noise ($t=0.69, 0.38$) into the clean four parity modes ($t=0.00$).*

**Plot-Specific Explanations (Figure 7B Neural Reverse Trajectories):**
- **$t = 1.00$ (Prior State):** Particles are initialized from standard normal noise $\mathcal{N}(0, I_2)$ while all categorical tokens are in the uninformative absorbing mask state $[M]$ (visualized as gray points).
- **$t = 0.69$ (Early Contraction):** The learned continuous velocity field pushes particles radially away from the center into four quadrant sectors; discrete prediction heads begin unmasking tokens into Category 0 (red) and Category 1 (blue) based on intermediate spatial positions.
- **$t = 0.38$ (Cluster Formation):** Continuous particles coalesce towards four quadrant cores (still diffuse at this time); discrete unmasking approaches completion with strong parity alignment, rapidly eliminating ambiguous boundary points.
- **$t = 0.00$ (Final Synthesis):** Reverse trajectories terminate at the target Gaussian clusters centered at $(\pm 2.0, \pm 2.0)$ with empirical standard deviation $\widehat{\sigma} \approx 0.445$ (raw weights, $N=16$), reaching $99.91\% \pm 0.05\%$ agreement (raw weights, original three runs; the training-time EMA validation figure is $99.92\% \pm 0.03\%$) and covering all 4/4 modes.

---

## 4. Analytical Oracles vs. Learned Denoiser Comparison

### Reverse Denoising Dynamics Across Reverse Time ($t = 1.00 \to 0.00$)
Figure 8 compares intermediate trajectory snapshots along the reverse diffusion process:
- **Prior ($t=1.00$):** Particles are isotropic standard normal $\mathcal{N}(0, I_2)$; all categorical tokens are in the absorbing mask state $[M]$.
- **Intermediate ($t=0.69, 0.38$):** Continuous particles contract into 4 quadrant clusters; discrete tokens probabilistically unmask.
- **Generated ($t=0.00$):**
  - **Oracle A (Exact Joint):** Sharp 4-quadrant parity clusters with 100% agreement.
  - **Oracle B (Factorized):** At $N=16$, recovers sharp clusters with 100% agreement.
  - **Learned Denoiser ($p_\theta$):** At $N=16$ it reaches the oracle's four-mode structure with $99.9\%$ agreement; at small $N$ it deviates strongly (Figure 9).

![Figure 8: Three-Way Reverse Dynamics Comparison](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig8_three_way_reverse_dynamics.png)
*Figure 8: Side-by-side reverse trajectory snapshots: Oracle A (Row 1) vs. Oracle B (Row 2) vs. Learned Denoiser $p_\theta$ (Row 3) across timesteps $t \in [1.00, 0.69, 0.38, 0.00]$ (the $N=16$ grid).*

**Plot-Specific Explanations (Figure 8 Reverse Dynamics):**
- **Row 1 (Oracle A - Joint):** Evaluates joint transitions using a shared latent component draw $K^*$, ensuring continuous contraction and discrete unmasking proceed in strict lockstep with zero spurious off-parity mode assignments.
- **Row 2 (Oracle B - Factorized):** Draws continuous and discrete latent modes independently. At intermediate steps ($t = 0.69, 0.38$), continuous particles begin contracting into quadrant basins before unmasking completes, breaking symmetry and driving parity agreement to recovery at $t=0.00$.
- **Row 3 (Learned Denoiser $p_\theta$):** Uses separate prediction heads for continuous clean target $\hat{X}_0$ and categorical logits $\hat{z}_c$. Its intermediate particle cloud closely mirrors Oracle B, contracting from isotropic Gaussian prior noise ($t=1.00$) through intermediate quadrant clusters into 4 sharply separated Gaussian clouds at $t=0.00$.

### Step-Budget Scaling Curves Across All Methods
Figure 9 plots the step budget curves across $N \in [1, 2, 4, 8, 16, 32, 64]$:

![Figure 9: Step-Budget Scaling Curves](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig9_learned_vs_oracle_step_curves.png)
*Figure 9: Quantitative comparison across step budgets $N \in [1, 2, 4, 8, 16, 32, 64]$ for Category-Geometry Agreement, Joint Contingency TV, and Continuous Wasserstein $\mathcal{W}_1$.*

> **Note on Figures 7B, 9 and 10 (audit, 2 December 2026).** The files in `figures/` were drawn on 1 November 2026 from an earlier evaluation and have not been regenerated (Dataset A's figures are frozen). Figure 9 shows older values than the text: learned agreement about $0.56$ at $N=1$ (text: $49.3\%$), learned Joint TV about $0.44$ at $N=1$ (text: $0.507$), learned W1 about $0.24$ at $N=16$ (text: $0.089$), and Oracle A W1 up to about $0.29$ (text: $\le 0.06$). Read the tables and numbers in the text, which come from `outputs/dataset_a/learned_vs_oracle_v2/` and the original three-seed runs. The regenerated plots for the raw-weight re-evaluation are in `outputs/dataset_a/learned_vs_oracle_v2/seed_22_eval_42_raw/figures/`.

**Plot-Specific Explanations (Figure 9 Scaling Curves):**
- **Panel 1 (Category-Geometry Agreement):** The learned denoiser ($p_\theta$, raw weights) follows a curve similar to Oracle B's: $49.34\% \pm 1.06\%$ at $N=1$, $85.76\%$ at $N=2$, $97.60\%$ at $N=4$, $99.91\% \pm 0.05\%$ at $N=16$ and $100.00\%$ at $N=64$. Oracles A and C stay at the Bayes ceiling ($\ge 99.9\%$ in every cell) for all $N \ge 1$. The $N=1$ similarity has different mechanisms: the learned model collapses to a point mass near the origin (W1 1.97), while Oracle B has correct marginals but random pairing.
- **Panel 2 (Joint Contingency TV):** Neural joint error falls from $0.5066 \pm 0.0106$ at $N=1$ to $0.0293 \pm 0.0067$ at $N=4$, $0.0144 \pm 0.0038$ at $N=16$ and $0.0130 \pm 0.0038$ at $N=64$ (original single-seed runs). The multi-seed re-evaluation gives $0.0143 \pm 0.0031$ and $0.0140 \pm 0.0061$. At 4,000 vs 10,000 points the exact-data floor is $0.0133 \pm 0.0054$, so the $N \ge 16$ values are at the floor and cannot be ranked against the oracles.
- **Panel 3 (Continuous Coordinate $\mathcal{W}_1$):** At low step budgets the neural model has large transport error (1.972 at $N=1$, 0.699 at $N=2$), because $\hat{X}_0$ MMSE estimates average across quadrants. With more steps, iterative contraction localizes the modes: $\mathcal{W}_1$ drops to 0.301 ($N=4$), 0.0889 ($N=16$) and 0.0408 ($N=64$) in the original runs. In the multi-seed re-evaluation the values are $0.0854 \pm 0.0069$ and $0.0591 \pm 0.0068$, against a floor of $0.0345 \pm 0.0118$: a small residual discrepancy.
- **Panel 3 (Continuous Coordinate $\mathcal{W}_1$ & The Three-Way Error Decomposition):** Panel 3 cleanly isolates three distinct error regimes across low step budgets:
  1. *Oracle A & C:* Zero cross-modal factorization error, zero unimodal averaging error ($\mathcal{W}_1 \approx 0.03$–$0.05$, at the finite-sample floor $0.0345 \pm 0.0118$).
  2. *Oracle B (Factorized):* Pure cross-modal factorization error with **zero unimodal averaging error**—because Oracle B samples continuous component $K_{\text{cont}}^*$ from the true 4-mode marginal mixture, its continuous geometry is already near-perfect at $N=1$ ($\mathcal{W}_{1,\text{coord}} \approx 0.04$), failing on cross-modal pairing ($50.2\%$ agreement in the single-seed sweep, $50.4\%$ over four seeds).
  3. *Neural Model ($p_\theta$, raw weights):* dominated by **unimodal conditional-mean averaging error** at low budgets ($\mathcal{W}_{1,\text{coord}} = 1.972$ at $N=1$, $0.699$ at $N=2$).
     - The continuous head is trained with MSE to predict $\hat{X}_0 = \mathbb{E}[X_0 \mid X_t, C_t]$. At $t=1$ it outputs the average of all four modes, approximately the origin, and the final step adds no noise.
     - With all mass near the origin, 49.3% agreement is just the sign of near-zero outputs. A factorization error cannot be separately identified at $N=1$.
     - As step budgets increase, iterative contraction breaks the symmetry: $\mathcal{W}_1$ drops to about 0.28 ($N=4$), 0.085 ($N=16$) and 0.059 ($N=64$) (multi-seed means).

![Figure 10: Final Distribution Scatter Across Step Budgets](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig10_final_distribution_scatter_comparison.png)
*Figure 10: Side-by-side 2D scatter plots across key reverse budgets $N \in [1, 2, 4, 16]$ illustrating single-step collapse ($N=1$) and multi-step recovery ($N \ge 4$).*

**Plot-Specific Explanations (Figure 10 Cluster Visualizations):**
- **$N=1$ Step:** Two different failure modes.
  - **Oracle B** produces correct quadrant clusters with categorical tokens ($C=0$ red, $C=1$ blue) scrambled across all 4 quadrants (50.2% agreement): the visual signature of factorized collapse.
  - **The learned model** produces a near-point mass at the origin (mean $|x| \approx 0.03$), because the final step to $s=0$ adds no noise: the signature of one-step mean collapse.
- **$N=2$ Steps:** Four quadrant lobes begin to condense, though substantial cross-quadrant label contamination remains ($~14\%$ off-parity particles).
- **$N=4$ Steps:** Four cleanly separated quadrant clusters emerge with $97.6\%$ parity agreement and minimal boundary misallocations.
- **$N=16$ Steps:** Clean four-mode parity mixture with sharp inter-quadrant boundaries and $4/4$ mode coverage. A small continuous discrepancy remains: W1 is about 2.0–2.5× the exact-data floor at $N=16$ and 1.4–1.7× at $N=64$.

---


### Resolution of Continuous Posterior Variance: Correcting the Dirac Delta Artifact

In early versions of the benchmark, an apparent paradox arose where the neural model achieved a substantially lower continuous Wasserstein distance than the analytical Oracle A:
- **Legacy Oracle A:** Continuous $\mathcal{W}_1 \approx \mathbf{0.409}$
- **Learned Neural Model ($p_\theta, N=16$):** Continuous $\mathcal{W}_{1, \text{coord}} \approx \mathbf{0.089}$ (original runs; $0.085$ over the 12 re-evaluated runs)

#### 1. Diagnosis of the Legacy Oracle Artifact
The legacy implementation of Oracle A predicted the reverse continuous update by setting the clean estimate directly to the deterministic cluster center:
$$\hat{X}_0 = \mu_{K^*} \in \{(\pm 2, \pm 2)\}$$
Because it omitted the within-cluster data posterior variance, as $t \to 0$ the generated particles contracted into infinitesimal point masses (Dirac delta peaks) with zero intra-cluster variance ($\sigma_{\text{intra}} = 0$).

The 1D Wasserstein distance between a Dirac delta mass $\delta_\mu$ and a Gaussian distribution $\mathcal{N}(\mu, \sigma^2)$ is given analytically by the expectation of a folded normal distribution:
$$\mathcal{W}_1(\delta_\mu, \mathcal{N}(\mu, \sigma^2)) = \mathbb{E}_{Z \sim \mathcal{N}(0, \sigma^2)}[|Z|] = \sigma \sqrt{\frac{2}{\pi}}$$
For cluster standard deviation $\sigma = 0.5$, this yields:
$$\mathcal{W}_1 = 0.5 \times \sqrt{\frac{2}{\pi}} \approx 0.3989$$
With finite-sample Monte Carlo error on 4,000 points, this reproduced the reported $\approx 0.409$ floor. Thus, legacy Oracle A was functioning as a mode-conditioned point denoiser rather than an exact continuous reverse sampler.

#### 2. The Exact Gaussian Posterior Bridge Correction
To establish a rigorous, genuinely exact analytical reference, `oracle_samplers.py` (via `sample_continuous_step_from_component`) was updated to sample from the exact conditional posterior distribution:
$$p(X_0 \mid X_t, K=k) = \mathcal{N}\left(\mu_{0 \mid t, k},\, \sigma_{0 \mid t}^2 I_2\right)$$
where the posterior mean and variance are given by standard Gaussian conjugate updating:
$$\mu_{0 \mid t, k} = \frac{\sigma_t^2 \mu_k + \alpha_t \sigma^2 X_t}{\sigma_t^2 + \alpha_t^2 \sigma^2}, \quad \sigma_{0 \mid t}^2 = \frac{\sigma^2 \sigma_t^2}{\sigma_t^2 + \alpha_t^2 \sigma^2}$$
Sampling $\hat{X}_0 \sim p(X_0 \mid X_t, K=k)$ before applying the reverse transition bridge $p(X_s \mid X_t, \hat{X}_0)$ ensures that within-cluster Gaussian variance is preserved at every reverse step.

#### 3. Empirical Verification of the Corrected Continuous Metrics
Following this correction, all three analytical oracles preserve the ground-truth intra-cluster variance ($\widehat{\sigma} \approx 0.50$), reducing coordinate-wise and sliced Wasserstein distances to the empirical two-sample Monte Carlo noise floor. The oracle rows below are one sampling seed (4,000 particles); over four seeds the coordinate W1 is $0.042$ (A, $N=1$), $0.039$ (A, $N=16$), $0.039$ (B, $N=16$) and $0.032$ (C, $N=1$). The learned rows are the original three runs ($N=16$: $\widehat\sigma$ recomputed from the saved checkpoints, raw weights):

| Method | Cluster Center | Intra-Mode Std ($\widehat{\sigma}$) | $\mathcal{W}_{1, \text{coord}}$ | $\mathcal{W}_{1, \text{sliced}}$ | Distribution Type |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Ground Truth (Reference)** | $(\pm 2, \pm 2)$ | **0.500** | $0.000$ (asymptotic) | $0.000$ (asymptotic) | 4 Gaussian Clouds |
| **Two-Sample MC Floor (4k vs 10k, mean of 300 replicates)** | $(\pm 2, \pm 2)$ | **0.499** | **0.0345** | **0.0392** | 4 Gaussian Clouds |
| **Oracle A (Corrected, $N=1$)** | $(\pm 2, \pm 2)$ | **0.505** | **0.021** | **0.022** | 4 Gaussian Clouds |
| **Oracle A (Corrected, $N=16$)** | $(\pm 2, \pm 2)$ | **0.495** | **0.036** | **0.045** | 4 Gaussian Clouds |
| **Oracle B (Factorized, $N=16$)** | $(\pm 2, \pm 2)$ | **0.498** | **0.053** | **0.062** | 4 Gaussian Clouds |
| **Oracle C (Sequential, $N=1$)** | $(\pm 2, \pm 2)$ | **0.497** | **0.031** | **0.032** | 4 Gaussian Clouds |
| **Learned Model ($p_\theta, N=16$)** | $(\pm 2, \pm 2)$ | **0.445** | **0.089** | **0.090** | 4 Gaussian Clouds |
| **Learned Model ($p_\theta, N=64$)** | $(\pm 2, \pm 2)$ | **0.467** | **0.041** | **0.067** | 4 Gaussian Clouds |

The analytical oracles now reproduce the true continuous distribution at the finite-sample floor, which eliminates the Dirac delta artifact. The trained model is close but not at the floor (coordinate W1 $0.085$ at $N=16$, 2.5× the floor; 1.7× at $N=64$), and its clusters are mildly under-dispersed (see item 3 of the generalization argument).


---

## 5. Architectural & Hyperparameter Analysis

To discuss whether alternative neural architectures or hyperparameters could improve results on Dataset A (no such experiment was run on Dataset A; this section is an argument, not a measurement):

### A. The Asymptotic Regime ($N \ge 16$ Steps)
In this regime, across three trained models (`22`, `10`, `99`) and four sampling seeds each (raw weights, 12 runs), the model achieved:
- **Category-Geometry Agreement:** **99.96% ± 0.02%** at $N=16$ and **99.99% ± 0.01%** at $N=64$, consistent with the Bayes limit of $99.99\%$.
- **Joint Contingency Total Variation:** **$0.0143 \pm 0.0031$** at $N=16$ and **$0.0140 \pm 0.0061$** at $N=64$. Both are within the exact-data floor ($0.0133 \pm 0.0054$) and indistinguishable from the oracles.
- **Mode Coverage:** **4/4 modes covered**, with per-mode frequencies of about 0.22–0.26 within the 1.2-radius window.
- **Continuous Coordinate-wise Wasserstein Distance ($\mathcal{W}_{1, \text{coord}}$):** **$0.0854 \pm 0.0069$** at $N=16$, contracting to **$0.0591 \pm 0.0068$** at $N=64$, against a floor of $0.0345 \pm 0.0118$.
- **Continuous Sliced Wasserstein Distance ($\mathcal{W}_{1, \text{sliced}}$):** **$0.0789 \pm 0.0050$** at $N=16$, contracting to **$0.0547 \pm 0.0057$** at $N=64$, against a floor of $0.0392 \pm 0.0107$. Oracle A gives 0.030 at $N=64$.

**Verdict on Asymptotic Regime:**  
At $N \ge 16$ the 1.26M residual MLP (raw weights) matches the Bayes agreement ceiling and reaches the exact-data floor on joint TV. A small but consistent continuous discrepancy remains: W1 is about 1.4–1.7× the floor at $N=64$. The model has sufficient capacity for Dataset A's 2D parity mixture, but this is empirical adequacy on this diagnostic benchmark, not optimality across architectures, objectives or samplers. The EMA weights, as configured, did not reach this quality.

---

### B. The Few-Step Regime ($N = 1, 2$ Steps)
In the single-step regime ($N=1$), both the neural denoiser and Oracle B reach ~50% agreement, for different reasons. Oracle B fails through factorization. The learned model fails through MSE mean collapse to the origin.

**Can a different neural network or set of hyperparameters fix the $N=1$ collapse within a factorized architecture?**  
**No.** Two independent obstacles each prevent it:

1. **Oracle Counterexample (factorization):**
   Oracle B uses the *exact marginal posterior distributions* $p(X_0 \mid X_1, C_1)$ and $p(C_0 \mid X_1, C_1)$, with no network, optimization or capacity error. It **still collapses to 50.15% agreement at $N=1$**.
2. **Product-of-Marginals Factorization, Not Representational Capacity:**
   The collapse occurs because factorized reverse sampling enforces conditional independence:
   $$p(X_s, C_s \mid X_t, C_t) \approx p(X_s \mid X_t, C_t) \cdot p(C_s \mid X_t, C_t)$$
   At $t=1$, the continuous state $X_1 \sim \mathcal{N}(0, I_2)$ and discrete state $C_1 = [M]$ contain zero mutual information regarding the clean cluster $K$. Drawing continuous and categorical updates independently from their marginal posteriors results in random quadrant pairings $50\%$ of the time.
3. **Hyperparameters Cannot Override Conditional Independence:**
   Increasing MLP depth, changing learning rates, tuning loss weights ($\lambda_{\text{cont}}, \lambda_{\text{cat}}$), or scaling capacity cannot force independent product-of-marginals draws to be coupled in a single step.
4. **Mean Prediction (learned models):**
   Even with perfect training, an MSE continuous head at $t=1$ outputs $\mathbb{E}[X_0 \mid X_1, C_1]$. That averages the modes compatible with the conditioning information, and the final step adds no noise. This is a second, independent obstacle, and it also affects coupled (cascaded) learned models; see Section C below.
5. **Exact Coupled Transitions (Oracle C) Avoid the Factorization Collapse:**
   By applying the exact chain rule of probability:
   $$p(X_0, C_0 \mid X_1, C_1) = p(C_0 \mid X_1, C_1) \cdot p(X_0 \mid C_0, X_1, C_1)$$
   sequential conditioning first samples the clean discrete label $C_0 \sim p(C_0)$ and then immediately conditions the continuous reverse draw on this realized label ($C_s = C_0$ at target time $s=0.0$). The categorical likelihood term $p(C_0 \mid K=k)$ prunes the two parity-incompatible quadrant modes, sampling $X_0$ exclusively from the compatible modes.
   - **Empirical Result:** Oracle C achieves **99.98% agreement and Joint TV = 0.0065 in a single step ($N=1$)** in the single-seed sweep (**0.013 ± 0.005** over four sampling seeds, at the finite-sample floor).
   - Oracle C and Oracle A are both exact samplers, and with $\alpha_1 = 0$ any exact sampler draws the data law in one step. The oracle comparison therefore shows that *exact* product-of-marginals factorization loses the coupling at $N=1$, while exact coupled transitions do not.
   - For learned models, coupling alone is not sufficient at $N=1$: the continuous head must also represent the multimodal $p(X_0 \mid C_0)$ (Section C).

---

> End of part 5 of 6. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-6-of-6.md
