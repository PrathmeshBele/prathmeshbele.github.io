> Plain text version of "Dataset B Specification: Nonlinear Mixed Tables with Controlled Dependence and Invertible Coupling", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_SPEC.html)

#### D. Categorical Column Total Variation ($\overline{\text{TV}}_{\text{cat}}$)
Evaluates the marginal frequency balance across all 8 categorical columns:
$$\overline{\text{TV}}_{\text{cat}} = \frac{1}{8} \sum_{g=1}^8 \frac{1}{2} \sum_{k=0}^3 \left| p_{\text{gen}}(C_g = k) - p_{\text{ref}}(C_g = k) \right|$$
- **Role:** Measures whether individual discrete columns remain uniform ($p(C_g) = [0.25, 0.25, 0.25, 0.25]$).
- **Bounding Target:** $\le 0.015$ (near-zero across all valid models).

---

### 2. Joint Cross-Modality Fidelity Metrics

#### A. Continuous Correlation Matrix Frobenius Discrepancy ($\Delta R_{\text{cont}}$)
Quantifies whether the model captures linear and monotonic continuous feature interactions across all $\binom{32}{2} = 496$ continuous pairs:
$$\Delta R_{\text{cont}} = \|R_{\text{gen}} - R_{\text{ref}}\|_F = \sqrt{\sum_{i=1}^{32} \sum_{j=1}^{32} (R_{\text{gen}, ij} - R_{\text{ref}, ij})^2}$$
where $R \in \mathbb{R}^{32 \times 32}$ is the empirical Pearson correlation matrix.
- **Role:** Evaluates whether nonlinear coupling $F_\beta$ and cross-group interactions are preserved.
- **Diagnostic Behavior:** Under factorized collapse at $N=1$, correlations between continuous dimensions belonging to different groups drop significantly toward zero.

#### B. Pairwise Categorical Contingency Total Variation ($\overline{\text{TV}}_{\text{cat-pair}}$)
Measures the joint distribution fidelity across all $\binom{8}{2} = 28$ pairwise discrete interactions:
$$\overline{\text{TV}}_{\text{cat-pair}} = \frac{1}{28} \sum_{1 \le g_1 < g_2 \le 8} \frac{1}{2} \sum_{k_1=0}^3 \sum_{k_2=0}^3 \left| T_{\text{gen}}^{(g_1, g_2)}(k_1, k_2) - T_{\text{ref}}^{(g_1, g_2)}(k_1, k_2) \right|$$
where $T^{(g_1, g_2)}(k_1, k_2) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(C_{g_1}^{(i)} = k_1 \text{ and } C_{g_2}^{(i)} = k_2)$ is the normalized $4 \times 4$ pairwise contingency table.
- **Role:** Guards against intra-categorical independence collapse.

#### C. Category-Conditioned Continuous Subgroup Mean Discrepancy ($\Delta_\mu$)
Directly assesses whether continuous features cluster into the correct conditional sub-manifolds for each discrete category:
$$\Delta_\mu = \frac{1}{8 \times 4} \sum_{g=1}^8 \sum_{k=0}^3 \left\| \mathbb{E}[X_g \mid C_g = k]_{\text{gen}} - \mathbb{E}[X_g \mid C_g = k]_{\text{ref}} \right\|_2$$
where $X_g \in \mathbb{R}^4$ is the 4D continuous subvector corresponding to group $g$.
- **Role:** Primary analog to Dataset A's Category-Geometry Agreement in high dimensions. If $X$ and $C$ decouple, $\Delta_\mu$ spikes because conditional means revert to unconditional marginal means.

#### D. Mutual Information Preservation Gap ($\Delta \text{MI}$)
Measures whether the statistical dependency $I(C_g; X_g)$ between each discrete column and its corresponding continuous block is preserved:
$$\Delta \text{MI} = \frac{1}{8} \sum_{g=1}^8 \left| \widehat{I}_{\text{gen}}(C_g; X_g) - \widehat{I}_{\text{ref}}(C_g; X_g) \right|$$
computed using Gaussian block covariance entropy proxies or $k$-nearest-neighbor estimators.

#### E. Category-Geometry Bayes Agreement Rate and Theoretical Baselines
Measures whether generated pairs $(C, X)$ preserve the correct cross-modality classification correspondence:
$$\text{Agreement}(C, X) = \frac{1}{8 N} \sum_{i=1}^N \sum_{g=1}^8 \mathbb{I}\left( C_{i, g} = k_g^*(X_i) \right)$$
where $k_g^*(X)$ is the exact Bayes-optimal decision rule for group $g$:
$$k_g^*(X) = \arg\max_{k \in \{0, 1, 2, 3\}} p(C_g = k \mid X) = \arg\max_{k \in \{0, 1, 2, 3\}} \mathcal{N}\left((F_\beta^{-1}(X))_g;\, \mu_{g,k},\, \Sigma_{g,k}\right)$$

##### Mathematical Derivation of Theoretical Baselines ($84.92\%, 54.85\%, 25.00\%$):
1. **Intrinsic Gaussian Overlap Error in $\mathbb{R}^4$ ($A(1.0) \approx 84.92\%$):**  
   Conditional on category $C_g = k$, continuous coordinates are drawn from $\mathcal{N}(\mu_{g,k}, \Sigma_{g,k})$ in $\mathbb{R}^4$. Because cluster means have separation scale $s_\mu = 1.0$ and covariances have trace 4 (average variance $\approx 1.0$ per dimension), the four Gaussian ellipsoids possess overlapping tails. Even on $100\%$ genuine ground-truth data, approximately $15.08\%$ of samples naturally fall closer to or have higher density under an adjacent cluster center than their true generating center. The expected clean Bayes accuracy at full coupling ($\rho = 1.0$) is therefore:
   $$A(1.0) = 1.00 - \text{Bayes Error} = 1.00 - 0.1508 = \mathbf{84.92\%}$$
2. **Linear Interpolation Across Dependence $\rho$:**  
   Because dependence is governed by the row-level switch $B \sim \operatorname{Bernoulli}(\rho)$, where $B=0$ replaces $C$ with uniform independent categories (chance accuracy $1/4 = 25.00\%$), the expected Bayes agreement scales linearly:
   $$A(\rho) = \frac{1}{4} + \rho \cdot \left( A(1.0) - \frac{1}{4} \right)$$
   - At $\rho = 1.0$: $0.25 + 1.0 \times (0.8492 - 0.25) = \mathbf{84.92\%}$ (empirical 5k reference: $84.9175\%$)
   - At $\rho = 0.5$: $0.25 + 0.5 \times (0.8492 - 0.25) = \mathbf{54.85\%}$ (empirical 5k reference: $54.845\%$)
   - At $\rho = 0.0$: $0.25 + 0.0 = \mathbf{25.00\%}$ (empirical 5k reference: $25.240\%$)
3. **The "Agreement Illusion" Diagnostic Principle:**  
   $A(\rho)$ is a two-sided distribution match target, **not** a score to be maximized. If a generator achieves agreement significantly *higher* than $84.92\%$ (e.g. single-step cascade reaching $96.75\%$), it indicates **severe conditional underdispersion / variance collapse**: the reverse process artificially concentrates points near cluster centroids deep inside the decision region while failing to generate the true distribution tails.
- **Diagnostic Behavior:** At $\rho = 1.0$, $\Delta \text{MI}$ is maximized under factorized collapse ($N=1$) and contracts to $\approx 0$ as reverse step count $N$ reaches convergence.

---

### 3. Downstream Machine Learning Utility (TSTR)

To evaluate whether generated synthetic tables can substitute for real data in downstream tasks:
- **Protocol:** Train a predictive model (LightGBM / MLP) to predict discrete column $C_g$ from continuous features $X$:
  1. **TRTR (Train Real, Test Real):** Train on real reference split (50,000 points), test on held-out reference test set. Sets the empirical upper bound $\text{Acc}_{\text{TRTR}}$.
  2. **TSTR (Train Synthetic, Test Real):** Train on 50,000 generated synthetic points from the diffusion model, test on the identical held-out reference test set $\text{Acc}_{\text{TSTR}}$.
  3. **Utility Retention Gap:**
     $$\Delta \text{Utility} = \text{Acc}_{\text{TRTR}} - \text{Acc}_{\text{TSTR}}$$
- **Significance:** A generator that matches marginal distributions but suffers from joint factorization collapse will experience catastrophic drops in TSTR performance ($\Delta \text{Utility} \gg 0$).

---

### 4. Computational Efficiency & Budget Scaling

- **Latency per Sample (ms):** $\text{Latency} = \frac{\text{Wall-clock inference time (seconds)}}{N_{\text{samples}}} \times 1000$.
- **Training Throughput (samples/sec):** Measured via `scripts/benchmark_hardware.py` across batch sizes $\{128, 256, 512\}$.
- **Number of Function Evaluations (NFE):** Reverse step budgets $N \in [1, 2, 4, 8, 16, 32, 64]$.
- **Peak GPU VRAM:** Measured on Colab Tesla T4 and A100 GPU environments.

---

## 6. Implementation Sequence & Instructions for Agents

Any incoming coding agent executing Dataset B must adhere strictly to the following step-by-step checklist:

### Phase 1: Ground Truth Dataset & Verification Tests
- [ ] Create `configs/dataset_b_config.py` defining `DatasetBConfig` with parameters:
  - `num_groups = 8`, `group_continuous_dim = 4`, `num_categories = 4` ($d=32, G=8$).
  - `beta` in $\{0.0, 0.5, 1.0\}$, `rho` in $\{0.0, 0.5, 1.0\}$.
  - Decoupled seeds: `param_seed=42`, `train_seed=1001`, `val_seed=2002`, `test_seed=3003`, `ref_seed=4004`, `val_corruption_seed=5005`.
- [ ] Create `datasets/dataset_b.py` implementing `DatasetBGenerator`:
  - Sampling of $\mu_{g,k}$ and $\Sigma_{g,k}$ saved once to `data/dataset_B/parameters.npz`.
  - Invertible affine coupling $F_\beta$ and $F_\beta^{-1}$.
  - Bernoulli dependence branch for $\rho$.
- [ ] Create `tests/test_dataset_b.py`:
  - Assert $\|F_\beta^{-1}(F_\beta(Z)) - Z\|_\infty < 10^{-6}$.
  - Assert covariance matrices are strictly positive definite ($\lambda_{\min} > 0.1$).
  - Assert two-sample KS test on continuous marginals and Chi-squared test on categorical marginals yield $p > 0.05$ across $\rho \in \{0.0, 1.0\}$ (proving marginal invariance).
  - Assert analytical log-likelihood pullback $\log p_X(X)$ matches numerical mixture calculations.
- [ ] Create `scripts/generate_dataset_b_splits.py`:
  - Generate and save immutable splits in `data/dataset_B/`:
    `val.npz` (20,000 observations), `test.npz` (50,000 observations), `ref.npz` (50,000 observations).
- [ ] Create `visualization/plot_dataset_b.py` to produce Figures 11–13 (clean distributions, correlation heatmaps, coupling transforms).

### Phase 2: Neural Model Architecture & Overfit Smoke Test
- [ ] Create `models/hybrid_transformer.py` implementing the 16.6M-parameter (6 blocks, width 384) `HybridTransformer`.
- [ ] Update `losses/hybrid_loss.py` or create tabular loss tracking continuous MSE ($\mathbb{R}^{32}$ Euclidean squared error) and multi-column cross-entropy (nats) as distinct dimensional quantities.
- [ ] Create test in `tests/test_model_and_overfit.py` verifying small-batch overfit on 16 Dataset B samples in $\le 300$ steps (loss $< 0.01$).

### Phase 3: Hardware Benchmarking & Colab Training
- [ ] Profile throughput on Colab GPU via `scripts/benchmark_hardware.py` on Dataset B.
- [ ] Create `scripts/train_dataset_b.py` supporting multi-seed runs, EMA, and checkpoint persistence.
- [ ] Create `notebooks/colab_runner_dataset_b.ipynb` for remote execution.
- [ ] Train across factorial conditions ($\beta \times \rho$).

### Phase 4: Comparative Diagnostics & Milestone Report
- [ ] Create `scripts/evaluate_dataset_b.py` measuring coordinate-wise $\mathcal{W}_{1, \text{coord}}$, 32D sliced $\mathcal{W}_{1, \text{sliced}}$, analytical pullback log-likelihood, correlation Frobenius error $\Delta R_{\text{cont}}$, and TSTR classifier accuracy across step budgets $N \in [1, 64]$.
- [ ] Generate comparative figures (Parallel vs Cascade sampling).
- [ ] Log experiment entries in `RESEARCH_LOG.md`.
- [ ] Author final milestone report: `docs/DATASET_B_MILESTONE_REPORT.md`.

---

## 7. Non-Negotiable Scientific Guardrails for Dataset B

1. **Do NOT Claim Exact Noisy Reverse Transitions:**
   While Dataset A permitted exact analytical noisy mixture posteriors, the nonlinear coupling transform $X = F_\beta(Z)$ renders noisy-time continuous mixture convolutions analytically intractable for $\beta > 0$. **Do not fabricate or claim exact noisy-time analytical oracles for Dataset B.**
2. **Preserve Immutability of Dataset A:**
   Do **NOT** alter any file in `data/dataset_A/`, `tests/test_dataset_a.py`, `samplers/oracle_samplers.py`, or `docs/DATASET_A_MILESTONE_REPORT.md`.
3. **Decouple Configurations & Scripts:**
   All Dataset B code must live in its own files (`dataset_b_config.py`, `dataset_b.py`, `train_dataset_b.py`). Never introduce conditional branching inside Dataset A scripts to accommodate Dataset B.
4. **Pre-Flight Test Gate:**
   Before writing any training code for Dataset B, ensure all 18 existing tests pass cleanly (`pytest tests/ -v`).

> End of the document.
