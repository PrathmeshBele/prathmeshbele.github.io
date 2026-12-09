> Plain text version of "Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds", part 1 of 6. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-2-of-6.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_A_MILESTONE_REPORT.html)

# Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds

**Dataset Identifier:** Dataset A (Analytic Parity Gaussian Mixture)  
**Status:** **COMPLETED & ARCHIVED**  
**Milestone Phases:** Phase 1 (Dataset & Invariants), Phase 2 (Analytical Oracles), Phase 3 (Neural Model & Training), Phase 4 (Comparative Diagnostics)  
**Hardware & Environment:** Google Colab Tesla T4 GPU (14.56 GB VRAM, PyTorch 2.11.0+cu130, Python 3.13)  
**Date of Archive:** October 30, 2026 (revised 14–17 November 2026 after an external review, and corrected again on 2 December 2026 by a line-by-line audit against code and result files)  

> [!IMPORTANT]
> **Which network weights each number comes from.** Training-time validation metrics (validation agreement, best Joint TV, `best.pt` selection) were computed with the **EMA** model. The Phase 4 comparative evaluation (`scripts/evaluate_learned_vs_oracle.py`) loads the **raw** (non-EMA) weights: the loader looks for an `ema_weights` key, but training saves the EMA state dict directly, so it falls back to the raw parameters.
> - All Phase 4 neural numbers (step-budget curves, W1, Figures 8–10, and the multi-seed re-evaluation in §3 and §4) describe the raw-weight model. The evaluator now takes `--weights {raw,ema}` (default `raw`) and records the choice in `run_metadata.json`.
> - The EMA model (decay 0.9999, no warmup, 20,000 steps) retains about 13.5% of its random initialization. Evaluated directly (3 models, sampling seed 42), it is strongly underdispersed: coordinate W1 0.41 at N=16 and 0.59 at N=64, against 0.085 and 0.059 for the raw weights. Its agreement is still 99.9%.
> - Tables that combine training-time and Phase 4 columns therefore mix two networks; this is noted where it applies.

---

## Executive Summary

### Research Motivation & Context
Generative modeling of mixed-state data—simultaneously containing continuous variables (e.g., spatial coordinates, sensor measurements, financial amounts) and discrete variables (e.g., atom types, categorical classes, discrete operational modes)—is critical across scientific disciplines, from molecular design to tabular synthesis and robotics. Standard diffusion architectures handle mixed modalities by combining continuous diffusion (e.g., Gaussian VP SDEs) with discrete diffusion (e.g., D3PM absorbing state masking).

However, in multi-modal systems, continuous and discrete variables are often entangled through complex joint dependencies. This research program investigates the fundamental failure mechanisms, discretization dynamics, and representation bounds of hybrid continuous-discrete diffusion.

By designing an analytically solvable 4-mode parity Gaussian mixture (**Dataset A**) with closed-form Bayes-optimal bounds and exact reverse posterior transitions, we rigorously isolate:
1. **Neural Denoiser Approximation Error** (capacity and objective convergence).
2. **Reverse Sampling Factorization Error** (assuming continuous and discrete updates are conditionally independent during finite reverse steps).
3. **Discretization Budget Sensitivity** ($N \in [1, 2, 4, 8, 16, 32, 64]$ steps).

### Notation & Key Concepts Quick Reference

| Symbol / Term | Formal Definition | Physical Meaning in Dataset A |
| :--- | :--- | :--- |
| **$X \in \mathbb{R}^2$** | Continuous 2D vector | Spatial coordinates centered at four quadrant modes $(\pm 2, \pm 2)$ |
| **$C \in \{0, 1\}$** | Discrete binary token | Categorical parity label: $C = 0$ for Quads I & III, $C = 1$ for Quads II & IV |
| **$[M] = -1$** | Absorbing mask token | Corrupted categorical state indicating an unobserved / masked label |
| **$\rho \in [0, 1]$** | Dependence parameter | Coupling strength: $\rho = 1.0$ (deterministic parity), $\rho = 0.0$ (independent) |
| **$N \in [1, 64]$** | Reverse step budget | Number of finite discretization intervals on reverse trajectory $t = 1.0 \to 0.0$ |
| **$w_k(X_t, C_t, t)$** | $p(K=k \mid X_t, C_t)$ | Exact closed-form Bayesian posterior probability for cluster mode $k \in \{0, 1, 2, 3\}$ |
| **$\text{Agr}$** | $\mathbb{P}(C = \text{parity}(X))$ | Category-Geometry parity agreement ($\text{Chance} = 50.0\%$, $\text{Ceiling} = 99.99\%$) |
| **$\text{TV}_{\text{joint}}$** | $\frac{1}{2}\sum \Vert T_{\text{gen}} - T_{\text{ref}}\Vert_1$ | Joint contingency table total variation ($0.0 = \text{identical}$, $0.5 = \text{total collapse}$) |
| **$\mathcal{W}_{1, \text{coord}}$** | Coordinate-wise $\mathcal{W}_1$ | Mean 1D Wasserstein distance along coordinate axes (finite-sample floor $= 0.0345 \pm 0.0118$, 4,000 vs 10,000 points) |
| **$\mathcal{W}_{1, \text{sliced}}$** | 2D Sliced $\mathcal{W}_1$ | Multi-dimensional Wasserstein distance capturing full 2D geometry (finite-sample floor $= 0.0392 \pm 0.0107$) |
| **NFE** | Number of Function Evals | Neural forward model passes per reverse trajectory ($= N$ steps) |

### Key Empirical Findings
- **The Single-Step Factorization Collapse ($N=1$):** When sampling in a single reverse step, factorizing the reverse transition into independent marginal draws drops category-geometry agreement to **50.15% (~50.2%, pure chance; $50.4\% \pm 0.3\%$ over four sampling seeds)** and inflates Joint Contingency Total Variation (TV) to **0.498** (0.496 over four seeds; $0.500$ is the value for fully decoupled $C$ and $X$, not a maximum), *even when using mathematically exact analytical oracle denoisers*.
- **The Marginal Fidelity Illusion (Oracle B):** At $N=1$, the exact factorized oracle has near-zero marginal error (W1 coordinate ≈ 0.04, at the finite-sample floor; categorical TV ≈ 0.001–0.012) while its joint dependence has completely collapsed. Standard marginal metrics can therefore mask severe joint collapse. The learned model behaves differently at N=1: it collapses to a point mass near the origin (W1 ≈ 1.96–1.97), so its marginals also fail.
- **Exact Coupled Transitions Need No Steps ($N=1$):** Oracle C applies the exact chain rule; at $N=1$, where $X_1$ and $C_1$ carry no information, $p(X_0, C_0 \mid X_1, C_1) = p(C_0) \cdot p(X_0 \mid C_0)$: it samples the discrete token first and conditions continuous generation on the realized category. It achieves **99.98% agreement** (Bayes ceiling 99.99%) and Joint TV = **0.0065** in the single-seed sweep (**0.013 ± 0.005** over four sampling seeds, i.e. at the finite-sample floor of 0.0133) in a **single reverse step**.
  - Oracle C and Oracle A are both exact samplers: two exact ways of sampling the same transition (A draws one shared latent component; C draws the label first and then the continuous part). Because $\alpha_1 = 0$, any exact sampler draws the data law directly in one step.
  - The informative contrast is with Oracle B. *Exact* product-of-marginals factorization loses the coupling at N=1; an exact coupled transition does not.
  - This does not imply that a learned coupled model succeeds at N=1. An MSE continuous head cannot represent the bimodal $p(X_0 \mid C_0)$ (§5).
- **Factorized Recovery Across Steps ($N \ge 4$):** On Dataset A's 4-Gaussian mixture, Oracle B recovers quickly (single-seed sweep: $95.1\%$ at $N=2$, $99.1\%$ at $N=4$, about $100\%$ at $N \ge 16$; four sampling seeds: $94.7\%$, $98.7\%$, $99.99\%$). The learned denoiser (raw weights, 12 runs) recovers more slowly: $85.4\%$ at $N=2$, $97.5\%$ at $N=4$, $99.96\%$ at $N=16$. On this 2D toy problem the factorization error is therefore minor from a few steps on, which suggests that Dataset A is only a sanity check; whether it stays minor in higher dimensions is what Datasets B and C test.
- **Asymptotic Convergence Across Independent Seeds ($N \ge 16$):** A 1.26M-parameter Residual MLP (`HybridDiffusionMLP`, 1,257,476 parameters) trained for 20,000 steps on Colab GPU across three random seeds (`22`, `10`, `99`) reaches **99.92% ± 0.03% EMA validation agreement** ($N=16$, 2,000 samples), within 0.07 percentage points of the Bayes ceiling of $99.99\%$, and covers all 4/4 modes.
  - **Phase 4 re-evaluation (raw weights, 3 trained models × 4 sampling seeds, 4,000 vs 10,000 points):**
    - Joint TV is $0.0143 \pm 0.0031$ at N=16 and $0.0140 \pm 0.0061$ at N=64, at the simulated true-data floor of $0.0133 \pm 0.0054$.
    - Coordinate W1 is $0.0854 \pm 0.0069$ at N=16 and $0.0591 \pm 0.0068$ at N=64, against a floor of $0.0345 \pm 0.0118$.
    - Sliced W1 is $0.0547 \pm 0.0057$ at N=64, against a floor of $0.0392 \pm 0.0107$.
    - So joint category–geometry structure is recovered to within finite-sample error, while a small continuous discrepancy remains (§4).
  - The minimum Joint TV over training checkpoints, $0.0088 \pm 0.0019$, is selection-biased. For exact data, the best of 10 validation evaluations is $0.0124 \pm 0.0035$. It is not evidence of performance below the floor.
  - Validation metrics use the EMA model; Phase 4 metrics use the raw weights (see the note above).

```
Reverse Denoising Step Budget Scaling: Category-Geometry Agreement
100% ────●─────────●─────────●─────────●─────────●─────────●─────────●  Oracle A (Exact Joint, 99.95%-100%)
     ────▲─────────▲─────────▲─────────▲─────────▲─────────▲─────────▲  Oracle C (Sequential Conditional, 99.98%-100%)
         |         |         ■─────────■─────────■─────────■─────────■  Oracle B (Factorized)
 95% ────┼─────────■ (95.1%)
         |
 50% ────■ (50.2% Factorization Collapse)
         └─────────┴─────────┴─────────┴─────────┴─────────┴─────────┘
        N=1       N=2       N=4       N=8       N=16      N=32      N=64
```

*(Oracle B at $N=4$ and $N=8$ is $99.1\%$ and $99.85\%$ in the single-seed sweep; the chart draws it on the $100\%$ row.)*

> [!NOTE]
> This milestone and all associated files documented here apply strictly to **Dataset A**. Future datasets (Dataset B: Nonlinear mixed tables, Dataset C: Graph topology and geometry, Dataset D: Alternating trajectories and decisions, Dataset E: Action plans with amounts and anticipatory motion) maintain their own independent configurations, scripts, and documentation.

---

## 1. Problem Formulation & Dataset A Ground Truth

### Target Joint Law (`DatasetAGenerator` in `datasets/dataset_a.py`)
Let $S = (S_1, S_2) \in \{-1, +1\}^2$ be uniformly distributed over the four quadrant sign combinations. Continuous coordinates $X \in \mathbb{R}^2$ and categorical state $C \in \{0, 1\}$ are generated via:
$$X = a \cdot S + \sigma \cdot \epsilon, \quad \epsilon \sim \mathcal{N}(0, I_2)$$
$$C_{\text{parity}} = \begin{cases} 0 & \text{if } S_1 S_2 = +1 \quad (\text{Quadrants I and III}) \\ 1 & \text{if } S_1 S_2 = -1 \quad (\text{Quadrants II and IV}) \end{cases}$$

Under correlation control parameter $\rho \in [0, 1]$:
$$C = \begin{cases} C_{\text{parity}} & \text{with probability } \rho \\ \text{Uniform}(\{0, 1\}) & \text{with probability } 1 - \rho \end{cases}$$

- **Physical Interpretation of $\rho$:**
  - $\rho = 1.0$ (Primary Benchmark): **Deterministic Parity Coupling**. Category $C$ equals the parity of the latent mixture component with probability 1; it agrees with the parity of the observed quadrant with probability $99.9937\%$ (see the Bayes ceiling below).
  - $\rho = 0.5$: **Partial Coupling**. Category $C$ matches parity with $75\%$ probability ($0.5 \times 1.0 + 0.5 \times 0.5$) and disagrees with probability $25\%$.
  - $\rho = 0.0$: **Total Decoupling**. Category $C$ is an independent fair coin flip ($C \perp X$), yet the continuous and categorical marginal distributions remain completely unchanged.

---

### Forward Corruption Dynamics: Continuous & Discrete Noise Schedules

The forward diffusion process progressively destroys structure from clean data ($t=0.0$) to uninformative noise ($t=1.0$) across two fundamentally different modalities:

#### 1. Continuous Forward Process (Variance-Preserving Gaussian VP SDE)
Continuous coordinates $X_0 \in \mathbb{R}^2$ are corrupted via a continuous Gaussian diffusion process (`continuous_noise.py`):
$$q(X_t \mid X_0) = \mathcal{N}\left(X_t;\, \alpha_t X_0,\, \sigma_t^2 I_2\right)$$
where the scale factor $\alpha_t$ and noise variance $\sigma_t$ follow a **Variance-Preserving (VP) Cosine Schedule**:
$$\alpha_t = \cos\left(\frac{\pi}{2} t\right), \quad \sigma_t = \sin\left(\frac{\pi}{2} t\right), \quad \alpha_t^2 + \sigma_t^2 = 1$$
- **Endpoints:**
  - At $t=0.0$: $\alpha_0 = 1.0, \sigma_0 = 0.0 \implies X_0$ (clean data).
  - At $t=1.0$: $\alpha_1 = 0.0, \sigma_1 = 1.0 \implies X_1 \sim \mathcal{N}(0, I_2)$ (standard isotropic Gaussian prior).

#### 2. Discrete Forward Process (Absorbing-State Masking / D3PM)
Categorical labels $C_0 \in \{0, 1\}$ are corrupted via an absorbing state masking process (`discrete_noise.py`), a variant of the Discrete Denoising Diffusion Probabilistic Model (D3PM) framework:
Clean token $C_0$ survives with probability $\beta(t)$, or transitions into an absorbing mask state $[M] = -1$ with probability $1 - \beta(t)$:
$$\beta(t) = (1 - t)^\gamma, \quad (\text{benchmark setting: } \gamma = 1.0 \implies \beta(t) = 1 - t)$$
$$q(C_t \mid C_0) = \begin{cases} \beta(t), & \text{if } C_t = C_0 \\ 1 - \beta(t), & \text{if } C_t = [M] = -1 \\ 0, & \text{if } C_t \in \{0, 1\} \setminus \{C_0\} \end{cases}$$
- **Endpoints:**
  - At $t=0.0$: $\beta(0) = 1.0 \implies C_0$ (clean categorical state).
  - At $t=1.0$: $\beta(1) = 0.0 \implies C_1 = [M] = -1$ with probability $1.0$ (pure mask prior).

---

### Fixed Benchmark Parameters
- Mode separation center: $a = 2.0$ (cluster centers at $(\pm 2.0, \pm 2.0)$)
- Component standard deviation: $\sigma = 0.5$ (Gaussian cluster width)
- Dependence parameter: $\rho = 1.0$ (with systematic sweeps across $\{0.0, 0.5, 1.0\}$)
- Continuous dimension: $d = 2$
- Number of clean categories: $K = 2$ ($\{0, 1\}$), plus absorbing mask token $[M] = -1$ (3 total tokens)
- Categorical survival schedule exponent: $\gamma = 1.0$ (linear unmasking)

### Exact Analytical Invariants
1. **Marginal Invariance:** For all $\rho \in [0, 1]$, the continuous marginal density $p(X) = \frac{1}{4} \sum_{k=0}^3 \mathcal{N}(X; \mu_k, \sigma^2 I_2)$ and categorical marginal $p(C) = [0.5, 0.5]$ are strictly invariant (`sample()` in `datasets/dataset_a.py`).
2. **Closed-Form Bayes-Optimal Agreement:** (`bayes_optimal_agreement()` in `datasets/dataset_a.py`)
   $$\mathbb{P}(C = \text{parity}(X)) = \frac{1 + \rho \cdot \operatorname{erf}\left(\frac{a}{\sigma \sqrt{2}}\right)^2}{2}$$
   For our primary benchmark setting ($a=2.0, \sigma=0.5, \rho=1.0$):
   $$\operatorname{erf}(2.0 / (0.5 \sqrt{2})) = \operatorname{erf}(2 \sqrt{2}) \approx 0.9999366 \implies \mathbb{P}_{\text{Bayes}} = 99.9937\%$$
   > [!NOTE]
   > **Mathematical Distinction: Latent-Component Parity vs. Observed-Coordinate Parity:**  
   > In Dataset A, the categorical label $C$ is conditionally coupled to the *latent mixture component* $K$ via $P(C = \text{parity}(K) \mid K) = \frac{1+\rho}{2}$, whereas the empirical agreement metric evaluates the signs of the *realized continuous coordinates*: $\text{parity}(X) = \text{sign}(X_1) \times \text{sign}(X_2)$ (written as 0 for $+1$ and 1 for $-1$ in the metric definitions below). These two parities can differ if within-cluster continuous Gaussian noise crosses a coordinate axis ($X_1$ or $X_2$ crossing 0).  
   > For cluster center $a = 2.0$ and cluster standard deviation $\sigma = 0.5$, the tail probability of a coordinate crossing zero is $\Phi(-a/\sigma) = \Phi(-4.0) \approx 3.167 \times 10^{-5}$. The probability of crossing an odd number of coordinate axes (which flips observed parity) is $2 \Phi(-4)(1 - \Phi(-4)) \approx 6.33 \times 10^{-5}$.  
   > On a finite evaluation batch of 4,000 particles, the expected number of boundary crossings is $4000 \times 6.33 \times 10^{-5} \approx 0.25$ points; the Poisson probability of observing zero crossings in 4,000 samples is $e^{-0.2534} \approx 77.6\%$. Consequently, reported empirical agreement rates of "100.0%" (or $100.00\% \pm 0.00\%$) reflect finite-sample observations consistent with the $99.9937\%$ Bayes ceiling, rather than a mathematical guarantee that continuous Gaussian tails are strictly bounded.
3. **Exact Noisy Mixture Posteriors:** (`exact_component_posteriors()` and `exact_component_posteriors_hybrid()` in `processes/joint_corruption.py`). Forward convolved Gaussian VP noise and discrete absorbing masking allow computing exact noisy-time component weights $w_k(X_t, C_t, t)$ analytically across any correlation parameter $\rho \in [0, 1]$:
   $$p(X_t \mid K=k) = \mathcal{N}\left(X_t;\, \alpha_t \mu_k,\, \sigma_{\text{eff}}^2(t) I_2\right), \quad \sigma_{\text{eff}}^2(t) = (\alpha_t \sigma)^2 + \sigma_t^2$$
   $$P(C_0 = c \mid K = k) = \rho \cdot \mathbb{I}[c = \text{parity}(k)] + \frac{1 - \rho}{2}$$
   $$p(C_t \mid K=k) = \begin{cases} 1 - \beta(t), & \text{if } C_t = [M] \\ \beta(t) \cdot P(C_0 = C_t \mid K=k), & \text{if } C_t \in \{0, 1\} \end{cases}$$
   $$w_k(X_t, C_t, t) = p(K=k \mid X_t, C_t, t) = \frac{\pi_k \cdot p(X_t \mid K=k) \cdot p(C_t \mid K=k)}{\sum_{j=0}^3 \pi_j \cdot p(X_t \mid K=j) \cdot p(C_t \mid K=j)}$$

> End of part 1 of 6. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-2-of-6.md
