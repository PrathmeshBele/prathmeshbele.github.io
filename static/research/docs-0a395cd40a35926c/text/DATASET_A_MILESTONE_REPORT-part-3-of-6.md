> Plain text version of "Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds", part 3 of 6. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-2-of-6.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-4-of-6.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_A_MILESTONE_REPORT.html)

### 2.1 Theoretical Foundation: What is an Analytical Oracle Denoiser?

An **Analytical Oracle** is an idealized, non-parametric denoiser that replaces the parameterized neural network $\theta$ with exact closed-form Bayesian posteriors derived directly from the true data generating distribution:
- **Clean Distribution ($t=0$):** An equal mixture of 4 2D Gaussians ($K \in \{0, 1, 2, 3\}$, prior $\pi_k = 0.25$) with mode centers $\mu_0 = (2, 2)$, $\mu_1 = (-2, 2)$, $\mu_2 = (-2, -2)$, $\mu_3 = (2, -2)$ and cluster standard deviation $\sigma = 0.5$. Categorical labels are deterministically tied via parity: $C_0 = \text{parity}(K) = \mathbb{1}[\mu_{k,1}\,\mu_{k,2} < 0] \in \{0, 1\}$, so $C=0$ for same-sign quadrants (I, III) and $C=1$ for opposite-sign quadrants (II, IV). This matches `datasets/dataset_a.py`.
- **Continuous Noise Schedule:** Under continuous Gaussian diffusion at reverse time $t \in [0, 1]$, the marginal distribution conditioned on mode $K=k$ is:
  $$p(X_t \mid K=k) = \mathcal{N}\left(X_t;\, \alpha_t \mu_k,\, \sigma_{\text{eff}}^2(t) I_2\right), \quad \sigma_{\text{eff}}^2(t) = (\alpha_t \sigma)^2 + \sigma_t^2$$
  where $\alpha_t = \cos\left(\frac{\pi}{2} t\right)$ and $\sigma_t = \sin\left(\frac{\pi}{2} t\right)$ satisfy the Variance-Preserving (VP) condition $\alpha_t^2 + \sigma_t^2 = 1$.
- **Discrete Noise Schedule:** Under absorbing state categorical diffusion, the discrete token transitions to an absorbing mask token $[M] = -1$ with survival probability $\beta(t) = 1 - t$:
  $$p(C_t \mid K=k) = \begin{cases} 1 - \beta(t) = t, & \text{if } C_t = [M] \\ \beta(t) \cdot \mathbb{I}[C_t = \text{parity}(k)] = (1 - t) \cdot \mathbb{I}[C_t = \text{parity}(k)], & \text{if } C_t \in \{0, 1\} \end{cases}$$

Using Bayes' rule, the exact posterior probability that a noisy observation $(X_t, C_t)$ belongs to cluster $K=k$ is:
$$w_k(X_t, C_t, t) = p(K = k \mid X_t, C_t) = \frac{\pi_k \cdot p(X_t \mid K = k) \cdot p(C_t \mid K = k)}{\sum_{j=0}^3 \pi_j \cdot p(X_t \mid K = j) \cdot p(C_t \mid K = j)}$$

Because $w_k(X_t, C_t, t)$ is evaluated in closed form without learnable parameters:
- **Zero parameterization error:** Capacity is infinite ($\infty$).
- **Zero optimization error:** No gradient descent noise, warmup issues, or underfitting.
- **Purely algorithmic benchmarking:** Any error observed in generation under an oracle denoiser comes from the reverse transition formulation, not from a network, up to finite-sample Monte Carlo noise. The oracles' per-step transitions are exact, so only Oracle B's factorization error depends on $N$. This establishes the performance bound.

---

### 2.2 The Reverse Discretization Step Budget ($N$) Explained

The parameter $N$ defines the **number of discrete time steps** allocated to the reverse diffusion trajectory:
$$N \in \{1, 2, 4, 8, 16, 32, 64\}$$

1. **Reverse Time Grid:**
   The continuous reverse diffusion process spans from maximum corruption $t = 1.0$ (standard normal noise continuous, fully masked categorical) down to clean data $t = 0.0$. This interval is partitioned into $N$ equal intervals:
   $$t_m = 1.0 - \frac{m}{N}, \quad \text{for } m = 0, 1, \dots, N$$
   The discrete step size is $\Delta t = \frac{1}{N}$. At each step $m$, the sampler updates state $(X_t, C_t)$ at time $t = t_m$ to $(X_s, C_s)$ at time $s = t_{m+1} = t - \Delta t$.

2. **The $N=1$ Regime (Single-Step Macro-Jump):**
   - For $N=1$, step width is $\Delta t = 1.0$. The sampler must project all the way from pure prior noise $(X_1 \sim \mathcal{N}(0, I_2), C_1 = [\text{MASK}])$ to the clean data manifold $(X_0, C_0)$ in a single leap.
   - At $t=1.0$, $C_1$ is masked, providing zero categorical guidance. Under the cosine schedule $\alpha_1 = 0$, so the noisy likelihood $\mathcal{N}(X_1;\, \alpha_1 \mu_k,\, \sigma_{\text{eff}}^2 I_2)$ is identical for all $k$. The component posteriors are therefore exactly uniform for every $X_1$:
     $$w_k(X_1, C_1, 1.0) = [0.25, 0.25, 0.25, 0.25]$$
   - Testing $N=1$ benchmarks whether a generative formulation can resolve multimodal parity correlation in one-shot without iterative symmetry breaking.

3. **The Multi-Step Regime ($N \ge 2$ - Iterative Refinement):**
   - When $N \ge 2$, intermediate reverse steps ($1.0 > t > 0.0$) allow continuous particles $X_t$ to contract toward one of the quadrants before categorical unmasking completes.
   - Even a modest drift away from the origin breaks the 4-way symmetry, causing $w_k(X_t, C_t, t)$ to concentrate progressively on the true mode (in a closed-form check on the forward process, the mean of $\max_k w_k$ is about $0.63$ at $t=0.75$, $0.93$ at $t=0.5$ and $0.98$ at $t=0.4$; it exceeds $0.99$ for most particles only once $t \lesssim 0.4$).
   - As $N$ scales ($1 \to 2 \to 4 \to 8 \to 16 \to 64$), Oracle B's factorization error shrinks (Oracles A and C sample exact per-step transitions and have no truncation error at any $N$), and sampling latency scales roughly linearly: $\text{Latency}(N) \propto N$.

---

### 2.3 Detailed Formulations: Exact Joint, Factorized, and Sequential

We implemented and analyzed three distinct reverse transition formulations in `OracleSamplersDatasetA`:

#### 1. Oracle A: Exact Joint Reverse Sampling (`reverse_step_exact_joint`)
- **Mathematical Principle:** Evaluates the full joint reverse transition $p(X_s, C_s \mid X_t, C_t)$. The continuous coordinate and categorical label are conditionally independent *given the latent mixture component $K$*, but strongly dependent given only $(X_t, C_t)$:
  $$p(X_s, C_s \mid X_t, C_t) = \sum_{k=0}^3 w_k(X_t, C_t, t) \cdot p(X_s \mid X_t, K=k) \cdot p(C_s \mid C_t, K=k)$$
- **Algorithmic Mechanics:**
  1. Compute exact component posteriors: $w_k = p(K=k \mid X_t, C_t, t) \in \mathbb{R}^4$.
  2. Draw a **single shared latent mode** for the particle:
     $$K^* \sim \text{Categorical}(w_0, w_1, w_2, w_3)$$
  3. Condition discrete unmasking on $K^*$:
     - If $C_t \neq [M]$, the token is already unmasked: $C_s = C_t$.
     - If $C_t = [M]$, unmask to a clean label drawn from the categorical conditional ($=\text{parity}(K^*)$ at $\rho=1$) with probability $p_{\text{unmask}} = \frac{\beta(s) - \beta(t)}{1 - \beta(t)}$ (or $p_{\text{unmask}} = 1$ when $s=0.0$); otherwise remain $[M]$.
  4. Condition continuous reverse transition on the **same** $K^*$:
     Sample clean hypothesis $\hat{X}_0$ from the exact Gaussian posterior:
     $$\hat{X}_0 \sim p(X_0 \mid X_t, K=K^*) = \mathcal{N}\left(\mu_{0 \mid t, K^*},\, \sigma_{0 \mid t}^2 I_2\right)$$
     where $\mu_{0 \mid t, k} = \frac{\sigma_t^2 \mu_k + \alpha_t \sigma^2 X_t}{\sigma_{\text{eff}}^2(t)}$ and $\sigma_{0 \mid t}^2 = \frac{\sigma^2 \sigma_t^2}{\sigma_{\text{eff}}^2(t)}$, and bridge to earlier state $X_s \sim q(X_s \mid X_t, \hat{X}_0)$.
- **Theoretical & Empirical Behavior:** Because continuous drift and categorical unmasking are bound to the *identical* latent mode $K^*$, parity consistency is mathematically preserved at every step, while intra-cluster variance $\sigma^2 = 0.25$ is strictly maintained. Oracle A achieves **99.95% Category Agreement (essentially 100%, with 2 boundary crossings out of 4,000 particles) and $\mathcal{W}_{1, \text{coord}} = 0.021$ even at $N=1$** (Joint TV = 0.002, Sliced $\mathcal{W}_1 = 0.022$; single seed, 4,000 particles. Over four sampling seeds the $N=1$ values are $\mathcal{W}_{1,\text{coord}} = 0.042 \pm 0.012$ and Joint TV $= 0.0145 \pm 0.0035$, i.e. at the finite-sample floor). It defines the absolute upper bound of reverse sampling fidelity.

#### 2. Oracle B: Factorized Reverse Sampling (`reverse_step_factorized`)
- **Mathematical Principle:** Reflects standard deep multimodal diffusion architectures (including our `HybridDiffusionMLP`), where separate neural heads predict continuous coordinates $\hat{X}_0$ and discrete unmasking logits $\hat{z}_c$ in parallel. This implicitly assumes that the reverse transition factorizes conditionally:
  $$p(X_s, C_s \mid X_t, C_t) \approx p(X_s \mid X_t, C_t) \cdot p(C_s \mid X_t, C_t)$$
- **Algorithmic Mechanics:**
  1. Compute exact component posteriors: $w_k = p(K=k \mid X_t, C_t, t)$.
  2. Draw **two independent latent modes** from the exact same posterior:
     $$K_{\text{cat}}^* \sim \text{Categorical}(w), \quad K_{\text{cont}}^* \sim \text{Categorical}(w) \quad (\text{independent random draws})$$
  3. Update $C_s$ conditioned on $K_{\text{cat}}^*$; update $X_s$ conditioned on $K_{\text{cont}}^*$ with exact Gaussian posterior variance.
- **Mathematical Derivation of the $N=1$ Collapse:**
  At $N=1$ ($t=1.0$), prior noise produces uniform weights: $w_k = [0.25, 0.25, 0.25, 0.25]$. Because $K_{\text{cat}}^*$ and $K_{\text{cont}}^*$ are drawn independently:
  $$P(\text{parity}(K_{\text{cat}}^*) = \text{parity}(K_{\text{cont}}^*)) = \sum_{c \in \{0, 1\}} P(\text{parity}(K_{\text{cat}}^*) = c) \cdot P(\text{parity}(K_{\text{cont}}^*) = c) = (0.5 \times 0.5) + (0.5 \times 0.5) = 0.50$$
  Consequently, Oracle B suffers **total correlation collapse at $N=1$**: Category Agreement drops to **50.15% (~50.2%)** (pure coin flip) and Joint Contingency TV spikes to **0.498** ($0.500$ is the value for fully decoupled $C$ and $X$), even though each marginal distribution is mathematically near-perfect ($\mathcal{W}_{1, \text{coord}} \approx 0.04$, Categorical TV $\approx 0.001$–$0.012$).
- **The $N \ge 4$ Recovery:**
  When $N \ge 4$, intermediate continuous updates break the 4-way symmetry before categorical unmasking occurs. Once $X_t$ contracts into a quadrant, $w_k$ concentrates on a single mode (above $0.99$ for most particles once $t \lesssim 0.4$), forcing the independent draws to agree ($K_{\text{cat}}^* = K_{\text{cont}}^*$). In the single-seed sweep, agreement reaches **99.1% at $N=4$** and about **100%** at $N \ge 16$ (with **95.1%** at $N=2$); over four sampling seeds it is $98.7\%$, $99.99\%$ and $94.7\%$.

#### 3. Oracle C: Sequential Conditional Reverse Sampling (`reverse_step_sequential_conditional`)
- **Mathematical Principle:** Implements the exact conditional chain rule of probability without parallel product-of-marginals factorization:
  $$p(X_s, C_s \mid X_t, C_t) = p(C_s \mid X_t, C_t) \cdot p(X_s \mid X_t, C_t, C_s)$$
  By sampling the discrete state first and conditioning the continuous update on the newly realized discrete token within the same reverse step, cross-modal dependencies are enforced autoregressively.
- **Mathematical Derivation of the Conditional Transition:**
  The continuous update is obtained by marginalizing over the latent mixture component $K$:
  $$p(X_s \mid X_t, C_t, C_s) = \sum_{k=0}^3 p(X_s \mid X_t, K=k) \cdot p(K=k \mid X_t, C_t, C_s)$$
  By Bayes' theorem, the joint component posterior is:
  $$p(K=k \mid X_t, C_t, C_s) \propto p(K=k) \cdot p(X_t \mid K=k) \cdot p(C_t, C_s \mid K=k)$$
  Because the forward discrete corruption is a Markov chain $K \to C_0 \to C_s \to C_t$ ($0 \le s < t \le 1$), the joint discrete likelihood decomposes as:
  $$p(C_t, C_s \mid C_0) = q(C_t \mid C_s) \cdot q(C_s \mid C_0)$$
  Under absorbing discrete masking, the transition probability $q(C_t \mid C_s)$ depends exclusively on the survival ratio $\beta(t)/\beta(s)$ and the state of $C_s$; it has **zero mathematical dependence on $K$ or $C_0$**. Consequently, $q(C_t \mid C_s)$ factors completely out of the sum over $K$ and cancels identically in the normalization:
  $$\mathbf{p(K=k \mid X_t, C_t, C_s) = \frac{p(K=k) \cdot \mathcal{N}\left(X_t;\, \alpha_t \mu_k,\, \sigma_{\text{eff}}^2(t) I_2\right) \cdot p(C_s \mid K=k, s)}{\sum_{j=0}^3 p(K=j) \cdot \mathcal{N}\left(X_t;\, \alpha_t \mu_j,\, \sigma_{\text{eff}}^2(t) I_2\right) \cdot p(C_s \mid K=j, s)} = p(K=k \mid X_t, C_s)}$$
  > [!IMPORTANT]
  > **Timestep Separation in Hybrid Conditioning:**  
  > In the exact posterior $p(K=k \mid X_t, C_s)$, the continuous Gaussian likelihood $\mathcal{N}(X_t; \alpha_t \mu_k, \sigma_{\text{eff}}^2(t) I_2)$ must be evaluated at continuous time $t$ (using $\alpha_t, \sigma_t$), while the categorical likelihood $p(C_s \mid K=k, s)$ is evaluated at discrete target time $s$ (using $\beta_s$). Evaluating continuous noise at time $s$ would misstate the noise scale of $X_t$, while evaluating categorical noise at time $t$ would fail to condition on the realized state $C_s$.
- **Preservation of Categorical Randomness for General Dependence ($\rho < 1$):**
  When $\rho < 1$, sampling the mixture component $K$ does not deterministically fix the clean label. Clean category sampling strictly follows:
  $$P(C_0 = c \mid K=k) = \rho \mathbf{1}[c = \operatorname{parity}(k)] + \frac{1-\rho}{2}$$
  preserving the remaining $(1-\rho)/2$ categorical entropy.
  - Clean-data check of the dependence settings (the saved Figure 1 values; these are empirical agreements of the data, not Oracle C outputs, and no Oracle C $\rho$-sweep is stored):
    - $\rho = 1.0$: Agreement = **100.0%** (Bayes bound: 99.9937%)
    - $\rho = 0.5$: Agreement = **75.5%** (Bayes bound: 75.0%)
    - $\rho = 0.0$: Agreement = **49.75%** (Bayes bound: 50.0%)
- **Single-Step Exactness ($N=1$):**
  At $N=1$ ($t=1.0 \to s=0.0$), the continuous state $X_1$ is isotropic noise providing uniform likelihood. The discrete state $C_0$ is drawn uniformly from $\{0, 1\}$. Conditioning continuous sampling on $C_s = C_0$ at target time $s=0.0$ immediately prunes incompatible modes, yielding **99.98% Agreement and Joint TV = 0.0065 in a single step ($N=1$)** in the single-seed sweep (**0.013 ± 0.005** over four sampling seeds, at the finite-sample floor).
  - Oracle C is an exact sampler, so this is guaranteed: with $\alpha_1 = 0$, any exact transition from $t=1$ is a direct draw from the data law.
  - Together with Oracle B's collapse, it shows that **exact** product-of-marginals factorization loses the coupling at N=1, while exact coupled transitions do not.
  - It does not establish that learned coupled models succeed at N=1, because their MSE continuous head cannot represent the bimodal $p(X_0 \mid C_0)$ (§5).
- **Numerical Verification of Intermediate Transitions (Oracle A vs. Oracle C):**
  To verify that Oracle C generates the exact joint transition distribution $p(X_s, C_s \mid X_t, C_t)$ rather than merely matching endpoint category frequencies, intermediate reverse transitions $(X_t, C_t) \to (X_s, C_s)$ were compared with Oracle A across intermediate intervals ($t=0.8 \to 0.6$, $t=0.5 \to 0.25$, $t=0.3 \to 0.0$) and all dependence settings (`tests/test_oracle_samplers.py`, 10,000 particles per condition; the test asserts categorical TV $<0.02$, W1 $<0.035$ and joint TV $<0.025$, and its samplers are not seeded). The maxima below come from an earlier run and were not stored; a local rerun with 20,000 particles gave maxima of the same order (0.0045, 0.0126 and 0.0159) with Oracle-A-against-Oracle-A noise floors of 0.0004–0.0074, 0.0067–0.0227 and 0.0006–0.0116: ($\rho \in \{1.0, 0.5, 0.0\}$):
  - Categorical Total Variation between Oracle A and C: $\le 0.0040$ (Monte Carlo noise floor: $\approx 0.0004 - 0.0047$).
  - Continuous Coordinate-wise $\mathcal{W}_{1, \text{coord}}$: $\le 0.0169$ (Monte Carlo noise floor: $\approx 0.0076 - 0.0184$).
  - Joint Contingency Total Variation over $(C_s, \text{quadrant}(X_s))$: $\le 0.0093$ (Monte Carlo noise floor: $\approx 0.0004 - 0.0130$).
  This numerically confirms that Oracle C's sequential transition is identical to the exact joint reverse distribution at all intermediate timesteps within statistical noise tolerances.

---

### 2.4 Quantitative Oracle Sweep Results ($N \in [1, 64]$)
Evaluated on 4,000 generated particles per condition (a single sampling seed) against a fresh 10,000-sample reference draw. Differences of about 0.01 in TV or W1 are within the floor's spread (SD 0.005 for TV, 0.012 for coordinate W1); the four-seed means are in `outputs/dataset_a/learned_vs_oracle_v2/summary.json`:

| Sampler Strategy | Steps ($N$) | Category Agreement | Joint TV Distance | Coordinate $\mathcal{W}_{1, \text{coord}}$ | Sliced $\mathcal{W}_{1, \text{sliced}}$ | Categorical TV | Latency (ms/sample) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Oracle A (Joint)** | 1 | **99.95%** (essentially 100%) | **0.002** | 0.021 | 0.022 | 0.001 | 0.0006 |
| **Oracle A (Joint)** | 2 | **100.0%** (99.98%) | **0.002** | 0.021 | 0.021 | 0.000 | 0.0012 |
| **Oracle A (Joint)** | 4 | **100.0%** | **0.007** | 0.019 | 0.025 | 0.007 | 0.0023 |
| **Oracle A (Joint)** | 8 | **100.0%** | **0.009** | 0.028 | 0.033 | 0.005 | 0.0046 |
| **Oracle A (Joint)** | 16 | **100.0%** | **0.012** | 0.036 | 0.045 | 0.007 | 0.0098 |
| **Oracle A (Joint)** | 32 | **100.0%** (99.98%) | **0.015** | 0.042 | 0.050 | 0.006 | 0.0190 |
| **Oracle A (Joint)** | 64 | **100.0%** | **0.012** | 0.039 | 0.042 | 0.007 | 0.0383 |
| **Oracle B (Factorized)** | 1 | **50.2%** (50.15% collapse) | **0.498** | 0.047 | 0.050 | 0.001 | 0.0005 |
| **Oracle B (Factorized)** | 2 | **95.1%** (lag) | **0.049** | 0.078 | 0.073 | 0.003 | 0.0011 |
| **Oracle B (Factorized)** | 4 | **99.1%** | **0.009** | 0.047 | 0.043 | 0.002 | 0.0028 |
| **Oracle B (Factorized)** | 8 | **99.9%** (99.85%) | **0.007** | 0.026 | 0.027 | 0.006 | 0.0057 |
| **Oracle B (Factorized)** | 16 | **100.0%** | **0.022** | 0.053 | 0.062 | 0.007 | 0.0131 |
| **Oracle B (Factorized)** | 32 | **100.0%** | **0.008** | 0.031 | 0.031 | 0.003 | 0.0276 |
| **Oracle B (Factorized)** | 64 | **100.0%** | **0.011** | 0.040 | 0.047 | 0.004 | 0.0397 |
| **Oracle C (Sequential)** | 1 | **100.0%** (99.98% restored) | **0.007** | 0.031 | 0.032 | 0.001 | 0.0007 |
| **Oracle C (Sequential)** | 2 | **100.0%** | **0.009** | 0.026 | 0.029 | 0.009 | 0.0014 |
| **Oracle C (Sequential)** | 4 | **100.0%** | **0.015** | 0.039 | 0.045 | 0.003 | 0.0029 |
| **Oracle C (Sequential)** | 8 | **100.0%** | **0.008** | 0.026 | 0.027 | 0.001 | 0.0062 |
| **Oracle C (Sequential)** | 16 | **100.0%** | **0.012** | 0.046 | 0.042 | 0.004 | 0.0124 |
| **Oracle C (Sequential)** | 32 | **100.0%** | **0.015** | 0.045 | 0.042 | 0.005 | 0.0252 |
| **Oracle C (Sequential)** | 64 | **100.0%** | **0.009** | 0.026 | 0.031 | 0.009 | 0.0502 |

![Figure 5: Oracle Step Budget Sweep Curves](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig5_oracle_step_budget_sweep.png)
*Figure 5: Scaling curves for Agreement, Joint Contingency TV, and Continuous Wasserstein distance across reverse step budgets $N \in [1, 2, 4, 8, 16, 32, 64]$.*

**Plot-Specific Explanations (Figure 5 Dynamics):**
- **Category-Geometry Agreement (Left Panel):** Oracle A (Joint) and Oracle C (Sequential) remain pinned to the Bayes-optimal ceiling across all step counts ($99.95\%-100.0\%$ for Oracle A and $99.98\%-100.0\%$ for Oracle C). In stark contrast, Oracle B (Factorized) experiences complete dependence collapse to pure chance ($50.15\%$) at $N=1$, before rapidly climbing through $95.1\%$ ($N=2$) and $99.1\%$ ($N=4$) to $100.0\%$ ($N \ge 16$).
- **Joint Contingency TV (Center Panel):** The single-step factorization failure in Oracle B manifests as a sharp spike to $\text{TV}_{\text{joint}} = 0.498$ ($0.500$ is the value for fully decoupled $C$ and $X$), before falling to $0.049$ ($N=2$) and reaching the finite-sample floor ($0.013 \pm 0.005$) by about $N=8$ (single-seed values for $N \ge 4$ are $0.007$–$0.022$). Oracle A and Oracle C remain at baseline noise ($0.002-0.015$) throughout.
- **Continuous Marginal Wasserstein $\mathcal{W}_{1, \text{coord}}$ (Right Panel):** All three analytical oracles track the empirical reference noise floor across all budgets ($0.019-0.053$ in every cell except Oracle B at $N=2$, which is $0.078$, about twice the floor), visually demonstrating that Oracle B's single-step failure is mainly a cross-modal dependence collapse rather than a marginal coordinate error.

![Figure 6: Mode Coverage & Runtime Latency](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig6_oracle_mode_coverage_and_runtime.png)
*Figure 6: Sampling latency per particle scaling linearly with step budget in PyTorch tensor execution (left) and 4-mode quadrant coverage balance at $N=16$ (right).*

**Plot-Specific Explanations (Figure 6 Dynamics):**
- **Inference Latency (Left Panel):** Vectorized PyTorch execution achieves sub-millisecond per-sample inference, scaling roughly linearly with $N$ in a single timed run (Oracle B: $0.0005\text{ ms/sample}$ at $N=1$ to $0.040$ at $N=64$; Oracle C: $0.0007$ to $0.050$).
- **Mode Coverage & Occupancy (Right Panel):** All four quadrant modes ($Q_1$ to $Q_4$) are occupied about equally (0.22–0.25 per mode in the sweep; the four frequencies sum to about 0.94 because occupancy counts points within radius 1.2) across all reverse strategies with $100\%$ mode coverage ($4/4$ modes), confirming complete absence of mode dropping even under $N=1$ factorized collapse.

---

## 3. Phase 3 & 4: Neural Model Training & Diagnostics

### Neural Network Architecture (`HybridDiffusionMLP`)

The neural denoiser is implemented in `hybrid_mlp.py` as `HybridDiffusionMLP` ($1{,}257{,}476$ total parameters). The architecture processes continuous coordinates $X_t \in \mathbb{R}^2$, corrupted categorical state $C_t \in \{0, 1, [M] = -1\}$, continuous diffusion time $t_{\text{cont}} \in [0, 1]$, categorical diffusion time $t_{\text{cat}} \in [0, 1]$, and an observation conditioning mask $M_{\text{cond}} \in \{0, 1\}^2$ through a shared residual trunk before branching into parallel prediction heads.

#### Architectural Highlights & Specifications
- **Total Parameters:** 1,257,476 parameters.
- **Shared Backbone:** 4 Residual Blocks, hidden dimension 256, time embedding dimension 128 (sinusoidal).
- **Dual Modality Time Embedding:** Independent sinusoidal embeddings for continuous time $t_{\text{cont}}$ and categorical time $t_{\text{cat}}$, concatenated into a 256D feature and processed by a 2-layer MLP. This enables support for **asymmetric diffusion schedules**; in our primary benchmark, continuous and discrete noise are synchronized ($t_{\text{cont}} = t_{\text{cat}} = t$).
- **Categorical Input Embedding:** Corrupted tokens $C_t \in \{0, 1, [M] = -1\}$ are remapped to indices $\{0, 1, 2\}$ and projected via a learnable 3-token embedding table `nn.Embedding(3, 256)`.
- **Dual Prediction Heads:**
  - Continuous Head: 2-layer MLP with SiLU activation predicting clean coordinate $\hat{X}_0 \in \mathbb{R}^2$.
  - Categorical Head: 2-layer MLP with SiLU activation predicting logits $\hat{z}_c \in \mathbb{R}^2$ over clean categories $\{0, 1\}$.

#### 1. Architectural Computation Graph & Data Flow

```mermaid
graph TD
    subgraph Inputs["Input Representations"]
        InX["Continuous: X_t [B, 2]"]
        InC["Categorical: C_t [B] in {-1, 0, 1}"]
        InTcont["Continuous Time: t_cont [B]"]
        InTcat["Categorical Time: t_cat [B]"]
        InMask["Conditioning Mask: M_cond [B, 2]"]
    end

    subgraph TimeEmbedding["Dual-Modality Time Encoding (131,584 params)"]
        InTcont --> SinTcont["Sinusoidal Embedding [B, 128]"]
        InTcat --> SinTcat["Sinusoidal Embedding [B, 128]"]
        SinTcont --> CatTime["Concat [B, 256]"]
        SinTcat --> CatTime
        CatTime --> TimeFC1["Linear(256 -> 256)"]
        TimeFC1 --> TimeSiLU["SiLU"]
        TimeSiLU --> TimeFC2["Linear(256 -> 256)"]
        TimeFC2 --> TimeEmb["Conditioning Vector time_emb [B, 256]"]
    end

    subgraph InputProjections["Input Projections & Fusion (199,168 params)"]
        InX --> ContProj["cont_proj: Linear(2 -> 256) [B, 256]"]
        InC --> Remap["Remap: {-1, 0, 1} -> {2, 0, 1}"]
        Remap --> CatEmbed["cat_embedding: Embedding(3, 256) [B, 256]"]
        InMask --> CondProj["cond_proj: Linear(2 -> 256) [B, 256]"]
        ContProj --> FusionCat["Concat [B, 768]"]
        CatEmbed --> FusionCat
        CondProj --> FusionCat
        FusionCat --> FusionFC["input_fusion: Linear(768 -> 256)"]
        FusionFC --> TrunkIn["Trunk Input h_0 [B, 256]"]
    end

    subgraph Backbone["Shared Residual Backbone (4 Blocks, 793,600 params)"]
        TrunkIn --> Block1["ResidualBlock 1 [B, 256]"]
        TimeEmb -.->|"time conditioning"| Block1
        Block1 --> Block2["ResidualBlock 2 [B, 256]"]
        TimeEmb -.->|"time conditioning"| Block2
        Block2 --> Block3["ResidualBlock 3 [B, 256]"]
        TimeEmb -.->|"time conditioning"| Block3
        Block3 --> Block4["ResidualBlock 4 [B, 256]"]
        TimeEmb -.->|"time conditioning"| Block4
        Block4 --> FinalLN["final_norm: LayerNorm(256) (512 params)"]
    end

    subgraph Heads["Dual Prediction Heads (132,612 params)"]
        FinalLN --> HeadContFC1["Linear(256 -> 256)"]
        HeadContFC1 --> HeadContSiLU["SiLU"]
        HeadContSiLU --> HeadContFC2["Linear(256 -> 2)"]
        HeadContFC2 --> OutX0["pred_x0: Clean Continuous Coordinate [B, 2]"]

        FinalLN --> HeadCatFC1["Linear(256 -> 256)"]
        HeadCatFC1 --> HeadCatSiLU["SiLU"]
        HeadCatSiLU --> HeadCatFC2["Linear(256 -> 2)"]
        HeadCatFC2 --> OutC0["logits_c0: Clean Categorical Logits [B, 2]"]
    end
```

> End of part 3 of 6. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-4-of-6.md
