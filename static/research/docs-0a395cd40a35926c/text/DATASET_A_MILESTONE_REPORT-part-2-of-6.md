> Plain text version of "Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds", part 2 of 6. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-3-of-6.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_A_MILESTONE_REPORT.html)

#### Detailed First-Principles Derivations of the Analytical Invariants

##### 1. Proof of Continuous and Categorical Marginal Invariance (Invariant 1; `dataset_a.py`)
- **Continuous Marginal $p(X)$:**
  The four modes $K \in \{0, 1, 2, 3\}$ have equal component priors $\pi_k = \frac{1}{4}$. Given $K=k$, the continuous distribution is Gaussian $X \sim \mathcal{N}(\mu_k, \sigma^2 I_2)$. By total probability:
  $$p(X) = \sum_{k=0}^3 P(K=k) \cdot p(X \mid K=k) = \frac{1}{4} \sum_{k=0}^3 \mathcal{N}\left(X;\, \mu_k,\, \sigma^2 I_2\right)$$
  Because neither $\pi_k = \frac{1}{4}$ nor the Gaussian density $\mathcal{N}(X; \mu_k, \sigma^2 I_2)$ contains $\rho$, the continuous marginal density $p(X)$ is **strictly invariant** to the coupling parameter $\rho$.
- **Categorical Marginal $p(C)$:**
  The four modes have latent parities: $\text{parity}(0) = 0$ (Quad I), $\text{parity}(1) = 1$ (Quad II), $\text{parity}(2) = 0$ (Quad III), and $\text{parity}(3) = 1$ (Quad IV).
  Conditioned on mode $k$, category probability is:
  $$P(C = c \mid K=k) = \rho \cdot \mathbb{I}[c = \text{parity}(k)] + \frac{1 - \rho}{2}$$
  Marginalizing across all four modes for category $c = 0$:
  $$P(C = 0) = \sum_{k=0}^3 P(K=k) \cdot P(C = 0 \mid K=k)$$
  $$= \frac{1}{4} \left[ P(C=0 \mid K=0) + P(C=0 \mid K=1) + P(C=0 \mid K=2) + P(C=0 \mid K=3) \right]$$
  $$= \frac{1}{4} \left[ \left(\rho + \frac{1-\rho}{2}\right) + \left(0 + \frac{1-\rho}{2}\right) + \left(\rho + \frac{1-\rho}{2}\right) + \left(0 + \frac{1-\rho}{2}\right) \right]$$
  $$= \frac{1}{4} \left[ 2\rho + 4\left(\frac{1-\rho}{2}\right) \right] = \frac{1}{4} \left[ 2\rho + 2(1-\rho) \right] = \frac{1}{4} [2\rho + 2 - 2\rho] = \frac{2}{4} = \mathbf{0.50}$$
  By identical symmetry, $P(C = 1) = 0.50$.
  Hence, the categorical marginal $p(C) = [0.5, 0.5]$ is **strictly invariant** for all $\rho \in [0, 1]$.
- **Scientific Significance:** A generative model cannot infer or preserve continuous-discrete correlation by matching marginal distributions alone; joint cross-modality dependence must be captured explicitly.

##### 2. First-Principles Derivation of Closed-Form Bayes-Optimal Agreement & Boundary Crossing Poisson Law (Invariant 2; `dataset_a.py`)
We seek the exact probability $\mathbb{P}(C = \text{parity}(X))$ under the joint data generating distribution.
- **Step 1 (Coordinate Sign Retention Probability):**
  Let mode signs be $S = (S_1, S_2) \in \{-1, +1\}^2$. Clean coordinates are generated via $X_d = a S_d + \sigma \epsilon_d$, where $\epsilon_d \sim \mathcal{N}(0, 1)$ independently for $d \in \{1, 2\}$.
  A coordinate $X_d$ preserves its mode sign $S_d$ if and only if $S_d X_d > 0$:
  $$S_d X_d = a S_d^2 + \sigma (S_d \epsilon_d) = a + \sigma Z_d > 0 \iff Z_d > -\frac{a}{\sigma}$$
  where $Z_d = S_d \epsilon_d \sim \mathcal{N}(0, 1)$ by symmetry of standard normal noise.
  The probability $p_{\text{sign}}$ of sign preservation is given by the standard Gaussian cumulative distribution function $\Phi$:
  $$p_{\text{sign}} = \mathbb{P}\left(Z_d > -\frac{a}{\sigma}\right) = \Phi\left(\frac{a}{\sigma}\right) = \frac{1 + \operatorname{erf}\left(\frac{a}{\sigma \sqrt{2}}\right)}{2}$$
  The probability of a sign flip across zero is:
  $$q_{\text{sign}} = 1 - p_{\text{sign}} = \Phi\left(-\frac{a}{\sigma}\right) = \frac{1 - \operatorname{erf}\left(\frac{a}{\sigma \sqrt{2}}\right)}{2}$$
- **Step 2 (Continuous Coordinate Parity Agreement with Latent Mode):**
  Continuous coordinate parity is defined as $\text{parity}(X) = 0$ if $\operatorname{sign}(X_1)\operatorname{sign}(X_2) = +1$, and $1$ if $\operatorname{sign}(X_1)\operatorname{sign}(X_2) = -1$.
  Continuous coordinate parity matches the latent mode parity $\text{parity}(K)$ in two mutually exclusive cases:
  1. Both coordinates retain their latent signs (zero sign flips): probability $p_{\text{sign}}^2$.
  2. Both coordinates flip their latent signs (two sign flips, $(-1) \times (-1) = +1$): probability $q_{\text{sign}}^2$.
  Because $\epsilon_1 \perp \epsilon_2$, the probability of matching latent parity is:
  $$\mathbb{P}(\text{parity}(X) = \text{parity}(K)) = p_{\text{sign}}^2 + q_{\text{sign}}^2$$
  Let $\xi = \operatorname{erf}\left(\frac{a}{\sigma \sqrt{2}}\right)$. Expanding:
  $$p_{\text{sign}}^2 + q_{\text{sign}}^2 = \left(\frac{1+\xi}{2}\right)^2 + \left(\frac{1-\xi}{2}\right)^2 = \frac{(1 + 2\xi + \xi^2) + (1 - 2\xi + \xi^2)}{4} = \frac{2 + 2\xi^2}{4} = \frac{1 + \xi^2}{2}$$
  $$\mathbb{P}(\text{parity}(X) = \text{parity}(K)) = \frac{1 + \operatorname{erf}\left(\frac{a}{\sigma \sqrt{2}}\right)^2}{2}$$
- **Step 3 (Incorporating Correlation Parameter $\rho$):**
  The categorical label $C$ is assigned via:
  - $C = \text{parity}(K)$ with probability $\rho$.
  - $C \sim \text{Uniform}(\{0, 1\})$ with probability $1 - \rho$.
  By the law of total probability:
  $$\mathbb{P}(C = \text{parity}(X)) = \rho \cdot \mathbb{P}(\text{parity}(X) = \text{parity}(K)) + (1 - \rho) \cdot \mathbb{P}(\text{Uniform}(\{0, 1\}) = \text{parity}(X))$$
  Because an independent fair coin toss matches any binary variable with probability exactly $\frac{1}{2}$:
  $$\mathbb{P}(C = \text{parity}(X)) = \rho \left(\frac{1 + \xi^2}{2}\right) + (1 - \rho) \left(\frac{1}{2}\right) = \frac{\rho + \rho \xi^2 + 1 - \rho}{2} = \mathbf{\frac{1 + \rho \cdot \operatorname{erf}\left(\frac{a}{\sigma \sqrt{2}}\right)^2}{2}}$$
- **Step 4 (Parity Flips & Finite-Sample Poisson Law):**
  A particle flips observed parity if and only if an odd number of coordinate signs flip (exactly one coordinate crosses zero):
  $$p_{\text{flip}} = 2 \cdot p_{\text{sign}} \cdot q_{\text{sign}} = 2 \left(\frac{1+\xi}{2}\right) \left(\frac{1-\xi}{2}\right) = \frac{1 - \xi^2}{2} = 2 \Phi\left(-\frac{a}{\sigma}\right)\left(1 - \Phi\left(-\frac{a}{\sigma}\right)\right)$$
  For our benchmark ($a=2.0, \sigma=0.5 \implies a/\sigma = 4.0$):
  $$\Phi(-4.0) \approx 3.1671 \times 10^{-5} \implies p_{\text{flip}} = 2 \times (3.1671 \times 10^{-5}) \times (1 - 3.1671 \times 10^{-5}) \approx 6.334 \times 10^{-5}$$
  In a finite batch of $N_{\text{eval}} = 4{,}000$ particles, the count of parity-flipped particles $M \sim \operatorname{Binomial}(N_{\text{eval}}, p_{\text{flip}})$ is accurately modeled by a Poisson distribution with parameter:
  $$\lambda = N_{\text{eval}} \cdot p_{\text{flip}} = 4000 \times 6.334 \times 10^{-5} \approx 0.25336$$
  The probability of observing exactly $k=0$ boundary crossings (yielding empirical $100.0\%$ agreement) is:
  $$P(M = 0) = e^{-\lambda} = e^{-0.25336} \approx \mathbf{0.7762 \quad (77.6\%)}$$
  In approximately $78\%$ of independent evaluation batches containing 4,000 samples, zero particles cross a coordinate boundary. An empirical agreement of exactly 100.0% is therefore the most likely outcome for exact data, and is consistent with the theoretical $99.9937\%$ asymptotic Bayes ceiling.

##### 3. First-Principles Derivation of the Noisy Mixture Posterior (Invariant 3; `joint_corruption.py`)

To eliminate ambiguity, each step of the posterior distribution $w_k(X_t, C_t, t) = p(K=k \mid X_t, C_t, t)$ is derived here from first principles:

```
Generative Forward Chain:
  Mode K ~ Uniform({0, 1, 2, 3})
       │
       ├─────────────────────────┐
       ▼                         ▼
  Clean Coord X_0          Clean Category C_0
  (Gaussian around μ_k)     (Parity with prob ρ)
       │                         │
       ▼                         ▼
  Continuous Diffusion      Discrete Diffusion
  X_t = α_t X_0 + σ_t ε_t   C_t ~ Absorbing Mask
       │                         │
       └────────────┬────────────┘
                    ▼
          Noisy Pair (X_t, C_t)
                    │
            [ Bayes' Rule ]
                    ▼
          Posterior w_k(X_t, C_t, t)
```

- **a. Conditional Independence Given Mode $K$:**  
  The forward diffusion process corrupts continuous coordinates via Gaussian noise additions and discrete categories via absorbing mask transitions independently. Given the latent mixture mode $K=k$, the continuous clean variable $X_0 \mid K$ and categorical clean variable $C_0 \mid K$ are independently generated, and their respective corruption trajectories are independent:
  $$p(X_t, C_t \mid K=k) = p(X_t \mid K=k) \cdot p(C_t \mid K=k)$$
- **b. Derivation of Continuous Likelihood $p(X_t \mid K=k)$:**  
  Conditioned on mode $K=k$, clean coordinates are $X_0 = \mu_k + \sigma \epsilon_0$, with $\epsilon_0 \sim \mathcal{N}(0, I_2)$ representing within-cluster Gaussian dispersion.
  Continuous forward VP diffusion applies scale factor $\alpha_t = \cos\left(\frac{\pi}{2} t\right)$ and injects independent diffusion noise $\epsilon_t \sim \mathcal{N}(0, I_2)$ scaled by $\sigma_t = \sin\left(\frac{\pi}{2} t\right)$:
  $$X_t = \alpha_t X_0 + \sigma_t \epsilon_t = \alpha_t (\mu_k + \sigma \epsilon_0) + \sigma_t \epsilon_t = \alpha_t \mu_k + (\alpha_t \sigma) \epsilon_0 + \sigma_t \epsilon_t$$
  - Expectation: $\mathbb{E}[X_t \mid K=k] = \alpha_t \mu_k + (\alpha_t \sigma) \mathbb{E}[\epsilon_0] + \sigma_t \mathbb{E}[\epsilon_t] = \alpha_t \mu_k$.
  - Covariance: Because $\epsilon_0 \perp \epsilon_t$, cross-covariance vanishes:
    $$\operatorname{Cov}(X_t \mid K=k) = (\alpha_t \sigma)^2 \operatorname{Cov}(\epsilon_0) + \sigma_t^2 \operatorname{Cov}(\epsilon_t) = \left[(\alpha_t \sigma)^2 + \sigma_t^2\right] I_2$$
  - Defining effective variance $\sigma_{\text{eff}}^2(t) = (\alpha_t \sigma)^2 + \sigma_t^2$, the continuous likelihood is in exact closed form:
    $$\mathbf{p(X_t \mid K=k) = \mathcal{N}\left(X_t;\, \alpha_t \mu_k,\, \sigma_{\text{eff}}^2(t) I_2\right)}$$
- **c. Derivation of Clean Categorical Coupling $P(C_0 = c \mid K=k)$:**  
  Conditioned on latent mode $K=k$, the clean categorical label $C_0 \in \{0, 1\}$ follows parity with probability $\rho$, and uniform random chance with probability $1 - \rho$. Applying the law of total probability for clean class $c \in \{0, 1\}$:
  $$P(C_0 = c \mid K=k) = \rho \cdot \mathbb{I}[c = \text{parity}(k)] + (1 - \rho) \cdot \frac{1}{2} = \mathbf{\rho \cdot \mathbb{I}[c = \text{parity}(k)] + \frac{1 - \rho}{2}}$$
  - When $c = \text{parity}(k)$, $P = \rho + \frac{1-\rho}{2} = \frac{1+\rho}{2}$ (for $\rho=1.0$, $P = 1.0$).
  - When $c \neq \text{parity}(k)$, $P = 0 + \frac{1-\rho}{2} = \frac{1-\rho}{2}$ (for $\rho=1.0$, $P = 0.0$).
  - Total probability: $\frac{1+\rho}{2} + \frac{1-\rho}{2} = 1.0$.
- **d. Derivation of Noisy Categorical Likelihood $p(C_t \mid K=k)$:**  
  Under D3PM absorbing masking, clean token $C_0$ survives with probability $\beta(t) = 1 - t$, or transitions into absorbing mask state $[M] = -1$ with probability $1 - \beta(t)$. Clean tokens never cross-transition to the opposite clean state ($0 \not\to 1$ and $1 \not\to 0$).
  Marginalizing over clean category $C_0 \in \{0, 1\}$:
  $$p(C_t \mid K=k) = \sum_{c \in \{0, 1\}} q(C_t \mid C_0 = c) \cdot P(C_0 = c \mid K=k)$$
  Evaluating by observed state $C_t$:
  - *Case 1: Masked Token ($C_t = [M]$):*  
    For both $c=0$ and $c=1$, the transition to mask is $q(C_t=[M] \mid C_0=c) = 1 - \beta(t)$:
    $$p(C_t = [M] \mid K=k) = (1 - \beta(t)) \sum_{c \in \{0, 1\}} P(C_0 = c \mid K=k) = \mathbf{1 - \beta(t)}$$
    Because every cluster transitions to mask at the identical rate $1 - \beta(t)$, observing $[M]$ provides zero likelihood separation between clusters ($p(C_t \mid K=k)$ is uniform across all $k$).
  - *Case 2: Unmasked Token ($C_t \in \{0, 1\}$):*  
    The token survived ($q(C_t \mid C_0=c) = \beta(t)$ only when $c = C_t$, and $0$ otherwise). The sum collapses to a single term:
    $$p(C_t \mid K=k) = \mathbf{\beta(t) \cdot P(C_0 = C_t \mid K=k)}$$
  Combining both cases:
  $$\mathbf{p(C_t \mid K=k) = \begin{cases} 1 - \beta(t), & \text{if } C_t = [M] \\ \beta(t) \cdot P(C_0 = C_t \mid K=k), & \text{if } C_t \in \{0, 1\} \end{cases}}$$
- **e. Exact Posterior Computation via Bayes' Rule:**  
  Given noisy pair $(X_t, C_t)$ at timestep $t$, Bayes' theorem computes the posterior probability of mode $K=k$:
  $$p(K=k \mid X_t, C_t, t) = \frac{\pi_k \cdot p(X_t, C_t \mid K=k)}{p(X_t, C_t)} = \frac{\pi_k \cdot p(X_t \mid K=k) \cdot p(C_t \mid K=k)}{\sum_{j=0}^3 \pi_j \cdot p(X_t \mid K=j) \cdot p(C_t \mid K=j)}$$
  where prior mode weights are equal: $\pi_k = \frac{1}{4}$ for all $k \in \{0, 1, 2, 3\}$.
- **f. Trajectory Endpoint Behavior:**  
  - *At $t=1.0$ (Prior Limit):*  
    $\alpha_1 = 0, \sigma_1 = 1 \implies \sigma_{\text{eff}}^2(1) = 1.0$. The continuous likelihood $p(X_1 \mid K=k) = \mathcal{N}(X_1; 0, I_2)$ is identical across all four modes. Categorical state is fully masked ($C_1 = [M]$), yielding identical likelihood $1 - \beta(1) = 1.0$. Consequently:
    $$w_k(X_1, C_1, 1.0) = \left[\frac{1}{4}, \frac{1}{4}, \frac{1}{4}, \frac{1}{4}\right] \quad \text{for all particles}$$
  - *At $t=0.0$ (Clean Data Limit):*  
    $\alpha_0 = 1, \sigma_0 = 0 \implies \sigma_{\text{eff}}^2(0) = \sigma^2 = 0.25$. All tokens are unmasked ($\beta(0) = 1$). Continuous Gaussian densities sharply isolate the nearest cluster center $\mu_k$, and realized categorical label $C_0$ prunes off-parity quadrants, yielding $w_{k^*} \to 1.0$ on the generating cluster.


![Figure 1: Clean Distribution & Rho Sweep](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig1_clean_distribution_rho_sweep.png)
*Figure 1: Clean Dataset A distribution across dependence parameter $\rho \in [0.0, 0.5, 1.0]$. The 4 quadrant Gaussian modes remain invariant while the discrete-continuous coupling sweeps from independent ($\rho=0.0$) to deterministic parity ($\rho=1.0$).*

![Figure 2: Contingency Tables & Marginal Invariance](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig2_contingency_and_marginal_invariance.png)
*Figure 2: Empirical quadrant contingency tables and histograms confirming continuous marginal invariance under $\rho$ variation (the Kolmogorov-Smirnov values are in `RESEARCH_LOG.md`, not in the figure).*

![Figure 3: Exact Posterior & Continuous Conditioning](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig3_oracle_posterior_and_continuous_conditioning.png)
*Figure 3: Exact analytical posterior probability $p(C=0 \mid X)$ across the continuous plane and category-conditioned draws $X \sim p(X \mid C=c)$.*

![Figure 4: Forward Diffusion Corruption Process](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig4_forward_diffusion_corruption.png)
*Figure 4: Forward VP cosine corruption for continuous coordinates and discrete absorbing masking into $[M]$ across diffusion timesteps $t \in [0.0, 1.0]$.*

**Plot-Specific Explanations (Figures 1–4 Structural & Diffusion Diagnostics):**
- **Figure 1 (Clean Distribution Across $\rho$ Sweep):**
  - **Left Panel ($\rho = 0.0$ - Independent):** Samples from Category 0 (red) and Category 1 (blue) are uniformly and randomly scattered across all four quadrants (roughly $50\% / 50\%$ in each quadrant; $47.8\%$–$52.2\%$ in the saved sample), yielding an empirical agreement rate of $49.75\%$ (matching the $50.0\%$ theoretical Bayes floor).
  - **Middle Panel ($\rho = 0.5$ - Intermediate Coupling):** Partial correlation where samples partially align with coordinate parity ($75.50\%$ empirical agreement vs. $74.997\%$ theoretical), while retaining residual cross-quadrant leakage.
  - **Right Panel ($\rho = 1.0$ - Deterministic Parity):** Deterministic parity coupling where Category 0 (red) is strictly confined to Quadrants 1 and 3 ($X_1 X_2 > 0$), and Category 1 (blue) is confined to Quadrants 2 and 4 ($X_1 X_2 < 0$), achieving $100.0\%$ empirical agreement (consistent with the $99.9937\%$ Bayes ceiling).
- **Figure 2 (Contingency Tables & Marginal Invariance):**
  - **Left & Middle Panels (Contingency Heatmaps):** At $\rho = 1.0$, the empirical $2 \times 4$ contingency table shows perfect anti-diagonal block structure with mass concentrated in valid quadrants ($[0.256, 0.0, 0.242, 0.0]$ for $C=0$; $[0.0, 0.257, 0.0, 0.245]$ for $C=1$). At $\rho = 0.0$, probability mass disperses uniformly across all 8 entries ($\approx 0.125$ per cell).
  - **Right Panel (Marginal Invariance $p(X_1)$):** Coordinate histograms of $X_1$ across $\rho \in \{0.0, 0.5, 1.0\}$ perfectly overlap as identical symmetric bimodal Gaussians centered at $\pm 2.0$ with $\sigma = 0.5$, confirming that $\rho$ modulates purely cross-modal dependence without altering coordinate marginal distributions (Kolmogorov-Smirnov $p = 0.64$ for $X_1$ and $0.78$ for $X_2$, $\rho = 0$ against $\rho = 1$, as logged in `RESEARCH_LOG.md`; the figure itself shows histograms only, and no KS value is stored for $\rho = 0.5$).
- **Figure 3 (Exact Posterior & Continuous Conditioning):**
  - **Left Panel (Exact Posterior Field $p(C=0 \mid X)$):** 2D contour field across the continuous plane shows sharp diagonal saddle geometry with decision boundaries exactly at $X_1 = 0$ and $X_2 = 0$. In Quadrants 1 and 3, $p(C=0 \mid X) \to 1.0$ (crimson); in Quadrants 2 and 4, $p(C=0 \mid X) \to 0.0$ (navy).
  - **Middle Panel ($X \sim p(X \mid C=0)$):** Conditioning on $C=0$ activates exclusively the positive parity modes in Quadrants 1 and 3, leaving Quadrants 2 and 4 completely devoid of sample mass.
  - **Right Panel ($X \sim p(X \mid C=1)$):** Conditioning on $C=1$ activates exclusively the negative parity modes in Quadrants 2 and 4, demonstrating exact analytical conditional sampling.
- **Figure 4 (Forward Diffusion Corruption $t = 0.0 \to 1.0$):**
  - **$t = 0.00$ (Clean Data):** Four distinct Gaussian modes with clear parity color coding (red $C=0$, blue $C=1$) and zero masked tokens.
  - **$t = 0.30$ (Mild Corruption):** Continuous coordinates expand with effective variance $\sigma_{\text{eff}}^2(t) = (\alpha_t \sigma)^2 + \sigma_t^2$; discrete tokens probabilistically transition into the absorbing mask token $[M]$ (gray markers).
  - **$t = 0.70$ (Severe Corruption):** Continuous coordinates overlap across decision boundaries; the majority of categorical tokens are absorbed into $[M]$ (gray).
  - **$t = 1.00$ (Prior Limit):** Continuous coordinates form a single isotropic standard Gaussian $\mathcal{N}(0, I_2)$; $100\%$ of categorical tokens are in the absorbing mask state $[M]$ (all points gray), completely erasing all geometric and parity information.

### Benchmark Evaluation Metrics: Mathematical Formulations, Bounds, and Interpretations

To rigorously evaluate continuous marginal fidelity, discrete marginal balance, cross-modality joint dependence, and mode coverage, the benchmark implements five primary quantitative metrics in `evaluation/metrics.py`:

#### 1. Category-Geometry Agreement ($\text{Agr}$, `compute_category_geometry_agreement`)
Measures whether the discrete category matches the geometric parity of the continuous coordinates:
$$\text{Agr} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\left(C^{(i)} = \text{parity}(X^{(i)})\right), \quad \text{parity}(X) = \begin{cases} 0 & \text{if } X_1 X_2 \ge 0 \quad (\text{Quadrants I, III}) \\ 1 & \text{if } X_1 X_2 < 0 \quad (\text{Quadrants II, IV}) \end{cases}$$
- **Role:** Primary joint fidelity metric. Captures whether the model preserves discrete-continuous coupling.
- **Bounding Baselines:**
  - *Pure Chance (Factorization Collapse):* **50.0%** (when discrete and continuous draws are uncoupled).
  - *Theoretical Bayes Ceiling:* **99.9937%** (for $a=2.0, \sigma=0.5, \rho=1.0$).
  - *Neural model, raw weights ($N \ge 16$, 12 runs):* **99.96%** at $N=16$ and **99.99%** at $N=64$. The training-time EMA validation value is $99.92\% \pm 0.03\%$, 0.07 points below the ceiling.

#### 2. Joint Contingency Total Variation ($\text{TV}_{\text{joint}}$, `compute_joint_contingency_tv`)
Measures the $L_1$ total variation distance between the empirical 2D joint contingency table and the reference ground truth:
$$\text{TV}_{\text{joint}} = \frac{1}{2} \sum_{c \in \{0, 1\}} \sum_{q=1}^4 \left| T_{\text{gen}}(c, q) - T_{\text{ref}}(c, q) \right|$$
where $T(c, q) = \frac{1}{N} \sum_{i=1}^N \mathbb{I}(C^{(i)} = c \text{ and } X^{(i)} \in \text{Quadrant } q)$ is the normalized $2 \times 4$ contingency table.
- **Role:** Joint distribution fidelity across all 8 possible category-quadrant combinations.
- **Bounding Baselines:**
  - *Total Joint Collapse ($N=1$ Factorized):* **0.498** ($0.4985$, mass spills equally into invalid off-parity quadrants; $0.500$ is the value for fully decoupled $C$ and $X$).
  - *Finite-sample floor* (300 simulated exact-vs-exact replicates; `outputs/dataset_a/metric_floors.json`):
    - **$0.0133 \pm 0.0054$** at 4,000 generated vs the fixed 10,000-row reference (Phase 4).
    - **$0.0247 \pm 0.0086$** at 2,000 vs 2,000 (training-time validation).
    - The best of 10 validation evaluations of exact data is $0.0124 \pm 0.0035$.
  - *Exact oracles at N=64 (4 sampling seeds; the three training-seed folders contain identical oracle runs):* Oracle A $0.0065$, Oracle B $0.0137$, Oracle C $0.0125$ (means).
  - *Neural model (Phase 4, raw weights, 12 runs):* **$0.0143 \pm 0.0031$** at $N=16$ and **$0.0140 \pm 0.0061$** at $N=64$, within the floor.
  - *Interpretation:* oracle and neural $N \ge 16$ values lie within the finite-sample floor, so they cannot be ranked against each other. The training-time "best" TV ($0.0088 \pm 0.0019$) is a minimum over 10 checkpoint evaluations and is biased downward.

#### 3. Continuous Wasserstein Metrics: Mean Coordinate-wise ($\mathcal{W}_{1, \text{coord}}$, `compute_marginal_wasserstein`) and 2D Sliced ($\mathcal{W}_{1, \text{sliced}}$, `compute_sliced_wasserstein`)
To evaluate continuous distribution geometry, the benchmark computes two complementary transport metrics:
- **Mean Coordinate-wise Wasserstein-1 ($\mathcal{W}_{1, \text{coord}}$):** Measures the average 1D Earth Mover's distance across independent coordinate projections:
  $$\mathcal{W}_{1, \text{coord}}(p_X, q_X) = \frac{1}{D} \sum_{d=1}^D \int_{-\infty}^\infty \left| F_{X_d}(x) - G_{X_d}(x) \right| dx$$
- **2D Sliced Wasserstein-1 ($\mathcal{W}_{1, \text{sliced}}$):** Evaluates full joint multi-dimensional geometry by projecting onto $L = 50$ random unit direction vectors $\theta \in \mathbb{S}^1$:
  $$\mathcal{W}_{1, \text{sliced}}(p_X, q_X) \approx \frac{1}{L} \sum_{l=1}^L \mathcal{W}_1\left(\theta_l^\top X_{\text{gen}},\, \theta_l^\top X_{\text{ref}}\right)$$
- **Role:** Evaluates continuous coordinate mode locations, density profiles, and intra-cluster Gaussian variance ($\sigma = 0.5$).
- **Bounding Baselines:**
  - *Finite-sample floor* (300 simulated replicates, 4,000 vs the fixed 10,000-row reference): coordinate **$0.0345 \pm 0.0118$**, sliced **$0.0392 \pm 0.0107$**.
  - *Exact Analytical Oracles at N=64 (4 sampling seeds):* sliced W1 $0.030$ (A), $0.041$ (B), $0.039$ (C), consistent with the floor.
  - *Neural model (Phase 4, raw weights, 12 runs):* coordinate W1 **$0.0854 \pm 0.0069$** at $N=16$ and **$0.0591 \pm 0.0068$** at $N=64$. Sliced W1 is **$0.0789 \pm 0.0050$** and **$0.0547 \pm 0.0057$**.
  - *Interpretation:* at N=64 the neural model sits about 1.4× (sliced) to 1.7× (coordinate) above the floor mean, roughly 1.5–2 floor SDs; at N=16 it is about 2.0× to 2.5×. That is a small but systematic continuous discrepancy. The EMA model is far from the floor (coordinate W1 0.41–0.59).

#### 4. Categorical Marginal Total Variation ($\text{TV}_{\text{cat}}$, `compute_categorical_tv`)
Measures the marginal balance error across discrete categorical classes:
$$\text{TV}_{\text{cat}} = \frac{1}{2} \sum_{k=0}^{K-1} \left| p_{\text{gen}}(C = k) - p_{\text{ref}}(C = k) \right|$$
- **Role:** Discrete marginal fidelity.
- **Bounding Baselines:** Near zero across all configurations of the single-seed oracle sweep ($\le 0.0094$, and $\le 0.001$ at $N=1$; individual neural runs reach up to 0.027), even at $N=1$ where joint TV collapses to 0.498—illustrating the **marginal fidelity illusion**.

#### 5. Mode Coverage Fraction & Frequency Balance (`compute_mode_coverage`)
- **Role:** Detects cluster dropping and mode collapse.
- **Bounding Baselines:** Ground truth is **4/4 modes** ($100\%$ coverage) with balanced occupancy. Occupancy counts points within a radius of 1.2 of each mode, so the four frequencies sum to about 0.94 rather than 1. Saved per-mode values are about 0.22–0.27.

#### 6. Latency & Computational Cost
- **Sampling Latency (ms/sample):** Wall-clock inference time divided by batch sample size.
- **Training Throughput (samples/sec):** Batch size divided by per-step wall-clock compute time.
- **Number of Function Evaluations (NFE):** Forward model passes per reverse trajectory ($N$ steps).

---

## 2. Phase 2: Analytical Oracle Sampler Diagnostics

In mixed-state generative modeling, diagnosing why a model fails to generate coherent joint distributions is a major scientific challenge. When continuous coordinates and categorical labels decouple, the failure can stem from two completely different causes:
1. **Neural Approximation Error:** The neural network $\theta$ lacks representational capacity, experiences optimization instability, or underfits the true conditional score or denoiser targets during training.
2. **Reverse Discretization & Factorization Error:** The reverse sampling algorithm itself makes independence assumptions between modalities ($p(X_s, C_s \mid X_t, C_t) \approx p(X_s \mid X_t, C_t) \cdot p(C_s \mid X_t, C_t)$) or introduces finite-step time discretization errors ($\Delta t > 0$).

To isolate these factors, we construct **Analytical Oracle Samplers** (`OracleSamplersDatasetA`).

---

> End of part 2 of 6. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-3-of-6.md
