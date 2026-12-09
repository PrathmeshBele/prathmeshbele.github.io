> Plain text version of "Research Specification: Diagnosing Mixed-State Generative Models", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/RESEARCH_SPEC.html)

# Research Specification: Diagnosing Mixed-State Generative Models

## 1. Scientific objective
Study the ability of generative models to reproduce the joint distribution $p(C, X)$ of categorical $C$ and continuous $X$. Specifically, separate (i) learning/representation error, (ii) finite-step reverse-transition approximation, (iii) schedule choice, and (iv) inference cost. No particular failure or proposed fix is presumed to exist.

### Definitions
- **Marginal fidelity**: matching $p(C)$ and $p(X)$ separately.
- **Joint fidelity**: matching $p(C, X)$, including which category–geometry combinations occur and how often.
- **Forward corruption**: distribution $q(C_t, X_t \mid C_0, X_0)$ used to create noisy training states.
- **Reverse transition**: procedure producing a less noisy state from a noisier state.
- **Conditional forward independence**: $q(C_t, X_t \mid C_0, X_0) = q(C_t \mid C_0) q(X_t \mid X_0)$. This does **not** imply $p_t(C_t, X_t)$ or the reverse process is independent.
- **NFE**: number of neural-network function evaluations; report wall-clock time as well.

## 2. Dataset A — analytic parity Gaussian mixture
Draw $S_1, S_2$ independently uniformly from $\{-1, +1\}$; draw $\varepsilon \sim \mathcal{N}(0, I_2)$. Set $X = a(S_1, S_2) + \sigma \varepsilon$. Let $C_{\text{parity}} = 0$ when $S_1 S_2 = +1$ and $1$ otherwise. With probability $\rho$ use $C_{\text{parity}}$, else draw $C$ uniformly in $\{0, 1\}$. Each observation is $(C, X)$ with $X \in \mathbb{R}^2$.

Initial sweeps: $a \in \{1, 2, 4\}$, $\sigma \in \{0.2, 0.5, 1\}$, $\rho \in \{0, 0.5, 1\}$; vary **one parameter at a time** for causal interpretation. Category and continuous marginals remain fixed when $\rho$ alone changes. Gaussian overlap means a category–quadrant mismatch is not automatically an invalid sample; compare actual target frequencies.

Implement a specified Gaussian continuous forward kernel and a categorical masking or replacement kernel. Enumerate mixture components to calculate exact noisy-time densities, conditional posteriors, and reverse transitions for the **chosen** process. Verify normalization and marginalization numerically.

**Primary oracle experiment:** compare (1) exact joint $q(C_s, X_s \mid C_t, X_t)$, (2) product $q(C_s \mid C_t, X_t) q(X_s \mid C_t, X_t)$ using exact marginal draws, and (3) exact conditional chain-rule sampling. Preserve the full multimodal continuous conditional; do not replace it with a single Gaussian and call the difference factorization error. Sweep reverse-step budgets and schedules. A result here demonstrates a property of the specified reverse approximation, not a universal lower bound for learned samplers.

## 3. Dataset B — nonlinear mixed table
For $g = 1 \dots 8$ draw $C_g \sim \text{Categorical}(\pi_g)$, initially uniform over 4 values. Conditional on $C_g = k$, draw $Z_g \sim \mathcal{N}(\mu_{g,k}, \Sigma_{g,k})$ in $\mathbb{R}^4$. Sample $\mu$ and positive-definite $\Sigma$ once using a saved parameter seed. Concatenate $Z \in \mathbb{R}^{32}$ and transform $X = F_\beta(Z)$ with a fixed, invertible, numerically validated coupling transform ($\beta = 0$ identity). Save parameters and inverse/Jacobian tests.

Dependence control: $p_\rho(C, X) = \rho \, p_{\text{paired}}(C, X) + (1 - \rho) \, p(C) p(X)$. Implement via an independent Bernoulli branch that retains the entire paired categorical vector or independently redraws the entire vector. This preserves complete $p(C)$ and $p(X)$ as $\rho$ changes. For $\rho < 1$, mismatched pairs may be valid low-probability events; assess probability calibration and joint fidelity, not hard validity. The exact clean density may be tractable; **do not claim exact noisy-time reverse transitions** after nonlinear transformation.

Primary factorial experiment: $\beta \in \{0, \text{moderate}, \text{high}\}$ and $\rho \in \{0, 0.5, 1\}$, with other parameters fixed. Diagnostic question: does joint error rise with dependence after controlling continuous geometry? Include conditional cascades and all-continuous latent baselines where appropriate.

## 4. Dataset C — graph topology and continuous geometry
Represent $N$ labeled nodes with $X \in \mathbb{R}^{N \times 2}$ and undirected binary edges $C_{ij}$ ($i < j$). Start $N = 5$. Graph families: chain, random spanning tree, and connected cycle-rich graphs. Define edge-specific target lengths and tolerances. Generate coordinates constructively along a spanning tree; for extra edges, optimize to reduce residuals and reject configurations outside tolerance. Anchor translation during construction; optionally apply a documented bounded global transformation afterward. Store topology, coordinates, target lengths, residuals, acceptance/rejection counts, and graph family.

**Do not assume** the unanchored energy $\exp\big[-\sum_{\text{edges}} (\lVert X_i - X_j \rVert - \ell_{ij})^2 / \tau\big]$ defines a normalized density over $\mathbb{R}^{2N}$. A constructive generator is the initial source of ground truth. Vary node count, extra edges, tolerance, geometry noise, and ambiguity separately. Measure graph frequencies, edge-length residuals, full joint fidelity, and coverage; a single valid graph repeated is not a good generative model.

**$SE(2)$ Gauge Canonicalization:** Continuous node coordinates are canonically anchored (Node 0 at $(0, 0)$, Node 1 along the positive $x$-axis, Node 2 in the upper half-plane $y \ge 0$). This eliminates rotational and translational orbit averaging under $L_2$ denoising loss, ensuring that non-equivariant architectures (MLPs, Transformers) are tested strictly on cross-modal relational coupling rather than geometric symmetry averaging.

## 5. Dataset D — alternating sequential continuous-discrete generation
Refined from a dense instantaneous SLDS into an **alternating sequential benchmark (`CCC-D-CCC-D`)** where continuous trajectory segments alternate with discrete decision events (e.g., 2D robotic approach motion $X_{1:L}^{(1)}$ followed by discrete grasp decision $D_1 \sim p(D_1 \mid X_{1:L}^{(1)})$, which alters subsequent physical dynamics $X_{1:L}^{(2)} \sim p(X_{1:L}^{(2)} \mid X_{1:L}^{(1)}, D_1)$). Full specification documented in [`docs/DATASET_D_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md).

**Core Diagnostic Goals:**
1. **Error A ($X \to D$ Consistency):** Diagnoses whether discrete decisions are physically consistent with preceding continuous trajectories.
2. **Error B ($D \to X$ Feedback):** Diagnoses whether downstream continuous motion respects the dynamical shift implied by discrete decisions.
3. **Horizon Error Drift:** Measures compounding error accumulation across multiple horizons ($H \in \{2, 4, 8\}$).
4. **Algorithmic Comparison:** Fairly contrasts Joint Full-Sequence Diffusion vs. Block-Autoregressive Diffusion vs. Interleaved Diffusion to test whether joint diffusion can preserve causal dependencies over long horizons without autoregressive error accumulation.

## 6. Baselines and scientific controls
- Exact oracle versus learned denoiser where tractable (A).
- Parallel factorized versus exact joint versus sequential conditional reverse updates (A).
- Shared denoiser with fixed versus tuned/learned modality schedules.
- Strong conditional cascade p(C)p(X|C), with both orderings when feasible.
- Interleaved conditional updates and appropriate remasking baselines.
- Selected official published implementations on matching data types; never call a common-backbone adaptation a faithful reproduction.
- Compare at matched capacity/training compute **and separately** at converged quality with matched inference compute.
- **Strict Iso-NFE Falsification Protocol:** Compare Parallel Factorized sampling at $2N$ steps (1 NFE/step) against Within-Step Sequential Cascade sampling at $N$ steps (2 NFEs/step) at matched NFEs $\in \{2, 4, 8, 16, 32, 64\}$. This isolates true cross-modal coordination bottlenecks from discretization step-size artifacts.
- **Sequential Conditioning Regimes:** Explicitly contrast Within-Step Micro-Cascades ($q(C_{t-\Delta t} \mid C_t, X_t)$ then $q(X_{t-\Delta t} \mid C_{t-\Delta t}, C_t, X_t)$) with Full-Trajectory Modality Cascades ($C_0 \sim p(C_0)$ generated over all steps first, then $X_0 \sim p(X_0 \mid C_0)$) to test whether continuous spatial drift before discrete unmasking traps generation in suboptimal geometric basins.

### Side-by-Side Reverse Process Comparison Protocol
To rigorously isolate sampler factorization error from neural approximation error, the experimental protocol requires side-by-side visualization of the reverse denoising process across time:
1. **Reverse Trajectory Snapshots**: Evaluate particles contracting at intermediate reverse diffusion timesteps $t \in \{1.00, 0.67, 0.33, 0.00\}$:
   - **Oracle A (Exact Joint Reverse)**: Couples continuous $X_s$ and categorical $C_s$ via the true mixture component posterior $p(K^* \mid X_t, C_t)$.
   - **Oracle B (Factorized Reverse)**: Samples $X_s$ and $C_s$ independently from their exact marginal conditionals given $(X_t, C_t)$.
   - **Learned Denoiser ($p_\theta$)**: Parameterized neural network predicting $(\hat{X}_0, \hat{z}_c)$.
2. **Step Budget Diagnostic Sweep**:
   - Evaluate across reverse step counts $N \in \{1, 2, 4, 8, 16, 32, 64\}$.
   - Compare empirical category-geometry agreement against the theoretical Bayes-optimal bound $\frac{1 + \rho \cdot \operatorname{erf}(a / (\sigma \sqrt{2}))^2}{2}$.
   - Side-by-side 2D scatter plots across key step budgets $N \in \{1, 2, 4, 16\}$ to visually contrast single-step failure against multi-step recovery.

Do not change architecture, data distribution, or objective while claiming to isolate only the sampler. If a sampler requires different training support, document and train appropriately.

## 7. Metrics and interpretations
1. **Marginals**: category frequencies, continuous feature distributions and distributional distances.
2. **Joint**: category-conditioned continuous statistics, joint contingency tables (A), joint two-sample metrics, and held-out log likelihood only when computable.
3. **Structure**: 
   - *Probabilistic dependence (B1)*: conditional calibration, TV, and continuous Wasserstein distance.
   - *Hard relational constraints (B2 and C)*: Edge Length Residual (ELR), Physical Constraint Violation Rate ($|d_{ij} - \ell_0| > \epsilon_{\text{tol}}$), Steric Clashing Rate ($d_{ij} < d_{\min}$), and Graph Mode Entropy $H(C)$ (to detect evasion via trivial topologies); mode-conditioned motion and switch timing (D).
4. **Calibration**: discrete NLL, accuracy, and calibration by corruption level; continuous prediction errors by noise level.
5. **Efficiency**: NFE, wall-clock time, GPU-hours, peak VRAM, training throughput.
6. **Uncertainty**: repeated seeds and confidence intervals where appropriate.

For all metrics, test identical-reference, independent-reference, and deliberately mismatched distributions to confirm sensitivity. Avoid interpreting PCA/UMAP plots as proof of full-dimensional fidelity. Intermediate noisy states need not satisfy clean-data constraints.

## 8. Validation, splits, and checkpoints
Training: unlimited independent online draws or refreshed cached pools. Validation/test: independently seeded, immutable draws from the same saved distribution parameters. Use distinct random streams for dataset parameters, train/val/test observations, diffusion corruption, model initialization, and evaluation generation. Save resolved configs, code commit, model/optimizer/scheduler/EMA/RNG states.

Suggested initial fixed validation/test sizes: 20k/50k samples per configuration. Use larger reference sets when needed to estimate distributional statistics accurately. Training length is chosen by convergence and budget; pilot a short throughput run before allocating large GPU time.

## 9. Experimental sequence and stop/go criteria
**Phase 1:** Implement A and prove oracle correctness; establish whether factorization effects exist at practical step budgets and survive schedule tuning.
**Phase 2:** Add learned model; distinguish prediction error from reverse-sampling error. Test conditional cascade and interleaving.
**Phase 3:** Transfer a specific failure to B or C, then a relevant established real-world benchmark.
**Phase 4:** Only then propose a method; D is an optional temporal/robotics-facing extension.

Stop or redirect if simple alternatives remove the error, effects vanish with adequate training, metrics are unstable, or the failure does not transfer. An unexplored implementation choice is not itself a publishable research gap.

## 10. Training dashboard and diagnostic visualization requirements
- Scalars every ~50–100 steps: total and per-modality loss, weighted contributions, LR, gradient norms, nonfinite counts, throughput, memory.
- Validation every ~1k–2k: noise-binned losses, discrete NLL/accuracy/calibration; 2D noise grid if applicable.
- Sample diagnostics every ~5k: reference vs generated scatter/graphs/trajectories, joint heatmaps, constraint residuals, coverage.
- Major evaluation every ~10k–20k: quality versus NFE {1, 2, 4, 8, 16, 32, 64} and runtime; fixed evaluation seeds and stored raw results.
- **Analytical vs. Learned Reverse Trajectory Visualizations**:
  - `fig7_neural_reverse_trajectories.png`: Intermediate particle snapshots of the neural reverse process contracting from Gaussian prior to modes ($t=1.00 \to 0.67 \to 0.33 \to 0.00$).
  - `fig8_three_way_reverse_dynamics.png`: Three-way matrix comparing Oracle A (Exact Joint), Oracle B (Factorized), and Learned Denoiser ($p_\theta$) along reverse time.
  - `fig9_learned_vs_oracle_step_curves.png`: Step budget curves for Agreement, Joint TV, and Continuous Wasserstein $\mathcal{W}_1$.
  - `fig10_final_distribution_scatter_comparison.png`: Generated 2D cluster comparison across step budgets $N \in \{1, 2, 4, 16\}$.
- All intervals configurable; asynchronous expensive evaluation preferred.

## 11. Prior-art caution
The following are starting points for literature verification, **not a guarantee of novelty**: TabDiff, TabSyn, DLT, IGD, JointDiff (trajectories/events), HDP, CCDD, CADD, CANDI, Generator Matching and Multiflow. Native mixed-output generation and continuous augmentation of categorical generation must be compared as distinct tasks.

> End of the document.
