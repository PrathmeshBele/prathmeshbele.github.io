> Plain text version of "Dataset C Specification: Graph Topology and Continuous Euclidean Geometry", part 3 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-2-of-4.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-4-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_SPEC.html)

### 7.2 Relational Entity Asymmetry (Pairwise Edges vs. Node Coordinates)
- In Datasets A and B, continuous features and discrete categories shared the same row-level index. In Dataset C, the continuous state lives on $N=5$ node entities ($X \in \mathbb{R}^{5 \times 2}$), while the discrete state lives on $M=10$ pairwise edge entities ($C \in \{0, 1\}^{10}$).
- **Architectural Requirement:** Simply flattening $C$ and $X$ into a concatenated 20-dimensional vector destroys permutation equivariance and relational locality.
- A well-designed hybrid denoiser must maintain:
  - Node embeddings $h_i \in \mathbb{R}^{d_h}$ derived from continuous coordinates $X_i$ and node index identifiers.
  - Edge embeddings $e_{ij} \in \mathbb{R}^{d_e}$ derived from edge tokens $C_{ij}$ and pairwise continuous displacements $X_i - X_j$ and distances $\|X_i - X_j\|_2$.
  - Cross-relational attention where continuous coordinate drifts $\hat{\epsilon}_{X_i}$ receive message updates weighted by predicted edge probabilities $\hat{p}(C_{ij} = 1)$, and edge classifiers directly attend to pairwise spatial separations.

### 7.3 Asymmetric Noise-Time Training Distribution & Loss Objectives

To natively support unconditional generation, both conditional directions ($p(X \mid C)$ and $p(C \mid X)$), and multi-step cascade trajectories without retraining, the training pipeline samples continuous and discrete corruption timesteps $(t_X, t_C)$ from a structured 5-regime asymmetric mixture:

```mermaid
graph LR
    subgraph Mixture["Asymmetric Noise-Time Training Mixture p(t_X, t_C)"]
        Sync["40%: Synchronized (t, t)\nt ~ U[0, 1]"]
        Indep["20%: Decoupled (u, v)\nu, v ~ U[0, 1]^2"]
        CleanC["15%: Clean Category (u, 0)\nu ~ U[0, 1], t_C = 0.0\n(Supports p(X | C))"]
        CleanX["15%: Clean Coordinates (0, v)\nv ~ U[0, 1], t_X = 0.0\n(Supports p(C | X))"]
        Boundary["10%: Terminal Cascade Boundaries\n(1.0, v), (u, 1.0), and corners (1, 0), (0, 1)"]
    end
```

1. **Synchronized Interior Coupling (40%):** $(t_X, t_C) = (t, t)$ with $t \sim \mathcal{U}[0, 1]$. Trains standard joint denoisers under matched corruption levels.
2. **Decoupled Interior Product (20%):** $(t_X, t_C) = (u, v)$ with $u, v \sim \mathcal{U}[0, 1]^2$. Trains network robustness against variable unmasking and differential modality speeds.
3. **Clean-Category Conditioning (15%):** $(t_X, t_C) = (u, 0)$ with $u \sim \mathcal{U}[0, 1]$ and $t_C = 0.0$. The discrete graph $C_0$ is unmasked and clean, training the continuous denoiser explicitly for **Task 2 ($p(X \mid C)$)** and the second stage of discrete-first cascades.
4. **Clean-Coordinate Conditioning (15%):** $(t_X, t_C) = (0, v)$ with $v \sim \mathcal{U}[0, 1]$ and $t_X = 0.0$. Continuous coordinates $X_0$ are clean, training discrete classifiers explicitly for **Task 3 ($p(C \mid X)$)** and the second stage of continuous-first cascades.
5. **Terminal Cascade Boundary Mass (10%):**
   - $5\%$ on Stage 1 cascade boundary: $t_X = 1.0, t_C \sim \mathcal{U}[0, 1]$ (discrete unmasking from pure coordinate noise).
   - $3\%$ on Stage 1 continuous boundary: $t_X \sim \mathcal{U}[0, 1], t_C = 1.0$ (coordinate denoising with all edges masked).
   - $2\%$ on terminal corners $(1.0, 0.0)$ and $(0.0, 1.0)$.

#### Training Objective Compatibility
The composite training loss is:
$$\mathcal{L}_{\text{hybrid}}(\theta) = \mathcal{L}_{\text{coord}}(\theta) + \lambda_{\text{edge}} \mathcal{L}_{\text{edge}}(\theta)$$
where:
- **Continuous Subspace Score Matching:**
  $$\mathcal{L}_{\text{coord}}(\theta) = \mathbb{E}_{(t_X, t_C), X_0, C_0, \tilde{\epsilon}} \left[ \left\| \tilde{\epsilon} - \hat{\epsilon}_\theta(X_{t_X}, C_{t_C}, t_X, t_C) \right\|_2^2 \right]$$
  where $\tilde{\epsilon} = \epsilon - \frac{1}{N}\sum_j \epsilon_j$ is projected noise strictly residing on the centered subspace $\mathcal{S}_0$.
- **Discrete Edge Cross-Entropy:**
  $$\mathcal{L}_{\text{edge}}(\theta) = \mathbb{E}_{(t_X, t_C), X_0, C_0} \left[ \sum_{i<j} \text{BCE}\left(C_{ij, 0}, \hat{p}_\theta(C_{ij, 0} \mid X_{t_X}, C_{t_C}, t_X, t_C)\right) \right]$$
  evaluated over all 10 candidate edge slots.

---

### 7.4 Modular Sampler Interface Architecture

To ensure all five sampling strategies can be evaluated without modifying neural architectures or retraining weights, the codebase defines a unified `BaseHybridSampler` interface:

```python
class BaseHybridSampler(abc.ABC):
    """Abstract base interface for hybrid discrete-continuous graph samplers."""

    def __init__(self, model: nn.Module, continuous_process, discrete_process):
        self.model = model
        self.cont_proc = continuous_process
        self.disc_proc = discrete_process

    @abc.abstractmethod
    def sample(
        self,
        batch_size: int,
        num_steps: int = 16,
        task: str = "joint",  # "joint", "cond_x", or "cond_c"
        fixed_c: Optional[torch.Tensor] = None,
        fixed_x: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Generates synthetic (C, X) observations across specified tasks."""
        pass
```

#### Pluggable Sampler Family:
1. **Parallel Factorized Sampler (`ParallelFactorizedSampler`):**  
   Simultaneous reverse updates: both $X_s$ and $C_s$ advance from $t \to s$ concurrently in 1 NFE per step ($2N$ steps at matched NFE budget).
2. **Sequential Modality Cascade (`SequentialCascadeSampler`):**  
   - *Discrete-First ($C \to X$):* Denoises $C_1 \to C_0$ with $X$ held at $t_X=1$, then denoises $X_1 \to X_0$ conditioned on clean $C_0$.
   - *Continuous-First ($X \to C$):* Denoises $X_1 \to X_0$ with $C$ held at $t_C=1$, then unmasks $C_1 \to C_0$ conditioned on clean $X_0$.
3. **Within-Step Micro-Cascade (`MicroCascadeSampler`):**  
   Within each step $t \to s$, evaluates the discrete denoiser first to obtain intermediate $C_s$, then evaluates the continuous denoiser conditioned on $C_s$ (2 NFEs per step, evaluated at $N$ steps).
4. **Interleaved Sampler (`InterleavedSampler`):**  
   Alternates reverse steps between continuous coordinates and discrete tokens, enabling partial coordinate contraction to guide subsequent edge unmasking.

> [!NOTE]
> **Implementation Scope:** The upcoming small hybrid MLP pilot implements the unified interface and baseline samplers (parallel and sequential cascade) to verify joint and conditional training fidelity. Additional sampler variants (micro-cascade, interleaved) plug into the same interface for subsequent full-scale benchmark campaigns.

### 7.5 Sequential Conditioning Formulations: Micro-Cascade vs. Modality Cascade
Two distinct sequential conditioning strategies must be implemented and compared:
1. **Within-Step Micro-Cascade:** At every reverse timestep $t \to t - \Delta t$:
   $$C_{t-\Delta t} \sim q(C_{t-\Delta t} \mid C_t, X_t), \qquad X_{t-\Delta t} \sim q(X_{t-\Delta t} \mid C_{t-\Delta t}, C_t, X_t)$$
2. **Full-Trajectory Modality Cascade:** Generate the complete discrete graph first ($C_0 \sim p_\theta(C)$ over all steps), then generate continuous coordinates conditioned on the clean topology ($X_0 \sim p_\theta(X \mid C_0)$).
- *Trade-off to Investigate:* While Modality Cascade aligns with the constructive forward generator (topology sampled first, coordinates embedded second), unconditional discrete sampling might generate valid planar topologies that require extreme geometric distortion to embed in 2D. In contrast, joint reverse diffusion allows spatial proximity between drifting nodes to guide edge formation naturally.

### 7.6 Diagnostic Failure Taxonomy for Model Evaluation
Model generation will be monitored across three specific, non-overlapping failure modes:
1. **Phantom Bonds across Spatial Voids:** Model predicts $C_{ij} = 1$ between node pairs that are far apart ($\|X_i - X_j\|_2 \gg \ell_0 + \epsilon_{\text{tol}}$), indicating discrete edge prediction failed to synchronize with spatial coordinates.
2. **Steric Clashing & Node Collapse:** Model brings non-bonded nodes ($C_{ij} = 0$) within the steric exclusion threshold ($\|X_i - X_j\|_2 < d_{\min} = 0.60$), causing topological degeneracy.
3. **Topological Evasion & Mode Collapse:** Model satisfies bond length tolerances trivially by collapsing to easy, unconstrained topologies (such as simple linear chains $P_5$), completely failing to generate Cycle-Rich topologies that require satisfying closed polygonal geometric constraints. To catch this, every evaluation must measure **Discrete Graph Mode Entropy** $H(C)$ and the count of unique generated topologies alongside physical constraint violation rates.

### 7.7 Multimodal Geometry Given $C_0$ & Planar Symmetry Breaking
- **Structural Contrast with Dataset B:** In Dataset B, categorical variables have a uniform marginal $p(C) = 4^{-8}$, and continuous features conditioned on a category block $Z_g \mid C_g$ are unimodal Gaussians. Once $C_0$ was fixed, the reverse continuous trajectory targeted a single unimodal cluster centroid $\mu_{g, C_g}$.
- **Multimodal Geometry in Relational Graphs:**  
  Even for a fixed, valid discrete graph topology $C_0$, 2D Euclidean embeddings can exhibit multimodality due to geometric reflection symmetries and rotational degrees of freedom:
  - *Planar Folding / Reflection Symmetry:* Consider a degree-2 node $v$ connected to bonded nodes $u$ and $w$ with fixed positions. Node $v$ can fold to the left of chord $(u, w)$ or to the right with identical physical validity:
    $$X_{v, \text{left}} = \text{Embed}_{\text{left}}(u, w), \qquad X_{v, \text{right}} = \text{Embed}_{\text{right}}(u, w)$$
  - *The One-Step Conditional Mean Problem:* If clean coordinates are estimated in a single step ($\hat{X}_0 = \mathbb{E}[X_0 \mid X_1, C_0]$) from uninformative isotropic noise $X_1 \sim \mathcal{N}(0, I)$, the Bayes-optimal $L_2$ prediction is the conditional expectation:
    $$\hat{X}_v = \frac{1}{2} X_{v, \text{left}} + \frac{1}{2} X_{v, \text{right}}$$
    Because Euclidean geometry is non-linear, this arithmetic mean sits on the chord connecting $u$ and $w$, collapsing active bond lengths ($\|X_u - \hat{X}_v\| \ll \ell_0$) and potentially causing steric overlap.
  - **Falsifiable Empirical Hypothesis (Not a Presumed Outcome):**  
    While one-step point prediction illustrates the risk of conditional-mean averaging, **a multi-step stochastic diffusion sampler injects Brownian perturbations $\sqrt{\sigma_{s \mid t}^2} \tilde{\eta}$ at every reverse step**. This stochastic noise can break spatial symmetry, allowing trajectories to fall into one of the valid geometric modes even when early clean-data predictions are conditional means.  
    *The experiment will determine whether multi-step stochastic sampling resolves these symmetric configurations in practice, at what sampling cost (NFE budget), and whether parallel factorized and sequential cascade samplers differ in their susceptibility to chord-averaging collapse.*

### 7.8 Variance Calibration: What Dataset B Established and What C Must Test

Dataset B settled the questions this section previously left open (B report §5, §12, §13):

- **The posterior-mean reverse kernel over-concentrates (B weak link W4).** At β=0, an exact posterior-mean denoiser passed through the unchanged cascade reproduced the learned model's agreement overshoot to within about 1 pp at every budget. Its variance ratio (VR) was only 0.77/0.88/0.94 at N=16/32/64. A posterior-*sampling* oracle gave VR 1.00 at every N. So the omitted second term of the law of total covariance is real and decays only slowly with N.
- **The learned denoiser under-disperses beyond the kernel effect, and this worsens with N (W5).** Learned VR plateaued at about 0.54 and then fell at N=64, while the exact-mean oracle rose. The deficit did not depend on β, training protocol, or units: the standardized-X retrain lowered VR to 0.47.
- **The modalities trade off through the loss balance (W6).** Down-weighting the continuous loss by about 1.4–1.7× sharpened categories (agreement further above reference) and shrank continuous dispersion further.

Implications for C:

1. Dispersion is a primary outcome, not a secondary diagnostic. The conformational dispersion ratio (CDR, §8.3) is the C analogue of B's VR. It must be reported for every sampler and budget, against the oracles of §8.2.
2. C's conditional geometry is **multimodal** (§5F, §7.7), unlike B's unimodal Gaussian blocks. The posterior-mean kernel therefore risks *chord collapse* as well as shrinkage. C tests whether W4/W5 generalize from unimodal to multimodal posteriors, which is the key generalization question for the leading thesis candidate (B §13.3, P1).
3. The empirical per-family bond-length variances (chains ≈1.1×10⁻⁴, trees ≈6.4×10⁻⁵, cycle-rich ≈1.5×10⁻³) remain the reference for *constraint precision*. They are two-sided targets. Near-deterministic bond lengths are correct here; under-dispersion in C shows up in conformational spread (CDR), not in bond lengths.

### 7.9 Dependence Sweep (ρ): Corrected Framing

Corrections to the previous version:

- In B, interleaved sampling's near-reference *mean-column* agreement at β0.5/ρ0.5 does **not** show superior calibration. Mean-column agreement cannot see the row-level branch (B §4). On whole-vector agreement the cascade was closest (8.6% vs 13.5% reference), and every sampler reproduced under 65% of the branch structure. How interleaved reaches its mean-column value is not established.
- The cascade's overshoot at β0/ρ0.5 is reproduced by the exact posterior-mean oracle (59.83% oracle vs 60.01% learned). It is a property of the kernel, not a learned failure to represent the independent branch.

For C, ρ is a secondary axis (§8.4, experiment E4). Any ρ<1 claim must use **whole-graph, row-level** metrics, because per-edge statistics are blind to the row-level branch exactly as per-column agreement was in B. At ρ<1, reference whole-graph validity is below 100%. Generated validity is compared two-sided against that reference value, not against 100%.

---

## 8. Revised Experiment Plan (2026-11-15, after the Dataset A/B synthesis)

This section supersedes conflicting statements in §§6–7. It turns the A/B weak links (B report §13.1, W1–W8) into a small set of decisive Dataset C experiments. The goal of the program is to identify a PhD thesis problem, so experiments are chosen for how sharply they test the candidate problems (B §13.3, P1–P4), not for benchmark coverage.

### 8.1 Design decisions (binding for all C experiments)

| # | Decision | Reason (A/B lesson) |
|:--|:--|:--|
| D1 | **Coordinate representation: centroid-centered, full $O(2)$ freedom** (`canonicalize_se2=False`). Splits are regenerated as a new versioned set (`data/dataset_C/centered_v1/`); the existing canonicalized splits are kept unchanged. | The saved splits are $SE(2)$-plus-reflection canonicalized: node 0 pinned (3 coordinates identically zero) and $y_2 \ge 0$. This contradicts §2E/§7.1, creates zero-variance dimensions and a hard support boundary at $y_2 = 0$, and removes part of the multimodality that C exists to test. Centering is exact, smooth and symmetric, and it lets the oracle bank be augmented with random rotations and reflections at no cost. |
| D2 | **$x_0$ (clean-coordinate) prediction**, not $\varepsilon$-prediction as written in §7.3. | This matches B, so the posterior-mean oracle (which outputs $\mathbb{E}[X_0 \mid \cdot]$) is a drop-in comparison. $\varepsilon$-parameterization is unstable at $t \to 1$, where cascades start. |
| D3 | **Standardize coordinates and record the effective modality loss weights.** $\lambda_{\text{edge}}$ is a declared, swept hyperparameter (E2), not a fixed 1. | B §12: standardization is hygiene but not a fix. The loss balance controls the trade-off between the modalities. |
| D4 | **Every sampler must have declared training support before training.** Use the §7.3 mixture, which includes $(t_X, 1)$ and $(0, t_C)$ mass, so continuous-first is supported. | B §11: continuous-first was under-supported, so its deficit could not be interpreted. |
| D5 | **No NFE cap that truncates a sampler's budget sweep.** All samplers run $N \in \{1, 2, 4, 8, 16, 32, 64\}$, with NFE recorded and matched-NFE pairs reported. | B's NFE cap left the learned cascade without an $N = 64$ point, so it could not be compared with the oracle at $N = 64$. |
| D6 | **EMA with warmup** (`ModelEMA(decay=0.999, warmup=True)`, decay ramps as min(0.999, (1+n)/(10+n))). **Every evaluation scores both raw and EMA weights** and labels them in the result file (amended 2026-11-18, §8.8). | A: EMA without warmup kept 13.5% of its initialization. B: metrics looked like chance until about 35k steps. B (EXP-20261117-B-RAWEMA): raw weights gave VR 0.84 against EMA 0.53 and mean-oracle 0.87, so the weight choice can create an apparent finding. |
| D7 | **Three training seeds for headline results** (E1); one seed for ablations. | B's asymmetric grid had a single seed. C's models are small, so seeds are cheap. |
| D8 | **One backbone for all weak-link experiments:** the relational node–edge Transformer (§6D, Baseline B). The flat MLP is used only as the pipeline pilot; the EGNN is conditional (E5). | Change one variable at a time. Architecture is not where the A/B weak links point. |
| D9 | **Exact or empirical-exact oracles before any learned-model interpretation** (§8.2), plus simulated finite-sample floors at the matched sample size for every metric. | B's β=0 oracle was the single most informative experiment in the program. |

### 8.2 Oracles (the empirical-bank oracle)

The C target has no closed-form density, because of rejection and relaxation, so the β=0 Gaussian oracle of B does not transfer. Instead, use an oracle that is **exact for an empirical law**:

- **Bank.** $n_b$ clean pairs $(C_i, X_i)$ from a fresh generator stream (seed 7007; the generator manages about 8,300 graphs per second on CPU). Each stored row is augmented with random $O(2)$ transforms, which is exact under D1.
- **Noisy posterior over bank items.**
  $$w_i(X_t, C_t) \propto \mathbf 1[\text{unmasked entries of } C_t \text{ match } C_i]\;\mathcal N\!\big(X_t;\ \alpha_t X_i,\ \sigma_t^2 P_0\big),$$
  where $P_0$ is the projection onto the centered subspace.
- **Posterior-mean oracle:** $\hat{X}_0 = \sum w_i X_i$, with edge probabilities $\sum w_i C_i$. This is the perfect version of what the network is trained to output.
- **Posterior-sampling oracle:** draw item $i \propto w_i$ and return $(X_i, C_i)$ as the clean prediction.
- **Validity of the oracle:** it is the exact posterior of the bank's empirical law, which converges to the true posterior wherever the effective sample size (ESS) is large. Report ESS for every $(t_X, t_C)$, and show that the oracle's metrics are stable when $n_b$ is doubled. At small $t$ the posterior collapses onto single bank items. That is still exact for the empirical law, so it remains valid for validating the sampler code.

**Gate G0 (before any training).** The posterior-sampling oracle, run through the *unchanged* sampler code, must reproduce the reference within finite-sample floors at every N: whole-graph validity, topology TV, CDR ≈ 1, and the bond-angle W1. This validates the sampler, noise process and metrics in the same way B's posterior-sampling VR of 1.00 did.

### 8.3 Metrics added to §6C

All are two-sided against the reference, with simulated finite-sample floors.

- **Conformational dispersion ratio (CDR), the primary dispersion metric and analogue of B's VR.** For each topology C with at least 50 reference occurrences, plus the canonical P₅, K₁,₄ and C₅, compute tr Cov_gen(D | C) / tr Cov_ref(D | C). Here D ∈ ℝ¹⁰ is the vector of pairwise distances, which is invariant to translation, rotation and reflection, so no alignment is needed. Report the median over topologies and the values per family. *(Amended 2026-11-18, §8.8 A3: per-labeled-topology CDR is too noisy at 5,000 rows. The primary CDR is measured on Task 2 at fixed topologies, and the joint CDR is pooled over unlabeled graph shapes.)*
- **Chord-collapse rate.** The fraction of degree-2 nodes whose two bonds are *both* shorter than ℓ₀ − ε_tol. This is the signature of the conditional-mean averaging trap (§5F).
- **Whole-graph metrics are primary:** whole-graph validity, topology TV, topology entropy and unique-topology count, and family/cycle coverage. Validity must always be reported together with CDR and topology entropy. High validity with low dispersion is the C analogue of B's agreement illusion (W8), and of the density-squaring effect of naive candidate selection (B §11.2).
- **Oracle columns:** every learned-model table includes the posterior-mean oracle and the posterior-sampling oracle at the same sampler and N.

### 8.4 Experiments (in order, with pre-registered predictions)

| ID | Question → candidate problem | Design (changed variable / held fixed) | Pre-registered reading |
|:--|:--|:--|:--|
| **E0** | Is the infrastructure sound? | Gate G0 (§8.2). Flat-MLP pilot of the training/evaluation pipeline (a few thousand steps). 1,000-step warmed profile of the relational Transformer on the cluster GPU, to set the training budget and GPU-hour estimate before E1. | Pass is required before E1. A failure is a code bug, not a finding. |
| **E1 (core)** | Do W4/W5 generalize to multimodal relational geometry? → **P1** | Relational Transformer, ρ=1, the §7.3 mixture, λ_edge=1, **3 training seeds**. Samplers: parallel, discrete-first cascade, continuous-first cascade, micro-cascade and interleaved; N ∈ {1,…,64}; 3 evaluation seeds × 5,000 rows. Learned results against both oracles. *Superseded 2026-11-18 by §8.8 A2 (primary question is now W4 on multimodal posteriors; W5 is judged on raw weights).* ~~**W5 replicates** if the learned median CDR at N ≥ 32 is ≤ 0.8 × the posterior-mean-oracle CDR at the same N *and* does not rise from N=32 to N=64 while the oracle's does. **W5 absent** if the learned CDR is within 0.1 of the mean-oracle at N ≥ 32. Anything between is partial.~~ Separately, **W4 extends to multimodal posteriors** if the posterior-mean oracle shows a chord-collapse rate above the floor at small N that decays with N, and the posterior-sampling oracle does not. |
| **E2** | Is the loss-balance trade-off (W6) general? → **P1** | λ_edge ∈ {0.3, 3}, plus λ_edge=1 from E1 (seed 42). Only λ_edge changes. | *Judged on raw weights, EMA reported alongside (§8.8 A2).* **Supported** if raising λ_edge monotonically raises topology sharpness or validity *and* lowers CDR, consistent with B §12. **Contradicted** if CDR does not respond to λ_edge. Either outcome narrows P1. |
| **E3** | What does supporting the conditionals cost (W2/W3), isolated? → **P2** | Diagonal-only (t,t) training against the §7.3 mixture, seed 42. Only the time distribution changes. Evaluate parallel (supported under both) and the cascades (off-support under diagonal-only). | Quantifies the support cost that B could not isolate, because B's protocol bundled several changes. **W3 confirmed** if the mixture model's parallel W1/CDR is worse than the diagonal-only model's beyond the floors. |
| **E4** | Do samplers preserve row-level dependence structure (W8)? | ρ ∈ {0.5, 0.0}, seed 42, the E1 configuration otherwise. | ρ=0: generated whole-graph validity and the (C_ij, D_ij) joint must match the decoupled reference, not 100%. ρ=0.5: whole-graph metrics against the reference, two-sided. |
| **E5 (conditional)** | Is there a symmetry failure specific to the architecture? (H3) | EGNN (Baseline C), run *only if* E1 shows a learned chord-collapse rate above the posterior-sampling oracle's at N ≥ 32. | Skip if the condition is not met. |

The planned total is 8 training runs (E1 3, E2 2, E3 1, E4 2), plus at most one more if E5 triggers. The GPU-hour estimate comes from the E0 profile and is recorded before E1 is submitted.

### 8.5 Deliberately not run, and why

- **H2, MLP against Transformer at matched parameters:** a benchmark question, not a weak-link test (D8).
- **A full 3-family × ρ × architecture grid:** B showed that a large single-seed grid gives broad but shallow evidence. Depth on P1 is worth more.
- **Interventions such as a posterior-covariance correction or a learned reverse variance:** these are the thesis work that follows if E1 and E2 confirm P1. They are not part of the C benchmark.

### 8.6 Spec inconsistencies found during this revision

1. §2E and §7.1 say the coordinates are centroid-centered, but the saved splits (`config.json`: `canonicalize_se2: true`) are SE(2)-plus-reflection canonicalized. Resolved by D1.
2. §2B says cycle-rich graphs have 1–3 chords (|E| up to 7). The config has `max_extra_edges: 2`, and the data have |E| ∈ {4, 5, 6}. The data govern.
3. §7.3 specifies ε-prediction, while B used x₀-prediction. Resolved by D2.
4. §7.3's time mixture differs from B's `asymmetric_mixture_v1` (40/20/15/15/10 against 40/30/10/15/5). This is intentional, since C supports both conditional directions, but C and B results are therefore not protocol-matched.

> End of part 3 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-4-of-4.md
