> Plain text version of "Dataset C Specification: Graph Topology and Continuous Euclidean Geometry", part 2 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-1-of-4.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-3-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_SPEC.html)

#### 2. Mathematical Proof of the Planar Folding Chirality Trap (Panel d)
Consider a canonical 3-node triangular motif where Node 0 is at $(0, 0)$, Node 1 is at $(\ell_0, 0)$, and Node 2 is bonded to both: $C_{01}=1, C_{02}=1, C_{12}=1$.
In 2D Euclidean space, this system has exactly two valid geometric solutions (reflection symmetry / chirality across edge $(0, 1)$):
$$X_{2, \text{left}} = \left(\frac{\ell_0}{2}, +\frac{\sqrt{3}}{2} \ell_0\right), \qquad X_{2, \text{right}} = \left(\frac{\ell_0}{2}, -\frac{\sqrt{3}}{2} \ell_0\right)$$
Both isomers satisfy bond lengths $\|X_2 - X_0\| = \ell_0 = 1.00$ and $\|X_2 - X_1\| = \ell_0 = 1.00$ with zero residual.

**The MSE Averaging Collapse:**
Suppose a sequential Modality Cascade ($C_0 \to X$) samples clean graph $C_0$ at $t_X = 1$, and queries a standard continuous denoiser trained under $L_2$ loss from pure Gaussian noise $X_1 \sim \mathcal{N}(0, I_2)$. Because $X_1$ contains no spatial orientation bias, the Bayes-optimal $L_2$ prediction is the conditional expectation:
$$\hat{X}_2 = \mathbb{E}[X_2 \mid X_1, C_0] = \frac{1}{2} X_{2, \text{left}} + \frac{1}{2} X_{2, \text{right}} = \left(\frac{\ell_0}{2}, 0\right)$$

**Consequences of the Averaging Trap:**
1. **Bond Length Collapse:** The predicted position lies **directly on the chord** connecting Node 0 and Node 1. The resulting bond lengths collapse to:
   $$\|X_0 - \hat{X}_2\|_2 = \frac{\ell_0}{2} = 0.50, \qquad \|X_1 - \hat{X}_2\|_2 = \frac{\ell_0}{2} = 0.50$$
   This represents a severe bond residual $|0.50 - 1.00| = 0.50$, exceeding the physical tolerance threshold $\epsilon_{\text{tol}} = 0.15$ by $333\%$.
2. **Contextual Distinction:** In this 3-node triangular motif, all three edges are active ($C_{01}=1, C_{02}=1, C_{12}=1$), so the midpoint $(0.5, 0.0)$ is physically invalid because of **active bond contraction** rather than non-bonded steric clashing. In open 2-bond paths (e.g. 0-2-1 with no edge between 0 and 1), the midpoint additionally violates the non-bonded steric exclusion ($d_{01} < d_{\min}$).
3. **Scientific Framing as a Falsifiable Hypothesis:**  
   This example rigorously demonstrates why *one-step point-estimate generation* ($\hat{X}_0 = \mathbb{E}[X_0 \mid X_1, C_0]$) cuts across non-convex isomer manifolds into unphysical interior chords. However, a multi-step stochastic diffusion sampler can break spatial symmetry over multiple reverse steps as intermediate noise contracts. Rather than presuming cascade failure in advance, we formulate this as a central testable hypothesis: *Can multi-step sequential cascades ($C \to X$) resolve geometric isomerisms through intermediate stochastic steps, or does early discrete lock-in bias continuous trajectories toward collapsed chord midpoints?*

---

### G. Forward Diffusion Corruption Dynamics on Geometric Graphs

![Figure 27: Forward Diffusion Corruption Dynamics on Geometric Graphs](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig27_dataset_c_forward_diffusion_corruption.png)

*Figure 27: Progressive forward diffusion corruption of a Cycle-Rich graph across timesteps $t \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$, tracking active bond residual explosion and differential modality noise schedules.*

#### 1. Mathematical Formulation of Joint Graph Corruption
The forward corruption kernel factorizes conditionally across continuous coordinates $X \in \mathbb{R}^{5 \times 2}$ and discrete edge tokens $C \in \{0, 1\}^{10}$:
$$q(C_t, X_t \mid C_0, X_0) = q(C_t \mid C_0) \cdot q(X_t \mid X_0)$$
where:
- **Continuous VP Gaussian Kernel:**
  $$q(X_t \mid X_0) = \mathcal{N}\left(X_t; \alpha_t X_0, \sigma_t^2 I_{10}\right), \qquad \alpha_t = \cos\left(\frac{\pi}{2} t\right), \quad \sigma_t = \sin\left(\frac{\pi}{2} t\right)$$
- **Discrete Absorbing Masking Kernel:**
  $$q(C_{t, ij} \mid C_{0, ij}) = \beta_t \delta_{C_{0, ij}} + (1 - \beta_t) \delta_M, \qquad \beta_t = (1 - t)^\gamma, \quad \gamma = 1.0$$
  where $M = -1$ is the absorbing mask token indicating an unknown edge state.

#### 2. Empirical Corruption Dynamics & The "Tolerance Exit" Boundary
- **Visual Snapshots Across Timestep $t$:**
  - $t = 0.00$: Clean ground-truth graph. Coordinates sharp, bond lengths $\ell_0 = 1.00$ (blue edges), 0/10 edges masked.
  - $t = 0.25$: Continuous thermal jitter pushes coordinates ($\sigma_t = 0.38$); 5/10 edges are masked (dashed amber tokens labeled `?`).
  - $t = 0.50$: Coordinate drift stretches bonds; 8/10 edges masked. Graph structure is largely uncertain.
  - $t = 0.75$: Severe spatial dispersion; 7–9 edges masked.
  - $t = 1.00$: Uninformative prior. Node coordinates are pure isotropic Gaussian noise $X_1 \sim \mathcal{N}(0, I_2)$, and 100% of edges are masked ($C_t = M$).
- **The "Tolerance Exit" Boundary ($t \approx 0.10$):**  
  As quantified in Panel (f), the mean active bond length residual $|\|X_{t, i} - X_{t, j}\|_2 - 1.0|$ starts at $0.004$ at $t=0.00$ and crosses the physical tolerance threshold $\epsilon_{\text{tol}} = 0.15$ at **$t \approx 0.10$**. Beyond $t = 0.10$, intermediate noisy graphs violate physical constraints, reaching mean residual $> 0.65$ at $t = 0.50$ and $> 0.95$ at $t = 1.00$.
- **Critical Theoretical Takeaway:** Reverse diffusion models must operate on and steer through non-physical, constraint-violating intermediate states for over $90\%$ of the reverse trajectory ($t \in [0.10, 1.00]$). Physical validity is strictly an emergent terminal boundary condition.

---

### H. Pairwise Distance Matrices & Topological Compactness

![Figure 28: Pairwise Distance Matrices and Topological Compactness](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig28_dataset_c_distance_matrices_and_spatial_compactness.png)

*Figure 28: Composite Adjacency-Distance matrices (lower triangle: Adjacency $A_{ij} \in \{0, 1\}$, upper triangle: Euclidean Distance $D_{ij}$), joint density separation, and Radius of Gyration ($R_g$) by structural family.*

#### 1. The Composite Matrix Representation (Panels a1–a3)
Each graph observation is fully characterized by its discrete Adjacency Matrix $A \in \{0, 1\}^{5 \times 5}$ and continuous Euclidean Distance Matrix $D \in \mathbb{R}^{5 \times 5}$ where $D_{ij} = \|X_i - X_j\|_2$.
Panels (a1–a3) plot composite matrices where:
- **Lower Triangle ($i > j$):** Binary discrete edge connectivity $A_{ij} \in \{0, 1\}$.
- **Upper Triangle ($i < j$):** Continuous spatial distance $D_{ij}$ in Euclidean distance units.
- **Relational Filter Property:** Across Chain, Tree, and Cycle-Rich graphs, an active discrete edge ($A_{ij}=1$, lower triangle) maps strictly to near-unit spatial distance ($D_{ij} \in [0.9, 1.1]$, upper triangle). Inactive pairs ($A_{ij}=0$) span distances from $1.2$ to $3.3$, verifying that discrete topology acts as an exact spatial filter on continuous Euclidean distance geometry.

#### 2. Paired Support vs. Factorization Collapse (Panels b & c)
- **Paired Physical Law ($\rho = 1.0$):** Panel (b) reveals two disjoint distributions with a wide steric separation gap:
  - Active bonds ($C_{ij} = 1$, blue): Delta-like concentration at distance $1.00 \pm 0.05$ (100% within tolerance).
  - Non-bonded pairs ($C_{ij} = 0$, purple): Smooth distribution strictly bounded below by the steric exclusion cutoff $d_{\min} = 0.60$ (mean $1.64$, reaching up to $3.8$).
- **Decoupled Factorized Law ($\rho = 0.0$):** Panel (c) shows complete relational collapse when $C$ and $X$ are sampled independently from their marginals:
  - Active bonds (red) are scattered across all distances from $0.60$ to $3.5$, with $78.4\%$ violating the bond tolerance.
  - Spatially adjacent nodes have $C_{ij} = 0$, completely destroying cross-modal dependence.

#### 3. Topological Cyclicity vs. Spatial Compactness (Panel d)
The continuous **Radius of Gyration** measures the root-mean-square spatial extent of node coordinates from the graph centroid:
$$R_g = \sqrt{\frac{1}{N} \sum_{i=0}^{N-1} \|X_i - \bar{X}\|_2^2}, \qquad \bar{X} = \frac{1}{N} \sum_{i=0}^{N-1} X_i = (0, 0)$$
Empirical distributions over 4,000 graphs show marked differentiation by structural family:
- **Chain Graphs ($P_5$):** Mean $R_g = 1.28 \pm 0.28$ (spatially extended; maximum diameter 4 allows path to stretch out).
- **Random Spanning Trees:** Mean $R_g = 1.25 \pm 0.26$ (branching junctions slightly pull outer leaves inward).
- **Cycle-Rich Graphs:** Mean $R_g = 1.11 \pm 0.22$ (spatially most compact; closing chordal loops forces outer vertices to wrap around, compressing the overall spatial volume).
This proves that the Dataset C constructive generator successfully mirrors real-world polymer and molecular physics: increasing topological cyclicity induces physical spatial compaction.

---

### I. Conformational Diversity, Valence Bond Angles, and Conditioning Tasks

![Figure 31: Dataset C Conformational Diversity, Valence Bond Angles, and Conditioning Tasks](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig31_dataset_c_conformational_diversity_and_conditioning_tasks.png)

*Figure 31: Diagnostic empirical distributions of conformational flexibility and the asymmetric conditioning tasks. (a) 16 valid conformations overlaid under the $SE(2)$ canonical frame for the canonical chain $P_5$, star tree $K_{1,4}$, and cycle $C_5$, showing the continuous geometry manifold $p(X \mid C)$. (b) Valence bond-angle distributions $p(\theta_{ijk})$ across families, strictly bounded below by the steric cutoff $\theta_{\min} \approx 34.9^\circ$. (c) Non-bonded pairwise distance spectra ($C_{ij} = 0$) bounded below by $d_{\min} = 0.60$. (d) The 5-regime asymmetric training mixture $p(t_X, t_C)$ supporting unconditional joint sampling ($p(X, C)$), graph-conditioned geometry ($p(X \mid C)$), and geometry-conditioned topology ($p(C \mid X)$).*

#### 1. Fixed-Topology Conformation Ensembles (Panel a)
For any fixed discrete graph topology $C_0$, continuous Euclidean coordinates are not deterministic single points; they form a rich continuous conformation manifold $p(X \mid C_0)$:
- **Chain Graphs ($P_5$):** Overlaid conformations demonstrate wide flexible bendings—from fully extended linear paths to C-shaped arcs and folded S-curves—all maintaining active bond lengths $|\|X_i - X_j\| - 1.0| \le 0.15$ and non-edge clearances $\ge 0.60$.
- **Cayley Star Trees ($K_{1,4}$):** Leaves form an angular fan around central hub Node 0, spreading outward with angular breathing.
- **Cycle-Rich Graphs ($C_5$):** Closed pentagonal loops exhibit subtle planar conformation shifts while maintaining chordal closure.
- **Evaluation Implication:** In Task 2 ($p(X \mid C)$), models must reproduce this conformational ensemble spread rather than collapsing onto a single rigid shape.

#### 2. Valence Bond-Angle Spectra and Steric Cutoff (Panel b)
Valence bond angles $\theta_{ijk}$ between active adjacent bonds $(i, j)$ and $(k, j)$ sharing vertex $j$ reveal sharp physical boundaries:
- **Hard Steric Angle Cutoff:** For two unit-length bonds ($\ell_0 = 1.0$) separated by minimum non-bonded distance $d_{\min} = 0.60$, the theoretical minimum valence angle is:
  $$\theta_{\min} = 2 \arcsin\left(\frac{d_{\min}}{2 \ell_0}\right) = 2 \arcsin(0.30) \approx 34.92^\circ \quad (0.61 \text{ rad})$$
  Empirical measurements show that $100\%$ of valence angles across chains ($35.4^\circ\text{--}180.0^\circ$, mean $100.6^\circ$) and trees ($35.4^\circ\text{--}180.0^\circ$, mean $102.0^\circ$) strictly obey this geometric bound.
- **Cycle-Rich Peak:** Cycle graphs exhibit a prominent distribution peak around the regular pentagon interior angle $108.0^\circ$ ($1.88$ rad), reflecting regularized polygonal closure.

#### 3. Asymmetric Noise-Time Map & Conditioning Tasks (Panel d)
The 2D scatter of the training distribution $p(t_X, t_C)$ visually confirms that the model receives explicit gradient supervision across the entire operational space:
- The diagonal ray $t_X = t_C$ (40%) drives **Task 1: Unconditional Joint Generation ($p(X, C)$)**.
- The clean-category ray $t_C = 0.0$ (15%) drives **Task 2: Graph-Conditioned Geometry ($p(X \mid C)$)**.
- The clean-coordinate ray $t_X = 0.0$ (15%) drives **Task 3: Geometry-Conditioned Graph ($p(C \mid X)$)**.
- Boundary rays $t_X = 1.0$ and $t_C = 1.0$ (10%) support full-trajectory sequential cascades without inference distribution shift.

---

## 6. Scientific Questions, Physical Metrics & Architecture Progression

With the ground truth data generated, validated, and visually audited, Dataset C establishes an experimental protocol to test coordinated hybrid generation without conflating architecture, symmetry, or solver artifacts:

### A. Core Falsifiable Hypotheses
> Revised 2026-11-15: H1 and H4 are tested within E1 (§8.4). H2 is not run, and H3 is conditional (E5). The primary hypotheses are now H5–H7 below.

1. **Hypothesis 1 (Relational Factorization Lag):**  
   Does parallel factorized reverse sampling produce elevated whole-graph invalidity and phantom edges at low step budgets ($N \in \{1, 2, 4\}$) compared to sequential cascades at matched NFEs?
2. **Hypothesis 2 (Architectural Relational Representation):**  
   Does a relational node-edge Transformer outperform a flat MLP on bond residual minimization at matched parameter budgets?
3. **Hypothesis 3 (Geometric Equivariance vs. Symmetry Tracking):**  
   Can standard non-equivariant architectures learn to resolve rotational multimodality in centered coordinates, or does an $E(2)$-equivariant network provide higher whole-graph validity?
4. **Hypothesis 4 (Multistep Stochastic Symmetry Breaking):**  
   Does multi-step stochastic sampling break spatial isomerism symmetry in planar graphs, or does the sequential cascade ($C \to X$) exhibit residual chord midpoint collapse?
5. **Hypothesis 5 (Dispersion calibration, P1):** Does the learned denoiser under-disperse conformations (CDR) beyond the posterior-mean oracle, and does that worsen with N, as in B?
6. **Hypothesis 6 (Loss balance, P1):** Does λ_edge trade topology sharpness against conformational dispersion?
7. **Hypothesis 7 (Support cost, P2):** Does training for all conditionals degrade unconditional fidelity, when isolated as a single variable?

### B. Supported Generation Tasks

To benchmark hybrid generative modeling across all relevant conditioning regimes, Dataset C explicitly formalizes three complementary generation tasks:

1. **Task 1: Unconditional Joint Generation ($p(X, C)$):**
   - *Setup:* Generation initiates from pure continuous noise $X_1 \sim \mathcal{N}(0, I_{5 \times 2})$ (projected onto the centered subspace $\mathcal{S}_0$) and pure discrete mask state $C_1 = [\text{MASK}]^{10}$.
   - *Target:* Synthesize both a valid graph topology $C_0$ and compatible continuous coordinates $X_0$ simultaneously satisfying all physical bond constraints and steric exclusions.
   - *Benchmark Focus:* Tests whether the reverse sampler avoids factorized coordination collapse and prevents phantom edges across spatial voids.

2. **Task 2: Graph-Conditioned Geometry Generation ($p(X \mid C)$):**
   - *Setup:* A discrete graph topology $C_0$ is held fixed (e.g., canonical chain $P_5$, Cayley star $K_{1,4}$, or cycle $C_5$), while continuous coordinates $X$ are reverse-diffused from pure noise $X_1 \sim \mathcal{N}(0, I_{5 \times 2})$ conditioned on clean $C_0$.
   - *Target:* Sample physically valid 2D coordinates obeying all active edges in $C_0$ and steric separation on non-edges.
   - *Benchmark Focus:* **Conformational Diversity.** Tests whether the model produces the full ensemble of valid 2D conformations (measuring bond-angle distributions and spatial dispersion) rather than collapsing onto a single rigid, deterministic shape.

3. **Task 3: Geometry-Conditioned Graph Generation ($p(C \mid X)$):**
   - *Setup:* Continuous coordinates $X_0$ are held fixed, while discrete edge tokens $C$ are reverse-diffused from $[\text{MASK}]^{10}$ conditioned on clean $X_0$.
   - *Target:* Predict compatible graph topologies $C_0$ matching the spatial geometry.
   - *Benchmark Focus:* **Categorical Uncertainty & Ambiguity Preservation.** In 2D geometry, multiple valid topologies can be compatible with a given configuration of node positions. Tests whether the discrete classifier captures multimodal uncertainty rather than artificially over-committing to a single graph.

---

### C. Comprehensive Evaluation Metric Suite

| Metric | Mathematical Formulation | Evaluation Purpose | Criticality |
| :--- | :--- | :--- | :--- |
| **Whole-Graph Validity** | $\operatorname{ValidGraph}(C,X) = \mathbf 1 \left[ \max_{(i,j)\in E} \left\lvert\|X_i-X_j\|-\ell_0\right\rvert \le\epsilon_{\mathrm{tol}} \right] \cdot \mathbf 1 \left[ \min_{(i,j)\notin E} \|X_i-X_j\|\ge d_{\min} \right]$ | Strict all-constraint satisfaction per graph | **Primary Benchmark Target** |
| **Max Edge-Length Residual** | $\max_{(i,j) \in E} \lvert\|X_i - X_j\|_2 - \ell_0\rvert$ | Detects worst-case bond violation per sample | High |
| **Mean Edge-Length Residual** | $\frac{1}{\lvert E \rvert} \sum_{(i,j) \in E} \lvert\|X_i - X_j\|_2 - \ell_0\rvert$ | Measures average active bond precision | Standard |
| **Non-Bonded Collision Rate** | $\frac{1}{\binom{N}{2}-\lvert E \rvert} \sum_{(i,j) \notin E} \mathbf{1}[\|X_i - X_j\|_2 < d_{\min}]$ | Quantifies steric overlap violations | High |
| **Relational Pair-Distance $p(C_{ij}, D_{ij})$** | 2D joint density / contingency between edge bit and distance | Direct relational analogue of Dataset A quadrant tables | High |
| **Graph Topology TV** | $\frac{1}{2} \sum_{C} \lvert p_{\text{gen}}(C) - p_{\text{ref}}(C)\rvert$ | Detects discrete mode mismatch against $p_{\text{ref}}(C)$ | Standard |
| **Family & Cycle Coverage** | Proportions across Chains ($\lvert E \rvert=4$), Trees ($\lvert E \rvert=4$), Cycles ($\lvert E \rvert \in \{5, 6\}$) | Catches evasion via easy acyclic graphs | High |
| **Bond-Angle Discrepancy** | $\mathcal{W}_1\left(p_{\text{gen}}(\theta_{ijk}), p_{\text{ref}}(\theta_{ijk})\right)$ for adjacent edges | Validates conformational realism of valence angles | **Critical for $p(X \mid C)$** |
| **Non-Edge Pairwise Dispersion** | Distribution distance on $\|X_i - X_j\|_2$ for $C_{ij} = 0$ | Measures spatial breathing across non-bonded nodes | High |
| **Fixed-Topology Conformation Spread** | Mean pairwise RMSD across samples for fixed $P_5, K_{1,4}, C_5$ after $SE(2)$ alignment | Guards against mode collapse to a single rigid shape | **Critical for $p(X \mid C)$** |
| **Continuous Geometry Sliced $W_1$** | 100-projection Sliced Wasserstein distance on coordinates | Evaluates continuous marginal distribution fidelity | Standard |

*Evaluation Protocol for Dependence Sweep ($\rho$):*  
- At $\rho = 1.0$, generated graphs are compared against the paired physical reference (target whole-graph validity $100\%$).
- At $\rho = 0.0$, generated graphs are evaluated against the decoupled reference distribution. The goal is to match the reference uncoupled statistics, not to satisfy physical bond constraints.

---

### D. Controlled Three-Baseline Architecture Progression

Rather than jumping prematurely to an over-parameterized model, Dataset C specifies a three-tier architecture progression:
1. **Baseline A — Flat Hybrid MLP (Immediate Pilot):**  
   Concatenates 10 binary edge states and 10 continuous coordinates into a 20-dimensional input. Serves as a capacity-controlled, non-relational baseline with zero graph inductive bias and no geometric equivariance.
2. **Baseline B — Relational Hybrid Transformer:**  
   Employs 5 node tokens and 10 edge tokens with bidirectional node-edge attention and dual-modality noise-time conditioning. Tests the benefit of relational inductive bias.
3. **Baseline C — $E(2)$-Equivariant Graph Denoiser (EGNN):**  
   Updates continuous coordinates along relative displacement vectors $(X_i - X_j)$ and predicts edge logits from invariant distances $\|X_i - X_j\|^2$. Evaluated on centered coordinates to test whether geometric symmetry is essential.

All architectures will be evaluated under the strict Iso-NFE protocol, comparing parallel factorized sampling ($2N$ steps) against within-step micro-cascades ($N$ steps) and full-trajectory cascades at matched NFEs.

---

### E. Deliberate Exclusion of Autoregressive / Sequential Graph Construction

We explicitly **exclude** sequential node-by-node or edge-by-edge autoregressive graph construction (e.g. $X_1 \to C_{12} \to X_2 \to C_{23} \dots$) from Dataset C:
- *Confounding Node Ordering:* For $N=5$ labeled nodes, there are $5! = 120$ arbitrary permutation sequences. Introducing sequential generation forces the model to solve two confounded problems simultaneously: (1) cross-modal topology-geometry coordination, and (2) arbitrary node/edge ordering heuristics.
- *Scientific Focus of Dataset C:* Dataset C is designed specifically to test **static, all-at-once relational and geometric constraint satisfaction**.
- *Temporal Separation:* Sequential dependencies, causal ordering, and multi-step error accumulation are explicitly isolated and investigated in **Dataset D**.

---

## 7. Modeling Insights & Architectural Guidelines for Dataset C

From our mathematical formulation, ground-truth generator implementation, test suite verification, and empirical telemetry, we synthesize six foundational principles to guide the upcoming generative modeling phase:

```mermaid
flowchart TD
    subgraph G1["1. Geometric Symmetry & Gauge"]
        SE2["SE(2) Canonicalization"] --> Pinned["Pins Node 0 at (0,0), Node 1 on +x, Node 2 in y >= 0\nPrevents Rotational Orbit Averaging to Origin"]
    end

    subgraph G2["2. Relational Asymmetry"]
        Rel["Pairwise Edges vs Node Coordinates"] --> RelArch["Edges C_ij in {0,1}^10 on pairs (i, j)\nCoordinates X_i in R^2 on nodes i\nRequires Relational Cross-Attention / Message Passing"]
    end

    subgraph G3["3. Sampling Evaluation & Falsification"]
        IsoNFE["Iso-NFE Protocol"] --> FairEval["Compare Parallel (2N steps) vs Sequential (N steps)\nIsolates Coordination Bottlenecks from Step-Size Artifacts"]
    end

    G1 --> JointModel["Hybrid Graph Denoiser Architecture"]
    G2 --> JointModel
    G3 --> JointModel
```

### 7.1 Coordinate Gauge Hierarchy, Symmetries, and Forward Noise
- **Hierarchy of Coordinate Symmetries:**
  1. **Translation Quotient (Centroid Centering):** Enforcing $\sum_{i=1}^5 X_i = 0$ removes $T(2)$ translational drift while preserving full $O(2)$ rotational and reflectional freedom.
  2. **Orientation Canonicalization ($SO(2)$):** Aligning the vector $(X_1 - X_0)$ along the positive $x$-axis fixes continuous rotations without modifying geometric chirality.
  3. **Reflection Canonicalization ($O(2) \setminus SO(2)$):** Enforcing $y_2 \ge 0$ identifies mirror-image configurations. *Caution:* Reflection is not part of $SE(2)$ (which preserves orientation); reflection canonicalization eliminates geometric handedness and removes one of the reflected isomer states from the target support.
- **Centered Subspace Consistency Across the Entire Pipeline:**
  To guarantee that generative sampling never introduces spurious translational drift, the centered subspace $\mathcal{S}_0 = \{X \in \mathbb{R}^{N \times 2} : \sum_i X_i = 0\}$ is enforced consistently across all operations:
  1. **Subspace-Projected Forward Noise:**
     $$\tilde{\epsilon}_i = \epsilon_i - \frac{1}{N}\sum_{j=1}^N \epsilon_j, \qquad X_t = \alpha_t X_0 + \sigma_t \tilde{\epsilon}$$
     guarantees $\sum_{i=1}^N X_{t, i} = 0$ identically $\forall t \in [0, 1]$.
  2. **Terminal Gaussian Prior Centering:**
     Sampling from the prior at $t=1.0$ draws $X_1 \sim \mathcal{N}(0, I_{N \times 2})$ and projects out the centroid: $\tilde{X}_1 = X_1 - \frac{1}{N}\sum_j X_{1, j}$. This ensures the reverse trajectory originates strictly within $\mathcal{S}_0$.
  3. **Reverse Step Centering Invariance:**
     Every reverse posterior update $X_s = \mu_s(X_t, \hat{X}_0) + \sqrt{\sigma_{s|t}^2} \tilde{\eta}$ maintains $\sum_i X_{s, i} = 0$, provided $\hat{X}_0$ is centered and the injected stochastic noise $\tilde{\eta}$ is projected onto $\mathcal{S}_0$.
  4. **Score-Matching Denoising Target:**
     Tweedie's formula yields $\nabla_{X_t} \log q_t(X_t \mid X_0) = -\frac{\tilde{\epsilon}}{\sigma_t}$. The continuous loss target is strictly the **projected** noise $\tilde{\epsilon}$ (or centered $X_0$). Any component along the translation mode $\mathbf{1} \otimes v$ has zero inner product with $\tilde{\epsilon}$, ensuring gradient updates lie entirely in the tangent space of $\mathcal{S}_0$.
- **Target Reference Topology Distribution $p_{\text{ref}}(C)$:**  
  Across 10,000 reference observations, 545 distinct topologies are represented (out of the 549 valid graphs in the support), with empirical topology entropy $H(C) = 8.138$ bits (out of theoretical maximum $\log_2(549) = 9.101$ bits). The empirical frequencies $p_{\text{ref}}(C)$ in `data/dataset_C/reference.npz` absorb the geometry optimizer's rejection bias and serve as the frozen ground-truth target for Total Variation and KL evaluation.
- **Reframing Rotational Averaging as an Empirical Question:**
  The conditional expectation $\mathbb{E}[X_0 \mid X_t, C_t]$ does not inherently collapse coordinates to zero at intermediate timesteps, because noisy intermediate states $X_t$ break rotational symmetry and supply orientation cues. Collapse to the origin occurs specifically when predicting clean coordinates from uninformative terminal noise ($t=1.0$). Rather than presuming non-equivariant networks must fail, we test: *Can standard non-equivariant architectures learn to resolve rotational multimodality across multi-step reverse trajectories, or do equivariant backbones provide necessary structural inductive bias?*

> End of part 2 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-3-of-4.md
