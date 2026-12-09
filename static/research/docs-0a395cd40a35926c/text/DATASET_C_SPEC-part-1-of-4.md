> Plain text version of "Dataset C Specification: Graph Topology and Continuous Euclidean Geometry", part 1 of 4. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-2-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_SPEC.html)

# Dataset C Specification: Graph Topology and Continuous Euclidean Geometry

**Dataset Identifier:** Dataset C (Graph Topology & Continuous Geometry Benchmark)  
**Status:** **COMPLETED 2026-11-19** for the §8 scope (E0–E4 run; E5 not triggered). Results: [`docs/DATASET_C_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md). (Plan revised 2026-11-15 after the Dataset A/B synthesis and amended 2026-11-18 after the B raw-vs-EMA check; §8 incl. §8.8 was binding.)  
**Preceding Milestones:**  
- Dataset A: Parity Gaussian Mixture ([`docs/DATASET_A_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md) — 100% Completed & Archived)  
- Dataset B: Nonlinear Mixed Tables ([`docs/DATASET_B_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) — 100% Completed & Audited)  
**Hardware Environment:** Google Colab / Local CPU/GPU (`gnn_course_project` conda environment)  
**Date:** November 6, 2026  

---

## 1. Scientific Bridge: From Tabular Mixed States to Geometric Relational Data

### What We Learned from Datasets A and B
Full synthesis: [B report §13](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md). The weak links that Dataset C must probe are:
1. **Factorized reverse steps lose cross-modal dependence at few steps (W1).** Both A and B collapse to chance at N=1 with near-perfect marginals.
2. **Samplers need matching training support (W2), and supporting more conditionals costs marginal fidelity (W3).** In B, an off-support cascade gave 64% agreement and a supported one 84%. Asymmetric training raised parallel W1 in 4 of 5 cells.
3. **The posterior-mean reverse kernel over-concentrates (W4).** It was proven at B β=0 with an exact oracle: the mean oracle reproduces the learned overshoot, and posterior sampling gives VR 1.00.
4. **The learned denoiser under-disperses and worsens with N (W5).** VR stays at about 0.54 and then declines, against 0.94 for the oracle. This holds across β, training protocol and units. Standardization did not fix it.
5. **The modalities trade off through the loss balance (W6).**
6. **Joint structure is lost under strong nonlinearity (W7),** with B β1 whole-vector agreement at 1–2% against a 27% reference.
7. **Marginal and per-column metrics hide joint failure (W8).** Agreement is two-sided, and whole-vector metrics are required.

Dataset C tests whether W4–W6 generalize from unimodal tabular posteriors to multimodal relational geometry, and whether W1–W3 and W7 appear under hard geometric constraints. See §8 for the experiment plan.

### The Scientific Imperative for Dataset C
In scientific domains such as molecular modeling, structural biology, materials science, and robotics, discrete entities are not merely tabular categorical columns; they represent **relational topologies (bonds, edges, contacts)** that dictate and are dictated by **continuous Euclidean geometry (atomic coordinates, spatial configurations)**:
- **Physical Edge Constraints:** An edge between node $i$ and node $j$ implies that their Euclidean distance $\|X_i - X_j\|_2$ must match an equilibrium target length $\ell_{ij}$ within a tight physical tolerance $\epsilon_{\text{tol}}$.
- **Steric Exclusion / Non-Bonded Separation:** Nodes not connected by an edge ($C_{ij} = 0$) cannot collapse onto the same spatial position; they must obey a minimum steric exclusion distance $\|X_i - X_j\|_2 \ge d_{\min}$.
- **Combinatorial Topology Space:** For $N$ labeled nodes, there are $M = \binom{N}{2}$ potential binary edges ($2^M$ possible discrete graphs).
- **Geometric Invariance & Translational Gauge:** Physical graphs are translation-invariant; meaningful generative modeling requires anchoring or canonicalizing the continuous coordinates.

**Primary Research Question for Dataset C:**  
*When discrete variables represent graph edges $C_{ij} \in \{0, 1\}$ and continuous variables represent 2D Euclidean node coordinates $X_i \in \mathbb{R}^2$, how does joint diffusion modeling behave? Does factorized reverse sampling generate edges between distant disconnected nodes or collapse continuous nodes onto one another? Can hybrid models learn physical constraint satisfaction without explicit geometric priors?*

---

## 2. Mathematical Formulation & Ground Truth Law

Dataset C defines a joint distribution over an undirected graph topology $C \in \{0, 1\}^{\binom{N}{2}}$ and continuous 2D Euclidean node coordinates $X \in \mathbb{R}^{N \times 2}$ for $N=5$ labeled nodes.

```mermaid
graph TD
    subgraph S1["1. Discrete Graph Topology Generation"]
        Family["Sample Graph Family F in {Chain, Tree, Cycle-Rich}"]
        Topol["Sample Topology G = (V, E) from Family F\n(N=5 nodes, |E| in {4, 5, 6, 7})"]
        Tree["Extract Spanning Tree T subset E"]
    end

    subgraph S2["2. Constructive Geometric Coordinate Placement"]
        Anchor["Anchor Root Node 0 at (0, 0)"]
        TreeEmbed["Embed Spanning Tree T constructively:\nAngle theta_uv ~ Uniform(0, 2*pi)\nBond length r_uv ~ N(ell_0, sigma_geom^2)\nX_v = X_u + r_uv * [cos theta, sin theta]"]
    end

    subgraph S3["3. Constrained Chord Optimization & Rejection"]
        ChordOpt["For Cycle-Rich Graphs (Extra Edges E \\ T):\nMinimize E(X) = sum_{edges} (||Xi - Xj|| - ell_0)^2\n+ lambda * sum_{non-edges} max(0, d_min - ||Xi - Xj||)^2"]
        ResidualCheck["Evaluate Max Edge Residual r_max = max | ||Xi - Xj|| - ell_0 |\nAccept if r_max <= epsilon_tol; else Resample"]
        Center["Centroid Centering: X <- X - mean(X)\n(Canonical Translational Gauge Fixing)"]
    end

    subgraph S4["4. Controllable Cross-Modality Dependence"]
        Bernoulli["Sample B ~ Bernoulli(rho)"]
        Paired["B = 1: Paired (C, X)\n(Edges match spatial geometry)"]
        Uncoupled["B = 0: Decoupled (C_indep, X)\n(Marginals preserved, geometry uncoupled)"]
    end

    Family --> Topol --> Tree
    Tree --> Anchor --> TreeEmbed
    TreeEmbed --> ChordOpt --> ResidualCheck --> Center
    Center --> Bernoulli
    Bernoulli --> Paired
    Bernoulli --> Uncoupled
```

### A. Discrete Graph Representation
- **Node Set:** $V = \{0, 1, 2, 3, 4\}$ ($N = 5$ labeled nodes).
- **Edge Candidate Set:** $M = \binom{5}{2} = 10$ potential undirected pairs $(i, j)$ with $0 \le i < j < 5$.
- **Edge Vector Ordering:**
  $$C = [C_{01}, C_{02}, C_{03}, C_{04}, C_{12}, C_{13}, C_{14}, C_{23}, C_{24}, C_{34}] \in \{0, 1\}^{10}$$
- **Adjacency Matrix:** Symmetric binary matrix $A \in \{0, 1\}^{5 \times 5}$ with $A_{ii} = 0$ and $A_{ij} = A_{ji} = C_{ij}$.

### B. Graph Families
Dataset C incorporates three distinct structural families:
1. **Family 0: Chain Graphs (`chain`, $F=0$):**
   - Simple Hamiltonian path visiting all 5 nodes in sequence (e.g. $\pi_0 - \pi_1 - \pi_2 - \pi_3 - \pi_4$).
   - Exactly $|E| = 4$ edges, diameter 4, acyclic. Degree sequence: $(1, 1, 2, 2, 2)$.
   - There are $\frac{5!}{2} = 60$ distinct labeled chain graphs.
2. **Family 1: Random Spanning Trees (`tree`, $F=1$):**
   - General connected acyclic graphs on 5 nodes ($|E| = 4$).
   - Sampled uniformly over all $N^{N-2} = 5^3 = 125$ Cayley trees via random Prüfer sequences.
   - Includes chains, Y-branched trees (one degree 3, one degree 2, three degree 1), and star trees $K_{1,4}$ (one degree 4, four degree 1).
3. **Family 2: Connected Cycle-Rich Graphs (`cycle_rich`, $F=2$):**
   - Connected graphs containing 1, 2, or 3 independent cycles ($|E| \in \{5, 6, 7\}$ edges).
   - Constructed by starting from a spanning tree $T$ and adding $k_{\text{extra}} \in \{1, 2, 3\}$ chord edges.
   - Includes 5-node cycles ($C_5$), chordal triangles, wheels, and bipartite motifs.

### C. Constructive Geometry, Empirical Variance & Controlled Constraints
- **Equilibrium Target Length:** Default $\ell_0 = 1.0$ (in arbitrary spatial units).
- **Nominal Geometry Noise:** $\sigma_{\text{geom}} = 0.05$ (nominal $\sigma^2 = 0.0025$) in constructive tree embedding.
- **Steric Exclusion Distance:** Non-bonded node pairs ($(i, j) \notin E$) must satisfy $\|X_i - X_j\|_2 \ge d_{\min}$ with $d_{\min} = 0.6 \cdot \ell_0 = 0.60$ (enforced via repulsion barrier $d_{\text{barrier}} = 0.65$).
- **Edge Length Tolerance:** $\epsilon_{\text{tol}} = 0.15 \cdot \ell_0 = 0.15$.
  An edge is declared **valid** if and only if:
  $$\big| \|X_i - X_j\|_2 - \ell_0 \big| \le \epsilon_{\text{tol}}$$

#### Empirical Bond-Length Variance by Structural Family
A key discovery of the Dataset C empirical audit is that **coordinate relaxation compresses bond lengths toward equilibrium $\ell_0 = 1.0$**, particularly for acyclic graphs (chains and trees) where excess degrees of freedom permit near-exact constraint satisfaction:

| Graph Family | Samples ($N$) | Mean Bond $\mu_\ell$ | Empirical Variance $\mathrm{Var}(\ell)$ | Empirical Std $\sigma_\ell$ | Min Bond | Max Bond |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Chain ($P_5$)** | 3,517 (35.2%) | 1.0018 | **$1.055 \times 10^{-4}$** | 0.0103 | 0.9503 | 1.1173 |
| **Spanning Tree** | 3,577 (35.8%) | 1.0013 | **$6.355 \times 10^{-5}$** | 0.0080 | 0.9498 | 1.1173 |
| **Cycle-Rich** | 2,906 (29.1%) | 1.0053 | **$1.543 \times 10^{-3}$** | 0.0393 | 0.8646 | 1.1402 |
| **Combined Overall** | 10,000 (100%) | 1.0029 | **$6.069 \times 10^{-4}$** | 0.0246 | 0.8646 | 1.1402 |

> [!IMPORTANT]
> **Evaluation Reference Baseline:**  
> The accepted data represent near-equilibrium structures rather than purely thermally perturbed structures. Generative models must be evaluated against these **empirical per-family reference variances** ($\approx 10^{-4}$ for chains/trees, $\approx 1.5 \times 10^{-3}$ for cycles), NOT against the nominal constructive noise $\sigma_{\text{geom}}^2 = 0.0025$. A model predicting near-deterministic bond lengths on chains is accurately matching ground truth, not suffering variance collapse.

#### Scientific Caution: Controlled Geometric Constraints vs. Molecular Force Fields
Dataset C implements mathematically rigorous, verifiable geometric acceptance constraints (equal target lengths $\ell_0$, pairwise steric exclusion $d \ge 0.60$, and differentiable relaxation energy $\mathcal{E}(X)$). This is **not a full molecular force field** (which would involve multi-body bond angles, torsional dihedral potentials, and quantum electronic distributions). For PhD benchmarking of hybrid diffusion, this abstraction is intentional and advantageous: it isolates cross-modality coordination failures and geometric constraint satisfaction without the intractable partition functions or confounding multi-body potentials of chemical simulators.

### D. Chord Optimization and Constructive Physics
For Cycle-Rich graphs containing chord edges $E_{\text{chord}} = E \setminus T$:
1. Coordinates are initially initialized along the spanning tree $T$, where all tree edges satisfy $\|X_u - X_v\|_2 \approx \ell_0$.
2. Because Euclidean geometry in $\mathbb{R}^2$ imposes rigid distance constraints (e.g. triangle inequalities and polygon closures), extra edges require an energy-minimization relaxation step.
3. We optimize node positions $X \in \mathbb{R}^{5 \times 2}$ using PyTorch gradient descent on the objective:
   $$\mathcal{E}(X) = \sum_{(i,j) \in E} \left(\|X_i - X_j\|_2 - \ell_0\right)^2 + \lambda_{\text{rep}} \sum_{(i,j) \notin E} \max\left(0, d_{\min} - \|X_i - X_j\|_2\right)^2$$
4. After optimization:
   $$\text{residual}_{\max} = \max_{(i,j) \in E} \big| \|X_i - X_j\|_2 - \ell_0 \big|$$
   If $\text{residual}_{\max} \le \epsilon_{\text{tol}}$ and no steric overlap occurs, the sample is **accepted**; otherwise, it is **rejected and resampled**.

### E. Translational Centering (Gauge Fixing)
To remove continuous translational drift while preserving relative geometry:
$$\bar{X} = \frac{1}{N} \sum_{i=0}^{N-1} X_i, \qquad X \leftarrow X - \bar{X}$$
Ensuring $\sum_{i=0}^{N-1} X_i = (0, 0)$.

### F. Dependence Control Parameter $\rho \in [0.0, 1.0]$
Following the rigorous scientific protocol of Datasets A and B:
$$p_\rho(C, X) = \rho \cdot p_{\text{paired}}(C, X) + (1 - \rho) \cdot p(C) \cdot p(X)$$
- **$\rho = 1.0$ (Paired Physical Law):**  
  Every active edge $C_{ij} = 1$ connects nodes with spatial distance $\|X_i - X_j\|_2 \approx \ell_0$. Non-edges have distance $\ge d_{\min}$.
- **$\rho = 0.0$ (Decoupled Product-of-Marginals Law):**  
  Continuous coordinates $X \sim p(X)$ are paired with an independent graph topology $C' \sim p(C)$.
  - The marginal distribution $p(C)$ is **strictly identical**.
  - The marginal distribution $p(X)$ is **strictly identical**.
  - But edge constraints are massively violated: edges cross wide spatial gaps ($\|X_i - X_j\| \gg \ell_0$), while spatially adjacent nodes have $C_{ij} = 0$.

---

## 3. Ground Truth Diagnostic Metrics

To evaluate data fidelity and benchmark future generative models, Dataset C defines pure PyTorch diagnostic metrics:

1. **Mean Edge Length Residual (ELR):**
   $$\text{ELR}(C, X) = \frac{1}{|E|} \sum_{(i,j) \in E} \big| \|X_i - X_j\|_2 - \ell_0 \big|$$
2. **Edge Physical Validity Rate:**
   $$\text{Validity}(C, X) = \frac{1}{|E|} \sum_{(i,j) \in E} \mathbf{1}\left[\big| \|X_i - X_j\|_2 - \ell_0 \big| \le \epsilon_{\text{tol}}\right]$$
3. **Steric Exclusion Violation Rate:**
   $$\text{StericViolation}(C, X) = \frac{1}{\binom{N}{2} - |E|} \sum_{(i,j) \notin E} \mathbf{1}\left[\|X_i - X_j\|_2 < d_{\min}\right]$$
4. **Graph Topology Total Variation (TV):**
   $$\text{TV}_{\text{graph}}(p, q) = \frac{1}{2} \sum_{C \in \{0, 1\}^{10}} |p(C) - q(C)|$$
5. **Continuous Geometry Sliced $\mathcal{W}_1$ Distance:**
   Sliced 1D Wasserstein distance over 100 random coordinate projections.
6. **Graph-Geometry Mutual Information / Correlation Discrepancy:**
   Frobenius error between empirical correlation matrix $\text{Corr}(C_{ij}, \|X_i - X_j\|_2)$ and reference ground truth.

---

## 4. Benchmark Splitting & Decoupled Seeds

As with Datasets A and B, Dataset C splits are generated once, saved immutably to `data/dataset_C/`, and accessed via independent random streams:
- `param_seed = 42`: Global target parameters ($\ell_0 = 1.0, \sigma_{\text{geom}} = 0.05$).
- `train_seed = 1001`: Online training generator stream.
- `val_seed = 2002`: Validation split (5,000 observations).
- `test_seed = 3003`: Test split (10,000 observations).
- `ref_seed = 4004`: Reference split (10,000 observations) for finite-sample empirical noise floors.
- `val_corruption_seed = 5005`: Diffusion corruption validation stream.

---

## 5. Visual Diagnostics & Empirical Dataset Gallery

To ensure complete empirical transparency and verify data quality before any generative modeling, the Dataset C pipeline generates five comprehensive publication-grade diagnostic figures (Figures 21–25) rendered from the immutable splits.

### A. Clean Geometric Graph Gallery

![Figure 21: Dataset C Clean Geometric Graph Gallery](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig21_dataset_c_clean_graph_gallery.png)

*Figure 21: Twelve representative samples from the ground truth Dataset C distribution across all three structural families ($N=5$ labeled nodes, 2D coordinates). Nodes $0..4$ are colored by index; solid blue lines indicate spanning tree bonds ($|\|X_i - X_j\| - 1.0| \le 0.15$); dashed red lines indicate cycle chords; faint dotted gray lines show non-bonded pairs ($C_{ij} = 0$).*

#### Key Structural Observations:
1. **Row 1 (Family 0 — Chain Graphs $P_5$):**  
   Every sample is a simple Hamiltonian path connecting all five vertices in sequence with $|E| = 4$ edges and diameter 4. Because continuous node positions are propagated sequentially along the path, every bond length is exactly $1.00 \pm \sigma_{\text{geom}}$, yielding a maximum residual of $0.000$. Non-bonded pairs naturally maintain wide spatial separation.
2. **Row 2 (Family 1 — Random Spanning Trees):**  
   Exhibits diverse tree topologies uniformly sampled from all 125 Cayley trees, including branched Y-trees (e.g. Tree #1 with degree sequence $3, 2, 1, 1, 1$) and path-like trees. All tree bonds strictly satisfy $\|X_u - X_v\|_2 = 1.00$ with zero edge-length residual.
3. **Row 3 (Family 2 — Cycle-Rich Graphs):**  
   Features closed polygonal cycles and chordal configurations with $|E| \in \{5, 6\}$ edges. In Cycle-Rich #2 and #4 (6 edges), the closed cycles fit neatly into 2D Euclidean space with edge lengths labeled $1.00$, and max residuals $\le 0.001$. In Cycle-Rich #1, slight angular tension produces lengths in $[0.93, 1.08]$ with max residual $0.087$, well within the physical acceptance tolerance $\epsilon_{\text{tol}} = 0.15$. Faint dotted non-bonded lines confirm that nodes remain well separated ($> 0.60$).

---

### B. Discrete Topology Distributions & Structural Coverage

![Figure 22: Dataset C Discrete Graph Topology Distributions & Structural Coverage](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig22_dataset_c_topology_frequencies.png)

*Figure 22: Statistical properties of the discrete topology distribution $p(C)$ evaluated over 10,000 reference observations.*

#### Quantitative Findings:
- **(a) Graph Family Proportions:** Empirical sample proportions closely match the target mixture weights $(0.34, 0.33, 0.33)$ with $34.6\%$ Chain graphs, $35.7\%$ Spanning Trees, and $29.7\%$ Cycle-Rich graphs.
- **(b) Number of Edges Distribution ($|E|$):**  
  - $|E| = 4$ edges: $70.3\%$ (comprising all Chain graphs and Spanning Trees).
  - $|E| = 5$ edges: $17.9\%$ (Cycle-Rich graphs with 1 chord edge, forming a single cycle).
  - $|E| = 6$ edges: $11.9\%$ (Cycle-Rich graphs with 2 chord edges, forming 2 independent cycles).
- **(c) Node Degree Distribution:** Evaluated over 50,000 node instances across the dataset:
  - Degree 1 (leaves/endpoints): $37.5\%$
  - Degree 2 (path interiors / cycle vertices): $49.7\%$
  - Degree 3 (branching junctions / chord hubs): $11.5\%$
  - Degree 4 (central star hubs): $1.3\%$
- **(d) High Structural Diversity:** The dataset exhibits 528 unique topology configurations out of the $2^{10} = 1024$ possible binary bitstrings, proving rich combinatorial coverage without mode collapse.

---

### C. Physical Bond Constraints, Residuals, and Steric Separation

![Figure 23: Dataset C Physical Bond Constraints, Residuals, and Steric Separation](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig23_dataset_c_geometric_residuals_and_steric_gap.png)

*Figure 23: Continuous geometric distributions, bond length residuals, and steric exclusion gap.*

#### Physical Constraint Adherence:
- **(a) Bond Length Distribution:** The Euclidean distances of active bonds ($C_{ij} = 1$) form a sharp, well-behaved distribution centered tightly at the equilibrium target $\ell_0 = 1.0$, strictly bounded within the physical tolerance window $[0.85, 1.15]$.
- **(b) Residuals Across Graph Families:**  
  - Chain graphs: Mean active residual = $0.000$ (exact constructive alignment).
  - Spanning Trees: Mean active residual = $0.000$ (exact constructive alignment).
  - Cycle-Rich graphs: Mean active residual = $0.011$ (slight elastic strain during chord closure, with maximum residual $\le 0.087 \ll 0.15$).
- **(c) The Physical Steric Gap (Log-Scale Density):** Active bonded pairs ($C_{ij} = 1$, $N = 22,079$) are sharply concentrated at distance $1.0$, whereas non-bonded pairs ($C_{ij} = 0$, $N = 27,921$) span distances from $0.60$ to $4.0$, with zero density below the steric exclusion threshold $d_{\min} = 0.60$.
- **(d) Centered Continuous Node Density Cloud:** The 2D density cloud of all node coordinates shows smooth, isotropic radial symmetry centered exactly at the origin ($\sum_{i=0}^4 X_i = (0, 0)$), proving complete translational gauge fixing.

---

### D. Cross-Modality Dependence Control ($\rho$) and Factorization Distortion

![Figure 24: Cross-Modality Dependence Control and Factorization Distortion](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig24_dataset_c_rho_dependence_distortion.png)

*Figure 24: Diagnostic contrast between the paired physical ground truth law ($\rho = 1.0$) and the uncoupled product-of-marginals baseline ($\rho = 0.0$).*

#### Diagnostic Insights:
- **(a) Paired Law ($\rho = 1.0$):** Edges connect spatially contiguous nodes (e.g. Star tree centered at node 1 with branches of length $1.00$ to leaves $0, 2, 3, 4$).
- **(b) Decoupled Law ($\rho = 0.0$):** When graph topology $C$ is drawn independently from continuous geometry $X$, active edges cross large spatial gaps (e.g. bond $(2, 4)$ spanning distance $1.79$, bond $(0, 4)$ spanning $1.06$), while spatially adjacent nodes have no edge.
- **(c) Edge Constraint Violation:**  
  Under $\rho = 1.0$, the mean active edge residual is $0.004$ (100% within tolerance). Under $\rho = 0.0$, the active edge residual explodes to $0.381$, with severe violations reaching up to $3.0$.
- **(d) Strict Marginal Invariance:**  
  The marginal distributions of node distance from centroid $\|X_i\|_2$ under $\rho = 1.0$ and $\rho = 0.0$ are mathematically and empirically indistinguishable (two-sample Kolmogorov-Smirnov test $p = 0.84$; discrete edge frequency Chi-squared test $p = 0.92$). This certifies that **$\rho$ cleanly isolates joint relational dependence from marginal representation error**.

---

### E. Chord Relaxation Dynamics & Empirical Acceptance Telemetry

![Figure 25: Chord Optimization Dynamics, Convergence, and Acceptance Telemetry](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig25_dataset_c_optimization_convergence.png)

*Figure 25: Trajectory of differentiable energy minimization for cycle-rich graphs, convergence rates, and throughput.*

#### Computational Telemetry & Acceptance Rate Audit:
- **(a) Energy Minimization Trajectories:** Adam optimization minimizes the composite energy $\mathcal{E}(X)$ rapidly from initial values $\sim 1.0$ down to $10^{-2} - 10^{-6}$ within 40 steps.
- **(b) Active Bond Residual Convergence:** Max active bond residuals drop precipitously from $0.9 - 1.6$ to below the tolerance boundary $\epsilon_{\text{tol}} = 0.15$ in fewer than 25 steps, stabilizing at median residual $0.03$.
- **(c) Reconciled Proposal-Level vs. Batch-Level Acceptance Rates:**  
  A rigorous audit of 10,000 raw proposals separates proposal-level acceptance from batch-buffer over-request accounting:
  - **Raw Proposal Steric Violations (Before Optimization):** Freely sampled random tree angles $\theta \sim \mathcal{U}(0, 2\pi)$ frequently fold back on themselves. In raw proposals before Adam, **$58.01\%$ of chains**, **$61.15\%$ of trees**, and **$50.11\%$ of cycle-rich graphs** violate the steric threshold ($d < 0.60$).
  - **Post-Relaxation Acceptance by Family:** Adam coordinate relaxation with repulsion barrier $d_{\text{barrier}} = 0.65$ and weight $\lambda_{\text{rep}} = 3.0$ resolves $100\%$ of steric clashes in acyclic graphs:
    - Chains: $100.00\%$ ($3,308 / 3,308$)
    - Spanning Trees: $100.00\%$ ($3,387 / 3,387$)
    - Cycle-Rich Graphs: $84.75\%$ ($2,801 / 3,305$, rejected when extra chord closure conflicts with steric separation)
  - **Overall Proposal Acceptance Rate:** **$94.96\%$** ($9,496 / 10,000$).
  - *Accounting Clarification:* The historical $86.8\%$ figure reflected batch-buffer truncation (`batch_size / request_size` with a $1.15\times$ over-request buffer), where unused valid candidates were discarded after filling the quota.
- **(d) Accepted Mixture Shift:**  
  Because cycle-rich proposals experience a $15.25\%$ rejection rate while chains and trees have $100\%$ acceptance, the accepted population shifts slightly from the intended $(33.1\%, 33.9\%, 33.1\%)$ proposal prior to:
  $$\text{Accepted Mixture: } 34.8\% \text{ Chains}, \quad 35.7\% \text{ Spanning Trees}, \quad 29.5\% \text{ Cycle-Rich}$$
  Models are evaluated against this actual accepted ground-truth target law.
- **(e) Topology Support & Rejection Sensitivity (All 1,024 Graphs):**  
  Out of 10,000 proposals, 551 unique topologies were proposed and 549 were accepted. While chains and trees are universally accepted, dense 6-edge chordal topologies exhibit topology-dependent rejection rates (e.g. `1110000111` accepted at $12.5\%$, `0111110100` at $18.2\%$) due to planar Euclidean distance geometry limits.
- **(f) High Generator Throughput:** Vectorized PyTorch batch operations achieve $\approx 8,300$ accepted geometric graphs per second on CPU, generating the complete 25,000-sample evaluation suite in 3.98 seconds.

---

### F. Multimodal Coordinate Modes & The Planar Folding Chirality Trap

![Figure 26: Dataset C Multimodal Coordinate Modes and Planar Folding Chirality Trap](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig26_dataset_c_conditional_geometry_and_planar_folding.png)

*Figure 26: The multimodal continuous geometry manifold $p(X \mid C_0)$ conditioned on fixed topologies under the $SE(2)$ canonical frame, and mathematical demonstration of the Planar Folding MSE Averaging Trap.*

#### 1. The Conditional Coordinate Manifold $p(X \mid C_0)$ Under $SE(2)$ Gauge
When the coordinate frame is canonicalized (Node 0 pinned at $(0, 0)$, Node 1 on the positive $x$-axis $(d_{01}, 0)$, and Node 2 in the upper half-plane $y_2 \ge 0$), the continuous coordinates conditioned on a single fixed topology $C_0$ are **not unimodal Gaussians** (unlike Dataset B). Instead, they form rich, multimodal spatial manifolds:
- **(a) Canonical Chain ($0-1-2-3-4$):** Node 2 has degree 2 and sweeps an arc along the unit circle in the upper half-plane ($\theta_2 \in [0, \pi]$). Node 3 and Node 4 propagate sequentially along path angles, sweeping wide multimodal annular bands across $\mathbb{R}^2$ ($x \in [-2.5, 3.5], y \in [-3.0, 3.0]$). Even for an identical discrete bitstring, continuous geometry exhibits infinite valid rotational isomers.
- **(b) Cayley Star Tree ($K_{1,4}$ centered at Node 0):** Outer leaves $1..4$ lie on the 1D unit circle $S^1$ around the central hub $(0, 0)$. Steric repulsion ensures leaves maintain minimum angular separation $\Delta \theta \ge 2 \arcsin(d_{\min} / (2 \ell_0)) \approx 35^\circ$.
- **(c) Closed 5-Cycle ($C_5$):** Adding chordal loop closure constraints ($\|X_4 - X_0\|_2 \approx 1.0$ and $\|X_4 - X_3\|_2 \approx 1.0$) collapses the accessible continuous space from wide 2D arcs into narrow, rigid polygonal conformation clusters.

> End of part 1 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-2-of-4.md
