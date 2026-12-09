> Plain text version of "Dataset D Specification: Alternating Sequential Continuous-Discrete Generation", part 1 of 2. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-2-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_SPEC.html)

# Dataset D Specification: Alternating Sequential Continuous-Discrete Generation

**Dataset Identifier:** Dataset D (Alternating Trajectory & Sequential Decision Benchmark)  
**Status:** **CLOSED 2026-11-23 after the oracle phase (no model trained).** Conclusion: [`DATASET_D_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_MILESTONE_REPORT.md); log `WRAPUP-20261123-D`. The rest of this document is kept unchanged as the record of what was planned. The successor dataset (action plans with amounts and anticipatory motion) is drafted in [`DATASET_E_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md). Original status: **PROPOSED SPECIFICATION & RESEARCH FORMULATION.** Revised 2026-11-20 after Dataset C: §9 is binding and supersedes conflicting statements in §§1–8. Generator implemented (§10). Plan completed 2026-11-22 (§9.7). **Next steps: §11.**  
**Preceding Milestones:**  
- Dataset A: Parity Gaussian Mixture ([`docs/DATASET_A_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md) — Completed & Archived)  
- Dataset B: Nonlinear Mixed Tables ([`docs/DATASET_B_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) — Completed & Audited)  
- Dataset C: Graph Topology & Geometry ([`docs/DATASET_C_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md) — Completed & independently verified; spec [`docs/DATASET_C_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-1-of-4.md))  
**Hardware Environment:** NUS SoC cluster (A100 / H100, see `docs/NUS_SOC_CLUSTER_GUIDE.md`); local CPU/MPS for pilots (`gnn_course_project` conda environment)  
**Date:** November 12, 2026  

---

## 1. Scientific Bridge: From Relational Graphs (C) to Causal Horizons (D)

Datasets C and D occupy fundamentally distinct, complementary positions in the hybrid diffusion research program:

| Dimension | Dataset C (Relational / Spatial) | Dataset D (Sequential / Temporal) |
| :--- | :--- | :--- |
| **Domain** | Labeled graphs and Euclidean node coordinates | Trajectory rollouts and discrete decision events |
| **Structure** | Static, all-at-once relational constraints | Multi-horizon alternating blocks: `CCC-D-CCC-D` |
| **Discrete State** | Graph topology $C \in \{0, 1\}^{\binom{N}{2}}$ (pairwise edges) | Categorical decisions $D_h \in \{0, \dots, K-1\}$ at event stages |
| **Continuous State** | Node spatial positions $X \in \mathbb{R}^{N \times 2}$ | Kinematic trajectory segments $X_{(h)} \in \mathbb{R}^{L \times d}$ |
| **Constraint Nature** | Bidirectional Euclidean distance bounds | Causal, time-directed state-decision feedback loops |
| **Primary Failure Tested** | Spatial inconsistency, phantom bonds, steric clashes | Incorrect decisions (Error A), uncoupled downstream motion (Error B), and long-range error accumulation |
| **Primary Comparison** | Parallel factorized vs. Sequential modality cascade | Joint diffusion vs. Autoregressive causal generation vs. Interleaved generation |

> [!IMPORTANT]
> **Experimental Separation:**  
> While Dataset C asks *"Can discrete and continuous variables agree under non-linear spatial and structural constraints?"*, Dataset D asks *"Can joint generative models preserve causal, directional dependencies across mixed sequences without accumulating autoregressive error or violating local state-decision consistency?"*

---

## 2. Refinement: Original Switching Dynamics vs. Proposed Alternating Sequence

### 2.1 The Original Formulation: Instantaneous Switching Linear Dynamical System
Originally, Dataset D was formulated as a classical Switching Linear Dynamical System (SLDS):
$$X_{t+1} = A_{D_t} X_t + b_{D_t} + \epsilon_t, \qquad D_{t+1} \sim p(D_{t+1} \mid X_{t+1}, D_t)$$
where at *every single timestep* $t=1, \dots, T$, a discrete movement mode $D_t \in \{0, 1, 2\}$ governed instantaneous velocity.

While this allowed two-way coupling, it treated discrete modes as continuous background indicators rather than discrete transition events, making it difficult to isolate decision consistency from continuous trajectory smoothing.

### 2.2 The Refined Formulation: Alternating Continuous–Discrete Blocks (`CCC-D-CCC-D`)
The refined Dataset D introduces an explicit multi-horizon alternating structure:
$$X_{1:L}^{(1)} \;\longrightarrow\; D_1 \;\longrightarrow\; X_{1:L}^{(2)} \;\longrightarrow\; D_2 \;\longrightarrow\; \dots \;\longrightarrow\; D_H \;\longrightarrow\; X_{1:L}^{(H+1)}$$
where continuous motion unfolds over segments of length $L$, punctuated by discrete decisions or events $D_h$.

```mermaid
flowchart LR
    subgraph H1["Horizon 1"]
        X1["Approach Trajectory X_1:L^(1)"] --> D1{"Decision D_1\n(e.g., Grasp Outcome)"}
    end
    subgraph H2["Horizon 2"]
        D1 --> X2["Subsequent Motion X_1:L^(2)\n(Payload Dynamics)"]
        X2 --> D2{"Decision D_2\n(e.g., Placement)"}
    end
    subgraph H3["Horizon 3"]
        D2 --> X3["Final Rollout X_1:L^(3)"]
    end
```

### 2.3 Comparison: Original vs. Refined Dataset D

| Aspect | Original Dataset D (SLDS) | Refined Dataset D (Alternating Sequence) |
| :--- | :--- | :--- |
| **Primary Focus** | Continuous switching motion dynamics | Sequential cross-modal generation & causal feedback |
| **Discrete Variables** | Movement modes active at every step | Discrete decisions, events, and mode switches |
| **Continuous Variables** | Positions and velocities | Extended trajectory segments ($L$ timesteps per block) |
| **Dependencies** | Instantaneous Markov transitions | Explicit $X_{\text{segment}} \to D \to X_{\text{next}}$ causal feedback |
| **Sequence Topology** | Dense $(X_t, D_t)_{t=1}^T$ pair sequence | Alternating block structure `CCC-D-CCC-D` |
| **Diagnostic Target** | Mode transition timing & dwell times | Decision validity (Error A) vs. Downstream fidelity (Error B) |
| **Algorithmic Question** | Trajectory diffusion vs. SLDS filters | Joint trajectory diffusion vs. Autoregressive rollouts |

---

## 3. Physical Grounding: The Robotic Manipulation Scenario

To provide unambiguous physical intuition, Dataset D is grounded in a canonical 2D robotic manipulation task across $H$ sequential stages:

### Stage 1: Continuous Approach & Grasp Decision
1. **Approach Motion:** The robot arm starts at $X_0$ and executes a continuous approach trajectory $X_{1:L}^{(1)} \in \mathbb{R}^{L \times 2}$ toward a target object located at $X_{\text{obj}} \in \mathbb{R}^2$.
2. **Discrete Grasp Decision $D_1 \in \{0, 1\}$:**  
   At the end of the approach trajectory, a grasp attempt occurs. The grasp outcome is physically conditioned on the terminal position $X_L^{(1)}$ and velocity $V_L^{(1)}$:
   $$p(D_1 = 1 \mid X_{1:L}^{(1)}) = \sigma\left( \frac{r_{\text{grasp}} - \|X_L^{(1)} - X_{\text{obj}}\|_2}{\tau_{\text{dec}}} \right)$$
   - If the gripper arrives within grasp tolerance $r_{\text{grasp}}$ with low impact velocity, the grasp **succeeds** ($D_1 = 1$).
   - If the gripper is too distant or overshoots, the grasp **fails** ($D_1 = 0$).

### Stage 2: Causal Feedback & Downstream Motion
3. **Subsequent Trajectory $X_{1:L}^{(2)} \sim p(X_{1:L}^{(2)} \mid X_{1:L}^{(1)}, D_1)$:**  
   The discrete decision $D_1$ fundamentally changes the physical equations of motion:
   - **Successful Grasp ($D_1 = 1$):** The object mass $m_{\text{obj}}$ is coupled to the gripper. Trajectory dynamics exhibit increased inertia, reduced maximum acceleration, and transport the payload toward a deposit target $X_{\text{target}}$.
   - **Failed Grasp ($D_1 = 0$):** The gripper remains unencumbered ($m_{\text{obj}} = 0$). Trajectory dynamics exhibit rapid unladen recoil, overshoot, or an evasive retreat motion.

### Stage 3: Multi-Stage Extension
This alternating process recurs across $H \in \{2, 4, 8\}$ horizons, modeling complex multi-phase tasks (e.g. approach $\to$ grasp $\to$ transport $\to$ place $\to$ release).

---

## 4. The Two Fundamental Cross-Modal Consistency Failures

The alternating structure isolates two distinct failure modes that standard marginal evaluation metrics completely overlook:

```
                  ┌─────────────────────────────────────────────────────────┐
                  │ Approach Trajectory X_1:L                               │
                  │ (Robot stops 1.5m away from object: grasp impossible)   │
                  └───────────────────────────┬─────────────────────────────┘
                                              │
                     ┌────────────────────────┴────────────────────────┐
                     ▼                                                 ▼
        [Error A: Decision Failure]                       [Consistent Generation]
        Model outputs D_1 = 1 (Grasp Success)             Model outputs D_1 = 0 (Grasp Failure)
        (Violates X -> D causal constraint)               (Respects X -> D constraint)
                     │                                                 │
                     ▼                                                 ▼
        ┌───────────────────────────────┐                 ┌───────────────────────────────┐
        │ Downstream Motion X_L+1:2L    │                 │ Downstream Motion X_L+1:2L    │
        │ Does it behave as grasped?    │                 │ Does it behave as unladen?    │
        └──────────────┬────────────────┘                 └──────────────┬────────────────┘
                       │                                                 │
            ┌──────────┴──────────┐                           ┌──────────┴──────────┐
            ▼                     ▼                           ▼                     ▼
      [Consistent]       [Error B: Motion]              [Consistent]       [Error B: Motion]
      Slow loaded        Fast unladen recoil            Fast retreat       Slow loaded motion
      transport          (Ignores D_1 = 1)                                 (Hallucinates mass)
```

1. **Error A — Incorrect Decision ($X \to D$ Consistency Failure):**  
   The continuous approach trajectory fails to reach the target ($d > r_{\text{grasp}}$), but the model generates a successful grasp decision ($D_1 = 1$). The discrete variable is inconsistent with its preceding continuous trajectory.
2. **Error B — Incorrect Subsequent Motion ($D \to X$ Consistency Failure):**  
   The model generates a successful grasp decision ($D_1 = 1$), but the subsequent trajectory $X_{L+1:2L}$ accelerates and moves as if the object was never acquired, completely ignoring the dynamical feedback implied by $D_1$.

### Error Compounding Across Horizons
In a multi-horizon sequence ($H \ge 3$), an early Error A corrupts the initial conditions for subsequent decisions, triggering compounding cascade divergence. Tracking error accumulation across $h=1, \dots, H$ exposes the fundamental trade-off between joint global diffusion and autoregressive stepping.

---

## 5. Experimental Control Parameters

To systematically diagnose generative models, Dataset D specifies six orthogonal control knobs:

| Parameter | Mathematical Symbol | What We Change | Scientific Diagnostic Target |
| :--- | :--- | :--- | :--- |
| **Dependency Strength** | $\kappa_{\text{dep}} = 1/\tau_{\text{dec}}$ | Sharpness of the decision sigmoid $\sigma(\kappa_{\text{dep}} \cdot (r - d))$ | Evaluates cross-modal conditioning precision ($X \to D$) |
| **Feedback Strength** | $\kappa_{\text{feed}} = \|A(1) - A(0)\|$ | Difference in dynamical matrices between discrete modes | Diagnoses whether downstream continuous motion respects decisions ($D \to X$) |
| **Sequence Horizon** | $H \in \{2, 4, 8\}$, total steps $T = H \times L$ | Number of alternating continuous-discrete blocks | Quantifies multi-horizon error compounding and long-range drift |
| **Decision Ambiguity** | $\Delta = \mathcal{H}(p(D \mid X_{\text{crit}}))$ | Entropy of the decision distribution at the boundary zone | Tests whether models capture multimodal branching or collapse to mode averages |
| **Discrete Mode Cardinality** | $K \in \{2, 4, 8\}$ | Number of discrete choices per event stage | Stress-tests categorical unmasking complexity |
| **Temporal Dependency Range** | $R \in \{1, L, 2L\}$ | Memory depth (Markovian vs. Path-Integral dependence) | Tests whether models require long-range attention across distant blocks |

---

## 6. Algorithmic Comparison: Joint Diffusion vs. Autoregressive Causal Models

Dataset D directly addresses an open question in generative modeling:  
*Can a joint diffusion model preserve causal dependencies across a long mixed sequence without explicit autoregressive factorization?*

```mermaid
flowchart TD
    subgraph JointDiff["Paradigm 1: Joint Full-Sequence Diffusion"]
        JD_Noise["Noise entire sequence simultaneously: (X_1:T, D_1:H)"] --> JD_Rev["Reverse diffusion contracts all variables concurrently"]
        JD_Rev --> JD_Pros["(+) Coordinates global sequence trajectory\n(+) Zero exposure bias / non-accumulating drift"]
        JD_Rev --> JD_Cons["(-) Potential acausal leakage (future guides past)\n(-) Weak local conditional consistency (Errors A & B)"]
    end

    subgraph AutoReg["Paradigm 2: Block-Autoregressive Diffusion"]
        AR_Step1["Denoise X_1:L^(1)"] --> AR_Dec["Predict D_1 | X_1:L^(1)"]
        AR_Dec --> AR_Step2["Denoise X_1:L^(2) | X_1:L^(1), D_1"]
        AR_Step2 --> AR_Pros["(+) Strict causal directionality enforced\n(+) Strong local step consistency"]
        AR_Step2 --> AR_Cons["(-) Compounding error accumulation over horizons H\n(-) Slow sequential inference (H * NFE)"]
    end
```

### The Three Benchmark Paradigms:
1. **Joint Full-Trajectory Diffusion:** Evaluates the entire sequence $(X_{1:T}, D_{1:H})$ simultaneously under joint discrete-continuous reverse diffusion.
2. **Block-Autoregressive Diffusion:** Factorizes generation causally:
   $$p(X_{1:T}, D_{1:H}) = \prod_{h=1}^H p(X^{(h)} \mid X^{(<h)}, D_{<h}) \cdot p(D_h \mid X^{(\le h)}, D_{<h})$$
3. **Causal Masked / Interleaved Diffusion:** Uses a causal attention mask during joint diffusion, or sequentially unmasks blocks from past to future while allowing bidirectional continuous refinement.

---

## 7. Diagnostic Metric Suite for Dataset D

> [!NOTE]
> §9.4 revises this suite. DCS as an argmax agreement is replaced by calibration against the known p(D | past); CAR is exploratory only; branch averaging, conditional dispersion and finite-sample floors are added.

1. **Decision Consistency Score (DCS — Evaluates Error A):**
   $$\text{DCS} = \frac{1}{H} \sum_{h=1}^H \mathbf{1}\left[ D_h == \arg\max_d p_{\text{true}}(d \mid X^{(\le h)}) \right]$$
2. **Downstream Dynamical Fidelity (DDF — Evaluates Error B):**  
   Wasserstein distance between generated subsequent velocity distribution $p_{\text{gen}}(V^{(h+1)} \mid D_h)$ and ground truth $p_{\text{true}}(V^{(h+1)} \mid D_h)$.
3. **Horizon Error Drift ($\Delta_H$):**  
   Divergence of trajectory distribution $p(X^{(h)})$ from ground truth as a function of horizon $h \in \{1, \dots, H\}$.
4. **Causal Alignment Ratio (CAR):**  
   Mutual information ratio $\frac{I(X^{(\text{past})}; D_h)}{I(X^{(\text{future})}; D_h)}$ testing whether decisions are properly determined by past states rather than retrocausally guided by future states.
5. **Continuous Trajectory Fréchet Distance (FD):**  
   Evaluates realism of continuous trajectory curves.
6. **Discrete Mode Sequence Total Variation:**  
   TV distance between generated discrete sequence distribution $p(D_1, \dots, D_H)$ and reference Markov law.

---

## 8. Summary of Research Program Structure (Datasets A, B, C, D)

With this refinement, the four datasets form a clean, non-redundant experimental funnel across the PhD thesis:

```mermaid
flowchart TD
    A["Dataset A: Parity Mixture\n(Low-D Mixed State)\nCore Question: Can factorized sampling lose dependence even with correct marginals?"]
    B["Dataset B: Nonlinear Mixed Tables\n(High-D Tabular Features)\nCore Question: How do nonlinear geometry and sampling order affect joint fidelity?"]
    C["Dataset C: Graph Topology & Geometry\n(Relational / Spatial Constraints)\nCore Question: Can models satisfy hard physical constraints while preserving structural & geometric diversity?"]
    D["Dataset D: Alternating Sequences\n(Causal / Multi-Horizon Rollouts)\nCore Question: Can joint diffusion preserve causal dependencies over long horizons without autoregressive error accumulation?"]

    A --> B --> C --> D
```

| Dataset | Modality Pair | Geometric / Relational Challenge | Primary Experimental Variable | Key Failure Diagnosed |
| :--- | :--- | :--- | :--- | :--- |
| **A** | 2D Continuous $\times$ 1 Binary Bit | 4-Quadrant parity cluster mixture | Dependence $\rho \in [0, 1]$ | Single-step reverse factorization collapse |
| **B** | 32 Tabular Cont $\times$ 8 Discrete Blocks | Nonlinear copula-Gaussian geometry | Nonlinearity $\beta$, Dependence $\rho$, Sampling Strategy | Conditional variance shrinkage & agreement overshoot |
| **C** | 10 Binary Edges $\times$ 10 Node Coords | Static graph topology & 2D Euclidean distances | Sampler order, loss weight $\lambda_{\text{edge}}$, time mixture, $\rho$ | Posterior-mean chord collapse at few steps (W4); learned near-miss clearance clashes; topology errors from conditioning on generated geometry as if exact |
| **D** | Continuous Trajectories $\times$ Event Decisions | Alternating sequential blocks `CCC-D-CCC-D` | Horizon $H$, Feedback $\kappa_{\text{feed}}$, Ambiguity $\Delta$ | Incompatible decisions (Error A), uncoupled motion (Error B), horizon drift |

This cleanly separates spatial/structural constraints (Dataset C) from temporal/causal coordination (Dataset D), providing a complete, publishable benchmark suite.

---

## 9. Revised plan after Dataset C (2026-11-20; binding before implementation)

This section turns the Dataset C results ([report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md), independent review) into rules for D. It supersedes conflicting statements in §§1–8. The weak links W1–W8 and candidate problems P1–P4 are defined in the [Dataset B report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) §13; P5 and P6 come from the C report §11.2. The experiment list in §9.5 is a draft: its predictions and verdict rules are to be finalised in `RESEARCH_LOG.md` before any D *model* data are generated. (Amended 2026-11-22: the original wording said before any D data; generator data and audits were produced first, which is allowed because no prediction concerns the generator itself. Recorded in the log.)

### 9.1 What C established that matters for D

| C result | What it means for D |
|:--|:--|
| **W4 carries over to multimodal posteriors.** With an exact mean denoiser, few-step sampling collapses multimodal geometry; recovery is slow (validity 7–64% at N = 4, ≈ 100% by 16). A posterior-*sampling* oracle removes the failure. | D's decision boundaries create two-branch posteriors (loaded vs unladen motion). Expect the mean kernel to average the branches. Measure that directly (§9.4), not only through dispersion. |
| **At N = 1 the collapse is forced by symmetry,** so it carries no information. | Read W4 from the recovery over N = 4–16 and the sampling-oracle contrast, not from N = 1–2. |
| **No W5-sized extra learned under-dispersion** with raw weights and EMA warm-up (18/20 cells within ±0.1 of the mean oracle); a 1–7% shortfall remains in finer measures. | Keep raw weights primary. Use a dispersion ratio with a finer band than ±0.1 as a secondary reading, judged with seed SEs. |
| **The learned model's own error is small geometric inaccuracy near hard constraints** (near-miss clearance clashes, about 0.01 inside the limit; bonds less precise than the data's 0.005 fingerprint). Standard W1 metrics, with floors near 0.01, did not see it. | Before training, measure how finely the discrete state is encoded in the continuous one in D's generator, and include a metric at that scale (§9.2 DD3). |
| **Conditioning on a generated value as if it were exact causes most of the X-first cascade's topology error.** Telling the network the geometry's actual noise level (t_X ≈ 0.02 instead of 0) cut struct TV from 0.21 to 0.06 and read jittered geometry at the true-graph level. | Block-autoregressive D samplers condition every block on *generated* past blocks. The noise level reported for the past is a first-class design choice, tested in E3-D (§9.5). |
| **Training support matters (W2), and costs a little (W3):** off-support cascades break; supporting all conditionals costs near-diagonal samplers about one point of validity and topology error (3 seeds). Regime density also matters (X-first's stage had 3% of draws). | Declare every sampler's (per-block) noise-time queries before training and give each regime enough mass. Measure the support cost with seeds. |
| **Sampler rankings depend on cost.** Per step, two-evaluation samplers looked better; at matched NFE parallel was best up to 32 NFE and C-first best at 128. | Block-AR costs about H × the NFE of joint diffusion. Compare at matched NFE and wall-clock, across budgets. |
| **The loss weight (W6) did not trade sharpness for dispersion;** it moved fine geometric precision. The verdict was inconclusive partly because "does not respond" was never defined. | Define every verdict threshold numerically before data, including "no response" (§9.2 DD9). |
| **Process failures found by verification:** a verdict judged against the wrong floors (ρ = 0.5 floors for ρ = 1 runs); a trigger whose statistical form was fixed after seeing data; key numbers computed ad hoc without committed code; diagnostic samples not kept locally. | DD9–DD12 below. |

### 9.2 Design decisions (binding for all D experiments)

| # | Decision | Reason (C lesson) |
|:--|:--|:--|
| DD1 | **Oracles before training.** A posterior-sampling oracle is the gate (G0-D); a posterior-mean oracle is the W4 baseline. Prefer a generator for which the posterior is tractable (see §9.3); otherwise an empirical-bank oracle with ESS reported for every noise level. | C's oracles separated sampler cost from learned error and validated the code. |
| DD2 | **Explicit, closed-form generator.** Sample trajectories and decisions directly from declared laws; no iterative optimisation or rejection loops whose stopping rule shapes the data. Record the exact p(D_h \| past) for every row. | C's fixed 120-step relaxation left an undeclared 0.005 bond fingerprint that carried the topology. |
| DD3 | **Encoding-precision audit before training.** For each decision, measure how well D_h can be recovered from the continuous data (Bayes accuracy from the generator) and at what noise scale that recovery degrades. Add a metric at that scale. | In C the topology was written into detail far below the metrics' floors; nobody measured it until the end. |
| DD4 | **Raw and EMA weights both scored, raw primary;** EMA decay 0.999 with warm-up. | B's apparent W5 was an EMA artefact; C confirmed it does not appear with raw weights and warm-up. |
| DD5 | **Declared training support per sampler,** including per-block noise times for block-autoregressive and causal samplers (clean or partly noised past, noisy current block, masked or noised future). Each regime gets explicit mass, recorded with the training run. | W2 confirmed in C; regime density affected the X-first cascade. |
| DD6 | **Matched-NFE and wall-clock comparisons** across a budget sweep, alongside matched step counts. | C's sampler ranking reversed under cost accounting and changed with budget. |
| DD7 | **Three training seeds and three evaluation seeds** for every headline result, including the oracles. Single-seed runs are labelled exploratory. | C's single-seed readings were revised by replication (E2 CDR, E3 cost, ρ < 1 gate). |
| DD8 | **Finite-sample floors for every task and metric at the matched n,** from ≥ 200 independent draws of the data law, computed per setting (per H, K, κ). Differences between multi-seed means are judged with seed SEs, not floors. | C used the ρ = 0.5 floors for ρ = 1 runs once, and floors overstate the noise in differences of means. |
| DD9 | **Pre-registration with numbers.** Every prediction states its metric, cells, threshold and the meaning of "no effect", and is written in the log before the data exist. Rare-event triggers fix their statistical test (and its power) before data; multiple cells get a stated correction or are labelled exploratory. | C's W6 rule left "does not respond" undefined; its E5 test form was fixed after one seed. |
| DD10 | **Tuning never touches the reported reference.** Any tuned setting (for example the conditioning noise level in E3-D) is chosen on a disjoint holdout split, then reported once on the reference. | Implemented in C as `--ref_split holdout`. |
| DD11 | **Committed code for every reported number;** keep the generated samples that diagnostics need, and pull them. | C's precision and top6 numbers were first computed ad hoc, and its Task-1 samples stayed on the cluster. |
| DD12 | **Independent verification before the report is final:** a read-only review of the report against code and result files, using `docs/DATASET_C_VERIFICATION_PROMPT.md` adapted to D. | C's review found a verdict-changing floor error and several overstated claims. |

> End of part 1 of 2. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-2-of-2.md
