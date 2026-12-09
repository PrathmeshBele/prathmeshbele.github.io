> Plain text version of "Dataset D: Implementation Plan (data done; model, metrics and inferences planned)", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_PLAN.html)

### 5.2 Decision readout given a noisy past (closed form)

In the block-AR decision step every earlier decision is known, so only the prefix of $d$ matters. Write $s = e_h \cdot \bar{x}_h$, with mean $m_s$ and variance $v_s$ under the Gaussian posterior of the past given its noisy observation. If earlier decision factors are ignored:

$$P(D_h = 1 \mid \text{noisy past}) = \Phi\!\left(\frac{m_s - c_h}{\sqrt{\tau^2 + v_s}}\right).$$

With the earlier decision factors it becomes a ratio of low-dimensional normal probabilities (the machinery of §5.1). Uses:
- the E3a oracle readout at any reported $t_{\text{ctx}}$;
- the A3 and A7 calculations;
- the metric G1 (§6).

It also shows the mechanism: reporting noise with variance $v$ along $s$ widens the probit from $\tau$ to $\sqrt{\tau^2 + v}$.

### 5.3 Oracle ladder: a 2×2 design plus the exact sampler (§7.2, E1a)

The reverse step is given more of the true posterior, one piece at a time. All rungs use the same branch weights, means and covariances as §5.1.

| | Blend branches (one Gaussian for the whole mixture) | Pick a branch (draw d by its weight) |
|:--|:--|:--|
| **Mean only** | **B0**: posterior mean, i.e. the mean oracle (what an MSE network learns) | **B2**: that branch's tilted mean |
| **Mean and covariance** | **B1**: x₀ drawn from N(mixture mean, mixture covariance) (Analytic-DPM line) | **B2c** (new): x₀ drawn from N(branch tilted mean, branch tilted covariance) |
| **Exact** | | **B3**: tilted-branch draw, i.e. the sampling oracle |

- **Discrete update.** B0 and B1 unmask decision tokens from their per-token marginals, as a network would. B2, B2c and B3 use the drawn branch d for the decision tokens, so they are coupled kernels. A control **B2c-f** uses the branch-drawn motion but per-token marginals for the decisions. It separates the gain from coupling the discrete update from the gain from picking the branch in the motion.
- **What each contrast measures:**
  - B0 → B1: what a correct second moment restores;
  - B0 → B2: what not blending branches restores;
  - B2 → B2c: the within-branch spread;
  - B2c → B3: only the non-Gaussianity of the probit tilt.
- **What it decides.** If B2c ≈ B3, a Gaussian-mixture reverse kernel with one component per decision branch is enough for D (thesis direction: mixture kernels). If B1 is already close to B3, a covariance correction is enough (the cheaper direction).
- **Cost.** All rungs reuse quantities the oracle already computes. Tilted covariances are estimated from posterior draws where the closed form is awkward.

### 5.4 Larger horizons

At H = 4 and 8 there are 16 or 256 sequences. The H-dimensional probabilities are estimated by Monte Carlo in the H projected dimensions. That is exact up to a stated Monte Carlo error, which is reported, and far better than a bank oracle in 96–288 dimensions.

### 5.5 Gate G0-D (before training)

- **Main gate.** The sampling oracle through the unchanged sampler code reproduces the reference within floors, for every sampler and N, on the primary metrics of §6 (both groups), on three evaluation seeds. Pass rule (amended 2026-11-23): at most 10% of the per-seed tests above q95 (soft), and no seed-averaged deviation above c × q95 (hard), where c is the 95% quantile of the largest seed-averaged ratio over 200 null gates of exact law draws (a max-statistic correction; it uses no oracle output and is fixed before the gate is read). The original rule (no value above 1.5 × q95) fails exact samplers by chance with about 1,500 tests; it is still reported.
- **Ladder and readout checks (new).** Each must pass to Monte Carlo precision before any ladder or E3 result is read:
  1. Under an intervention do(d), the motion law is exactly N(μ_d, Σ_d). Rung B1 must reproduce its mean and covariance at every N, including N = 1. With a Gaussian target, x₀ drawn from the exact posterior followed by the q-posterior step is an exact draw.
  2. Under do(d), rung B0 must match the closed-form covariance recursion of the mean step: the matrix version of the scalar check in §1, which gives 0.436 at N = 4 for a unit Gaussian.
  3. The closed-form readout of §5.2 must match Monte Carlo over the posterior, with and without earlier decision factors.
  4. The per-token-noise posterior must equal the single-t posterior when all levels are equal.

---

## 6. Metrics

All metrics are two-sided against the reference. Each has floors from 200 independent 5,000-row draws per setting (DD8), computed for every setting used (core, h4, h8, null, τ = 0.05 / 0.1 / 0.5, and σ_f if E7-D runs). Differences between multi-seed means are judged with seed SEs. Because the law is known, most metrics are exact likelihood checks rather than sample-to-sample distances.

**Why two groups (correction).** A sampler can be consistent with its own generated past and still produce the wrong distribution. Scoring decisions against the law's probability *given the full generated past* rewards reading that past as exact, so it cannot judge E3-D. It measures the same thing validity measured in C, where a non-zero reported level cost 3.3 points of validity and improved the topology distribution. The two groups are reported side by side, and every E3 arm is read as a trade-off between them.

### 6.1 Group L: per-row consistency

| Metric | Definition | Role |
|:--|:--|:--|
| **L1 Decision consistency** | The law's $P(D_h = 1 \mid \text{full generated past, including block } h)$, via `decision_log_likelihood`. Reliability of generated $D_h$ against it, in equal-count bins, per event and per previous outcome | Primary in group L. The D analogue of C's validity: is each decision consistent with the motion it follows? |
| **L2 Motion–decision agreement** | The exact motion-only posterior $p(D_h \mid X_{\text{gen}})$ against the generated $D_h$; the share of rows where the motion says the other outcome with probability $> 0.9$ | Error B: "moves as if loaded, but D says failed" |
| **L3 Boundary continuity** | The exact conditional log-density of the first 3 steps of block $h + 1$ given the generated past, against the reference distribution of the same quantity | The history $\to$ motion channel (§2.3) |

### 6.2 Group G: whole-dataset fidelity

| Metric | Definition | Role |
|:--|:--|:--|
| **G1 Decision calibration given the earlier past** (new) | For each generated row and event $h$: the law's $P(D_h = 1 \mid \text{generated past before block } h)$, which integrates over block $h$ (Gaussian given that past, §5.2). Reliability of generated $D_h$ against it, in equal-count bins, per event and per previous outcome; a scalar calibration error over the bins. For learned block-AR the network's probability can replace the drawn $D_h$ within a bin to reduce variance | **Primary for E3-D.** It scores the combined "generate block $h$, then decide" step against the law. It is exactly the quantity a reported context level can correct (§8.2) |
| **G2 Decision rates and sequences** | $P(D_h = 1)$ per event and per previous outcome; TV over the $2^H$ sequences | Joint decision structure; the analogue of B's whole-vector agreement |
| **G3 Joint log-density** | The exact $\log p(x, d)$ of each generated row against the reference distribution: its mean, the share below the reference's 0.1% quantile (**out-of-support**), and the share above the 99.9% quantile (**too typical**) | Dispersion: a mean above the reference means motion too concentrated (W4). Out-of-support picks up blended or broken motion |
| **G3_oos_e Per-event out-of-support** (new 2026-11-23) | The share of generated rows whose block after decision $h$ has excess Mahalanobis distance (I3) under the law's conditional above the reference's 99.9% quantile | With G3 out-of-support, the primary W4 readout; localises blending to an event |
| **G4 Branch averaging** | The share of generated rows whose motion-only posterior is ambiguous (0.2–0.8), against the reference (0.0% in core). Secondary form: spec §9.4's kinematic summary outside both branch-conditional central 99% ranges | Reported without a verdict (amended 2026-11-23). It calls even the noise-free midpoint of two branch means decisively (2.7% ambiguous), because the branch covariances differ; the kinematic form flags 0% because the branch ranges overlap. G3 out-of-support catches 84% of the same rows |
| **G5 Conditional dispersion ratio** | Per branch, generated over reference variance of per-step velocity innovations, and $\operatorname{tr} \operatorname{Cov}$ of block features given $(\text{past}, D)$ | W4/W5 at the fine scale |
| **G6 Motion readability** | Motion-only decision accuracy on generated rows, clean and after adding $\sigma = 0.5$, against the reference (1.000; 0.990 / 0.963) | Whether generated motion commits to its branch |
| **G7 Interventional response** | Set $D_h$ by force (`forced_decisions`) or continue from a fixed past (`past=`), generate the rest, and compare with the law under the same intervention | The causal effect of a decision (replaces CAR) |

### 6.3 Group I: interface diagnostics (new)

These describe *how* the generated history is wrong. The E3 rule and the E3 predictions are built on them.

| Metric | Definition |
|:--|:--|
| **I1 $\text{DR}_s$, dispersion ratio along the decision axis** | Mean over rows of $(s_{\text{gen}} - \mu_s)^2$ divided by the mean of $v_s$. Here $\mu_s$ and $v_s$ are the law's mean and variance of $s_h$ given the generated past before block $h$. Below 1: under-dispersed history; above 1: over-dispersed history or bias |
| **I2 $\text{DR}_v$, boundary-velocity dispersion ratio** | The same for the velocity implied by the last two positions of block $h$ (trace over the two axes) |
| **I3 Excess Mahalanobis** | Per generated block, $(x - \mu)^\top \Sigma^{-1} (x - \mu) / \text{dim}$ under the law's conditional given the generated past, against the reference distribution (mean about 1). It is the per-row input of arm A3 |

### 6.4 Always reported, and exploratory

- **Horizon drift:** every metric by event index h.
- **Cost:** NFE and wall-clock per 1,000 rows.
- **Exploratory X1, trajectory-variance detector** (Aithal et al., NeurIPS 2024): the variance of x̂₀ over the last reverse steps, scored by AUROC against rows flagged by G3 (out-of-support) or G4.
- **Exploratory X2, CAR** (spec §9.4).
- **Exploratory X3, low-noise precision probe** (E6-D): one network call on true reference trajectories at small t. The residual error is compared with the mean oracle's residual at the same t, which is the Bayes error.

Reliability tables use equal-count bins: at τ = 0.05 few rows are ambiguous, so equal-width bins would be nearly empty.

---

## 7. Experiments

Each experiment changes one thing. Seeds: 3 training × 3 evaluation for every headline result, including the oracles (DD7). Experiments marked *oracle* need no training.

### 7.1 Overview

| ID | Question | Kind | Compute (estimate) |
|:--|:--|:--|:--|
| **E0-D** | Is the infrastructure sound, and how large should the model and budget be? | Oracles, floors, gate, splits, profile, pilot | 1–2 GPU-h |
| **E0-S** | How strongly does each downstream step depend on errors in the generated history? | *oracle*, exact calculation | CPU minutes |
| **E1a** | Does the mean step blend futures, and which ladder rung removes the blend? | *oracle* | < 0.3 GPU-h |
| **E1-D** | Does the learned model add error beyond the mean oracle? | training (core, τ = 0.25) | ~2 GPU-h |
| **E2a** | Which sampler order wins at matched NFE, under perfect averages? | *oracle* | < 0.3 GPU-h |
| **E2-D** | Joint, block-AR, causal and decisions-first at matched cost over the horizon | training (h4, h8) | ~3 GPU-h |
| **E3a** | When and how much does a reported context level help, under exact denoisers? | *oracle* | < 0.3 GPU-h |
| **E3b** | The same for learned models, with all context arms | training (τ = 0.05) + sampling | ~1.5 + ~1 GPU-h |
| **E4-D** | What does supporting the AR and causal conditionals cost the joint sampler? | training | ~1.5 GPU-h |
| **E5-D** | Is decision uncertainty kept as decisions get sharper or more ambiguous? | training (τ = 0.1, 0.5) | ~2 GPU-h |
| **E6-D** | Does final-step refinement help, and at what spread cost? | sampling | < 0.3 GPU-h |
| **Null** | Does the model invent a dependence of motion on past decisions? | training (κ_feed = 0) | ~0.5 GPU-h |
| *E7-D* (contingent) | Does the history → motion channel produce a C-like effect when process noise is small? | training (σ_f = 0.025) | ~1.5 GPU-h |
| *E8-D* (optional) | Does the decision loss weight move decision calibration or motion precision? | training, exploratory | ~1 GPU-h |
| *A5* (contingent) | Can a model without noise-time input infer how noisy its context is? | training | ~0.5 GPU-h |

Compute is scaled from C: a 1.9M-parameter model trained 100k steps in about 25 minutes on an A100. D sequences are 50–152 tokens against C's 15, so the E0-D profile sets the real budget before E1-D is submitted. The total is in §7.3.

### 7.2 Designs

**E0-D: infrastructure.**
- Code the oracles of §5, including per-token noise levels, the closed-form readout and the ladder.
- Code the metrics of §6 and the samplers of §4.
- Generate the large reference and holdout splits (200k + 200k) for every setting used: core, h4, h8, null, τ = 0.05, 0.1, 0.5, and σ_f = 0.025 only if E7-D is triggered. Re-run the generator audit for each new setting (ambiguity share, calibration, encoding audit).
- Compute floors for every setting and metric (DD8).
- Run gate G0-D including the four ladder and readout checks (§5.5).
- Run a 1,000-step GPU profile and a 30k-step learning-curve pilot judged on sample metrics.

**E0-S: interface sensitivity (oracle, new).** From the exact law, for each setting:
- **Gains.** The gain of the next decision's probit argument, and of the next block's conditional mean path, with respect to small errors in the generated history: the last position, the last two positions jointly, and the whole block. This refines the motion-only figures of §2.3 under the full law, including mass and kick feedback.
- **Missing variance.** The variance a mean-step history loses along s and along the boundary velocity at N = 4, 8, 16, 32. These are the DR_s and DR_v of the mean oracle, computed in closed form under do(d) and checked by sampling under the tilt.
- **Rule levels.** The levels the no-tuning rule (§8.2) would ask for, converted to t_ctx with the per-axis scaling. Confirm they sit inside the training range [0.005, 0.2] (§3.1).

The output is a table that turns the E3 predictions into numbers before E3a is run.

**E1a: averaging futures and the oracle ladder (oracle).**
- Core setting.
- All samplers with rungs B0, B1, B2, B2c, B2c-f and B3, at N ∈ {1, 2, 4, 8, 16, 32, 64}.
- Read on G3 (mean, out-of-support, too typical), G4, G5, G2 and L1.
- Also run on τ = 0.05 and 0.5, because branch averaging should depend on how ambiguous the decisions are.

**E1-D: learned against oracles.**
- Core setting.
- Joint, block-AR and causal samplers, N ∈ {1, …, 64}.
- Raw and EMA weights, 3 training seeds.
- Every metric against B0 (mean oracle) and B3 (sampling oracle) at matched N.
- Includes X1 (trajectory-variance detector) on the same samples.

**E2a: order map under perfect averages (oracle).**
- Mean oracle (B0) in joint, block-AR, causal and decisions-first samplers.
- Matched NFE ∈ {4, 8, 16, 32, 64, 128}; τ ∈ {0.05, 0.1, 0.25} at H = 2 and H ∈ {2, 4, 8} at τ = 0.25 (a cross, amended 2026-11-23: τ variants exist only at H = 2). H = 8 uses 1,000 rows; H ≥ 4 uses 256 QMC points.
- Read on G1, G2, G3, G4 and horizon drift.
- In C, the crossover between parallel and graph-first sampling was already visible with the mean oracle, so this map gives an order prediction before any training.

**E2-D: matched cost over the horizon.**
- H ∈ {2, 4, 8} on the E1-D recipe.
- Joint, block-AR (A0 and the E3b-selected level), causal and decisions-first, at matched NFE and wall-clock.
- Error by event index; interventional response (G7).
- **Exploratory extension E2c:** roll the core (H = 2) block-AR model out to 4 and 8 events with a sliding window, if the rotary time encoding allows. Compare with the h4 and h8 models: does drift appear beyond the trained horizon?
- **Exploratory extension E2d, decision remasking:** in the joint and causal samplers, let a committed decision token be masked again and re-predicted at later steps, with a small remasking probability, ReMDM-style (holdout-tuned). This is the discrete-side alternative to reporting a context level: revise a decision instead of conditioning on it with a stated confidence. FlowMol3 (arXiv:2508.12629), a joint molecule generator, reports that remasking clearly improves sample quality. Read on L1, G1 and G2 at matched NFE. It is supported by the existing regimes (a masked decision with partly or fully clean motion); no new training.

**E3a: context level under exact denoisers (oracle, new).**
- **Samplers:** block-AR and causal, with the mean oracle at N ∈ {4, 8, 16, 32} and with the sampling oracle.
- **Settings:** τ ∈ {0.05, 0.1, 0.25} at H = 2; H = 4 at τ = 0.25; and one interaction cell, H = 4 at τ = 0.05 (setting `h4_tau0.05`, amended 2026-11-23), with a reduced grid: B0 at N ∈ {4, 8, 16} and B3, arms A0, A1 at {0.02, 0.05, 0.1, 0.15, 0.2} and A7. H ≥ 4 uses 256 QMC points.
- **Arms:**
  - A0;
  - A1 on the grid t_ctx ∈ {0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2};
  - A2 on the same grid;
  - A7 (the rule);
  - A9 (separate levels for the decision step and the motion step).
- The oracle's decision readout at a reported level is the closed form of §5.2.
- **Read on both metric groups,** plus I1–I3.
- This tells us whether the effect exists in D's law and on which metrics, before any learned model. It also tests the derivation of §8.2. With the sampling oracle the history is exactly distributed, so every reported level above 0 should hurt.

**E3b: context level for learned models, all arms.**
- Models: the E1-D models (τ = 0.25), the E5-D τ = 0.1 models, and three new τ = 0.05 models.
- Block-AR and causal samplers at N ∈ {8, 16, 32}.
- History source:
  - learned (the main design);
  - sampling oracle (mixed-source sampler, §4);
  - mean oracle at N = 8 (mixed-source).
- The arms, all at sampling time on the same models unless stated:

| Arm | What the sampler does with its generated past | Idea it stands for | Status |
|:--|:--|:--|:--|
| A0 | Reports it as exact (t_ctx = 0) | The default | primary |
| A1 | Reports a fixed level tuned on the holdout split; input unchanged | Shifted timestep; C's fix | primary |
| A7 | Reports the level given by the no-tuning rule (§8.2), from the measured DR_s (or DR_v) on the holdout split | A principled level from the measured error | primary |
| A2 | Adds real noise at a level and reports it (holdout-tuned) | Conditioning augmentation in cascaded diffusion | secondary |
| A3 | Reports a per-row level from the block's excess Mahalanobis (I3) under the exact law | Upper bound on a learned noise-level estimator | secondary |
| A4 | A1, then one final-projection call on the motion | Calibrate, then project | secondary |
| A9 | Separate tuned levels for the decision step and the motion step | The two channels of §2.3 may need different levels | secondary |
| A6 | Fractional history guidance: combines the outputs at t_ctx = 0 and at t_ctx = t₁ with a weight w (holdout-tuned) | History guidance (DFoT, ICML 2025) | exploratory; only if A1 shows a clear trade-off between groups L and G |
| A8 | History annealing: the reported level starts at 0.2 and falls to the A1 level over the current block's reverse steps | History-annealed planning (Diffusion Forcing Planner) | exploratory |
| A5 | A model trained without any noise-time input | Noise-unconditional denoising (Equilibrium Forcing) | contingent training run, only if A0–A1 show an effect |

- **Tuning rule for A1, A2, A6 and A9 (fixed now, DD10).** On the holdout split, block-AR at N = 16, choose the level with the lowest G1 calibration error; ties go to the smaller level. Report it once on the reference, at every N, without re-tuning per N.
- **A7 rule.** v_ctx = max(0, (1 − DR_s) · v̄_s), with DR_s and v̄_s measured on the holdout split at the same N. Convert to t_ctx with the per-axis scaling. For the motion step, use DR_v.
- **A3 cost.** Cheap only because D's law is exact: given the generated past and decisions, the next block's law is Gaussian.

**E4-D: support cost.** A joint-only mixture against the full mixture, 3 seeds each; joint parallel sampler, all metrics.

**E5-D: decision sharpness.** τ ∈ {0.1, 0.25, 0.5} (τ = 0.05 comes from E3b), core recipe otherwise. Read G1, G2, L1 and G4 by τ, against B0 and B3 run on the same τ.

**E6-D: final-step refinement (P5).**
- **Variants:** none; one call at t_proj, tuned on the holdout split; and re-noise to t_r and refine over k = 4 steps (C: this hurt).
- **Samplers and models:** every sampler at N ∈ {16, 64}, E1-D models.
- **Read:** G3 (too typical), G5 (spread cost), L3, I3 and L1.
- **Includes X3,** the low-noise precision probe on true trajectories at t ∈ {1/64, 1/32, 0.05}. It shows how close the network's low-noise accuracy is to the Bayes error, which C found to be the larger part of its precision gap.

**Null control.** κ_feed = 0 on the E1-D recipe, 1 seed. Predictions are stated on the motion *after* each decision (§2.2 item 4).

**E7-D: process-noise dial (contingent).** It runs if E0-S and E1-D show that the history → motion channel matters. Pre-registered trigger: the learned block-AR's L3 below the reference's 5th percentile in more than 2× the reference share, or DR_v outside [0.8, 1.25], at N = 16. Design: σ_f = 0.025 (core 0.05), τ = 0.25, 3 seeds, block-AR arms A0, A1 and A9.

**E8-D: decision loss weight (optional, exploratory).** λ_D ∈ {0.3, 3}, 1 seed each. Read L1, G1 and G5. C's analogue moved geometric precision, not dispersion.

### 7.3 Compute

| Block | GPU-h (estimate) |
|:--|:--|
| E0-D (+ E0-S on CPU) | 1–2 |
| Oracle experiments E1a, E2a, E3a | < 1 |
| E1-D, E2-D, E3b (τ = 0.05 training + sampling), E4-D, E5-D, E6-D, null | about 11.5 |
| **Core total** | **about 13.5–14.5** |
| Contingent and optional: A5, E7-D, E8-D | up to 3 more |

Floors and the generator run on CPU (about 420k rows per second per thread at H = 2). The E0-D profile replaces these estimates before E1-D is submitted (O4).

**Amended 2026-11-23 (measured, `outputs/dataset_d/e0/budget_estimate.json`).** The oracles run float64 linear algebra on the CPU, so the oracle rows above are CPU jobs on a CPU partition, not GPU-hours. From local timings (one 2-thread process): phase e0 (splits, floors, gate with a 200-trial null calibration) about 1–2 CPU-h; oracle experiments about 42 CPU-h at 1,024 QMC points, dominated by H = 4 E3a and H = 8 E2a. These are upper bounds now that H ≥ 4 runs use 256 QMC points. Heavy tasks are split into array shards of at most about 3.2 h. All compute runs on the cluster.

### 7.4 Phase order and pre-registration points

| Phase | Work | Written in the log before it starts |
|:--|:--|:--|
| 0 | E0-D code, splits, floors, gate G0-D with the ladder checks | Gate pass rules (as above) |
| 0b | E0-S, then E1a, E2a, E3a (oracle only) | Predictions P-a to P-d (§8.2) and the E1a/E2a predictions. These are derivation checks; oracle results may then inform the learned predictions, because DD9 concerns model data |
| 0c | GPU profile and 30k pilot; budget approval (O4) | Step budget rule |
| 1 | E1-D training and evaluation; E6-D; null | H1, H2 with numbers; E6-D and null predictions |
| 2 | E5-D and τ = 0.05 training; E3b | H3 with numbers from E0-S and E3a; the A1/A7 rules (fixed above) |
| 3 | E2-D, E4-D | H4 with numbers from E2a |
| 4 | Contingent E7-D, A5; optional E8-D | Triggers (fixed above) and predictions |
| 5 | Report, then independent verification (DD12) | — |

### 7.5 Deliberately not tested in D

- **Methods** that would fix the problems rather than test the ideas behind them: distributional (scoring-rule) denoisers, hybrid posterior-matching distillation, Gaussian-mixture flow heads, training on the model's own rollouts (Self Forcing, Resampling Forcing), and distillation into few-step students. They wait until D chooses the thesis direction; the ladder (E1a) and E3 show which one is worth building.
- **K > 2 outcomes** (ordered probit), until K = 2 is understood (O3).
- **Coupled forward corruption:** C gave no motivation for it (C report §11.4).
- **Architecture comparisons:** one backbone throughout (D8).
- **The full H × K × R × κ grid:** depth over breadth.

---

## 8. Predictions and how to read the outcomes

All predictions below are drafts. They are written in the log, with numbers, at the phase points of §7.4.

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-3-of-3.md
