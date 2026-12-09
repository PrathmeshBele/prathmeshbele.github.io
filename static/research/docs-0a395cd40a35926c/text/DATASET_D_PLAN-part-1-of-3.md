> Plain text version of "Dataset D: Implementation Plan (data done; model, metrics and inferences planned)", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_PLAN.html)

# Dataset D: Implementation Plan (data done; model, metrics and inferences planned)

**CLOSED 2026-11-23 after the oracle phase (no model trained).** Conclusion: [`DATASET_D_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_MILESTONE_REPORT.md); log `WRAPUP-20261123-D`. The rest of this document is kept unchanged as the record of what was planned. The successor dataset (action plans with amounts and anticipatory motion) is drafted in [`DATASET_E_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md).

**Status (2026-11-22, second revision).** The generator, splits, audit and figures are implemented, tested, independently reviewed and revised (research log `FIX-20261122-D-DATA`). Nothing else is: no model, sampler, oracle or metric code exists yet. This plan follows the binding rules in [D specification §9](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md) (DD1–DD12) and the lessons of the [Dataset C report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md). The predictions in §8 are drafts. They must be written into `RESEARCH_LOG.md`, with numbers, before any D model data exist (DD9).

**Amended 2026-11-23 after the Phase 0 implementation** (research log `IMPL-20261122-D-INFRA`, `AMEND-20261123-D-PHASE0`; spec §9.7). Oracles, metrics, floors, samplers and E0-S are now implemented and tested. Seven changes, decided by the user:
1. G3 out-of-support is the primary branch-averaging readout, with a new per-event form (G3_oos_e); G4 is reported without a verdict (§6.2).
2. The gate's hard rule is calibrated on exact law draws (§5.5).
3. Causal NFE is N + H × offset (§4).
4. The causal regime lets finished blocks carry a context level (§3.1).
5. E2a and E3a use a cross-shaped grid plus one H = 4, τ = 0.05 cell for E3a (§7.2).
6. The context-level training range is [0.005, 0.3] (§3.1).
7. Oracle runs are CPU jobs; H ≥ 4 oracles use 256 QMC points (§7.3).

**What changed in this revision** (research log `PLAN-20261122-D-REV2`). After reading both literature reviews (`docs/claude_deep_research.md`, `docs/Neon_deep_research.md`), the plan was corrected and completed:
- **Metrics split in two (§6).** Scoring generated decisions against the law's probability *given the generated past* rewards treating the past as exact, whatever the past looks like. Per-row consistency and whole-dataset fidelity are now separate metric groups, and E3-D is judged on whole-dataset fidelity.
- **E3-D gets a mechanism and a number (§7, §8).** Because D's law has full support, reporting a context noise level can only help when the generated past is off-distribution. The plan now predicts *when* it helps (under-dispersed history), *how much* (closed form in τ), and *which level* (a rule with no tuned parameter).
- **Oracle experiments first.** The whole E3-D design, the oracle ladder and a sampler-order map run on the exact oracles before any training (E3a, E1a, E2a).
- **A second channel is named (§2.3).** Generated history affects the next decision (strength set by τ) *and* the next block's motion, through the velocity carried over from the last two positions. τ does not control the second channel.
- **Oracle ladder made a 2×2 design (§5.3),** with a new "branch draw plus covariance" rung and two gate checks that validate the ladder code exactly.
- **Corrections to support and cost.** The training range of the context noise level widens from (0, 0.05] to [0.005, 0.2], because the level the rule asks for can exceed 0.05. The decisions-first training share rises from 3% to 8%: C's X-first stage was hurt by a 3% share. The block-AR decision step uses one network call, which is exact (§4).
- **All candidate experiments listed (§7),** with primary hypotheses separated from secondary and exploratory readings (§8.1), a phase order (§7.4), and the deferred list stated (§7.5).

---

## 1. Intentions

**Central question.** Does uncertainty about *generated* continuous states cause wrong discrete decisions and errors that accumulate downstream, and can conditioning that states a calibrated noise level for generated context prevent it, without losing trajectory diversity, consistency or efficiency?

**Why D.** A, B and C tested a *static* pairing between discrete and continuous variables. D tests a *sequential* one, in which a trajectory decides an event and the event changes the next trajectory:

X⁽⁰⁾ → D₁ → X⁽¹⁾ → D₂ → … → D_H → X⁽ᴴ⁾

C found that treating generated geometry as exact turned small errors into large topology errors (C report §6.3). D asks whether the same happens over time, where every step conditions on generated history. It is a fair test, for three reasons:
- D's decisions are written into the coarse shape of the motion, not a fine generator fingerprint.
- How sharply decisions depend on the motion is a dial (τ).
- Every conditional is known exactly, so the effect of an imperfect history can be computed, not only measured.

**What the literature already settles, and what D adds.** Both reviews agree on the following.
- **The few-step loss of spread from a posterior-mean step (P1) is known theory.** It is the optimal reverse-covariance result of Analytic-DPM. Our check: with this repo's schedule, a unit Gaussian keeps 0.436 / 0.774 / 0.872 / 0.931 of its variance at N = 4 / 16 / 32 / 64 under the exact mean step, against Dataset B's 0.430 / 0.774 / 0.880 / 0.940, and the covariance-corrected step keeps 1.000 at every N.
- **Conditioning on generated values as if exact (P6) is known within one modality,** from cascaded diffusion (conditioning augmentation), shifted timesteps and Diffusion Forcing.
- **D's contribution is what is open:**
  - the cross-modal version (continuous history → discrete decision);
  - how it depends on decision sharpness;
  - calibration of generated decisions against exact probabilities;
  - which sampler wins at matched cost over a horizon;
  - which correction is enough for a branching posterior: a covariance correction or a mixture kernel.

**Two mechanisms, kept apart.** The working framing "a point estimate is used where uncertainty should be passed on" covers two different things. The plan tests them separately:
- **Within a step (P1, aleatoric):** the reverse step uses E[x₀ | x_t] where p(x₀ | x_t) is genuinely broad. This happens even with a perfect denoiser.
- **Across an interface (P6, epistemic):** a step conditions on a generated value as if it were a draw from the data. If the generated value *were* such a draw, exact conditioning would be correct sampling. So P6 needs the generated value to be off-distribution, through model error or through P1 itself.
- **Where they meet:** a P1-shrunk history is exactly the kind of off-distribution input that makes exact conditioning fail. D can test this directly (E3a).

**The questions, in order of priority.**
1. **Context noise (P6).** When a sampler conditions on its own generated history, does the noise level it reports for that history matter? When and by how much, as a function of decision sharpness and of how the history is wrong? (E3a on oracles, E3b on learned models.)
2. **Averaging futures (W4) and what fixes it (P1).** Does the posterior-mean step blend the two futures after a decision, and which rung of the oracle ladder removes the blend? (E1a, E1-D.)
3. **Decision probabilities (W8).** Do models keep the right decision probabilities, per event and per previous outcome? (E1-D, E5-D.)
4. **Cost and order.** How do joint, block-by-block, causal and decisions-first generation compare at matched NFE over 2, 4 and 8 events? (E2a, E2-D.)

**What would count as evidence.**
- **The P6 mechanism holds in D** if three things hold. Reporting context noise improves whole-dataset decision fidelity when, and only when, the history is under-dispersed along the decision axis. The best level agrees with the no-tuning rule. The gain follows the closed form in τ.
- **P6 is specific to C's fingerprint** if learned models show no gain at any τ *although* their history is under-dispersed.
- **W4 extends to sequences** if the exact mean oracle blends futures at few steps and the sampling oracle does not.
- **A mixture kernel is needed** if the "branch draw" rungs remove the blend and the "covariance" rung does not.

Readings and thresholds are fixed in the research log, with numbers, before the data they concern exist (DD9).

**What happens first.** E0-D: build the exact oracles (with per-token noise levels), compute the floors, pass gate G0-D including the ladder checks, run the sensitivity analysis and the oracle-only experiments, generate the large reference and holdout splits for every setting used, and run a short training pilot. That is about 1.5–2.5 GPU-hours. Nothing is trained before G0-D passes. The open decisions in §9 have stated defaults, which apply unless changed.

---

## 2. The generator as implemented

A plain-language tour of the data, with all figures and what they mean, is in [DATASET_D_DATA_REPORT.md](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_DATA_REPORT.md). The law is written out in spec §10 and in the docstring of `datasets/dataset_d.py`; parameters are in `configs/dataset_d_config.py`. **Revised 2026-11-22** after an independent review (research log `FIX-20261122-D-DATA`).

- **Task.** A 2D gripper does pick-and-place. Block 0 heads to the object at (4, 0).
  - A successful grasp means the object is held, and the next block carries it to the deposit at (4, 2.5).
  - A successful place releases it, and the next block returns to the object.
  - A failure keeps the holding state, and the next block retries the same waypoint after a backward recoil kick (speed 0.5).
  - Holding raises the mass from 1 to 1.6.
  - Each block has L = 16 steps of damped spring motion with Gaussian force noise; position and velocity carry over.
- **Decision** ("reached the waypoint zone"): P(D = 1 | past) = Φ(z), with z = (s − c)/τ. Here s is the progress along the block's approach axis (the mean of the last R positions, R = 1); c is 1.0 short of the waypoint; τ = 0.25. z is stored for every row.
- **Feedback strength κ_feed** scales the extra mass and the kick. With fixed alternating waypoints (`goal_feedback = False`) and κ_feed = 0, motion does not depend on past decisions. That is the null control.
- **Exactness.**
  - Under an intervention (decisions set), the trajectory is exactly Gaussian: X | do(d) ~ N(μ_d, Σ_d).
  - The joint law is p(x, d) = N(x; μ_d, Σ_d) ∏_h Φ(±z_h), so p(d | x) is exact.
  - Given *observed* decisions, X is that Gaussian tilted by the probit factors, not Gaussian. The oracle (§5) and the metrics (§6) use the joint law.
- **Interventions.** Any subset of decisions can be set (`forced_decisions`, −1 = drawn), and generation can continue from a given past (`past=`).
- **No hidden steps.** There is no optimisation, rejection or relaxation (DD2).

**Settings and splits** (`python -m scripts.generate_dataset_d_splits`). Each setting has a folder `data/dataset_D/v2/<tag>/` with val (5k), test (10k), `config.json` and `metadata.json`. With `--large` (cluster) it also gets:
- `reference.npz` (200k rows): the metric reference for every reported number;
- `holdout.npz` (200k rows): used only to tune settings such as the readout noise level (DD10).

Seeds are derived from a base seed and the setting tag, so no two settings share a random stream. Training data are drawn online with the setting's train seed. The generator produces about 420k rows per second on one CPU thread at H = 2 (measured by the audit).

| Setting | Tag | Purpose |
|:--|:--|:--|
| core | `H2_L16_tau0.25_kf1_rc0.5_R1_task` | E1-D and most experiments |
| h4, h8 | `H4_…_task`, `H8_…_task` | horizon (E2-D) |
| null | `H2_L16_tau0.25_kf0_rc0.5_R1_fixed` | motion does not depend on past decisions (decisions still depend on the motion before them) |

### 2.1 Audit results (`python -m scripts.audit_dataset_d_generator`)

All numbers are from 100k rows per setting, written to `outputs/dataset_d/audit/audit_<tag>.json`.

| Check | Core (H = 2) | h8 | null |
|:--|:--|:--|:--|
| P(D_h = 1) | 0.60, 0.61 | 0.60–0.62 for events 1–3, then 0.69–0.70 | 0.60, 0.85 |
| P(success \| previous success) / \| previous failure | 0.43 / 0.88 | event 2: 0.43 / 0.88; from event 4: about 0.73 / 0.63 | 0.85 / 0.85 |
| ambiguous decisions (0.1 < P < 0.9) | 64%, 54% | 54–64% at every event | 64%, 35% |
| forced decisions against the exact Gaussian law: max \|mean z\| (3–5 sequences incl. all-ones), max variance error | 2.8, 2.3% | 3.2, 2.8% | 2.8, 2.3% |
| observed decisions: gap to reweighted do(d) / to plain do(d) mean | 0.025 / 0.70 SD | 0.035 / 0.71 SD | 0.014 / 0.53 SD |
| calibration: max \|frequency − P\| over bins | 0.009 (≈ 2 SE) | 0.003 | 0.007 |
| per-axis coordinate mean, SD | (2.98, 0.46), (1.10, 0.62) | (3.65, 0.84), (0.83, 0.59) | (3.12, 0.75), (1.15, 0.77) |

**Encoding audit (DD3): motion-only, i.e. the D → X channel.** The accuracy of reading each decision from the motion alone, using the motion-only posterior prior(d) N(x; μ_d, Σ_d + σ²I) after adding noise of SD σ. This is not the Bayes posterior of the full law, which also uses the decision rule; with the rule and σ = 0, accuracy is 1.000. VP times are per axis (x / y).

| σ (data units) | 0 | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1.0 | majority class |
|:--|:--|:--|:--|:--|:--|:--|:--|:--|
| VP time t, x / y | 0 | 0.012 / 0.021 | 0.029 / 0.052 | 0.058 / 0.104 | 0.116 / 0.210 | 0.30 / 0.60 | 0.72 / 1.0 | |
| D₁ accuracy (core) | 1.000 | 1.000 | 1.000 | 1.000 | 0.998 | 0.990 | 0.952 | 0.593 |
| D₂ accuracy (core) | 1.000 | 1.000 | 1.000 | 0.999 | 0.994 | 0.963 | 0.868 | 0.612 |

- **Decisions are visible in the motion at the coarse scale.** A success sends the arm to a new waypoint, and a failure makes it recoil and retry, so the next block's path differs strongly. The mean paths are 0.7, 1.0 and 1.4 apart at steps 4, 9 and 16 of the next block, against a per-coordinate SD of about 0.33.
- **The motion-only posterior is ambiguous (0.2–0.8) in 0.0% of reference rows.**
- **The null control** reads at the majority baseline, as it should.
- **Consequence:** unlike C, a learned model does not need fine precision for its decisions to be readable from its motion. The precision link to C is weaker in D than in the first draft; the averaging (W4) and context-noise (P6) questions are the main ones.

**Figures** (`python -m visualization.plot_dataset_d`; each `.png` has a matching `.npz`):
- **fig40:** trajectories by decision sequence, and speed over time;
- **fig41:** the decision law against generated frequencies, and ambiguity for τ ∈ {0.1, 0.25, 0.5};
- **fig42:** branches after decision 1 under task logic, fixed waypoints and the null;
- **fig43:** the encoding audit;
- **fig44:** horizon statistics at H = 8;
- **fig45:** forward corruption of one row, standardised per axis;
- **fig46:** anatomy of one row;
- **fig47:** a gallery of eight rows;
- **fig48:** three H = 8 rows over time.

### 2.2 Findings that shape the plan

1. **The branches are well separated (fig42).** After a failure the arm recoils and returns to y ≈ 0; after a success it climbs towards the deposit. At mid-block their mean heights differ by 0.85 against an SD of about 0.33. Their average is a path that real rows rarely follow, so averaging (W4) should be clearly measurable. The strong-feedback setting proposed in the first draft (O1) is no longer needed.
2. **Uncertainty is spread over both branches.**
   - At event 2, P(success | previous failure) = 0.88 (a retry from close by) and P(success | previous success) = 0.43 (a loaded move to the deposit).
   - From event 4 the rates settle at 0.73 and 0.63.
   - Report calibration per event and per previous outcome, not only pooled.
3. **Scaling is per axis.** Standardise model inputs per axis with the mean and SD stored in `metadata.json` (core: mean (2.98, 0.46), SD (1.10, 0.62)), so that both axes have unit variance. A single pooled SD (1.52) would leave them at about 0.72 and 0.41 SD.
4. **The null removes only D → X.** Decisions still depend on the motion before them (exact accuracy 0.81 / 0.89 against majority 0.59 / 0.85). Null predictions must therefore be stated on the *following* motion.


### 2.3 How generated history reaches the next step: two channels

A sampler that conditions on a generated block passes its errors on through two channels. Their strength can be computed from the law. The numbers below come from the motion equations alone (spec §10: k = 0.03, γ = 0.35, mass 1 or 1.6). E0-S (§7) recomputes them exactly under the full law, including the decision feedback.

| Channel | What carries the error | Strength | Dial |
|:--|:--|:--|:--|
| **History → decision** | Progress s_h, the last position along the approach axis | A position error δ along the axis shifts the probit argument by δ/τ: 4δ at τ = 0.25, 20δ at τ = 0.05 | τ |
| **History → next motion** | The start state of block h + 1: the last position, and the velocity implied by the last two positions | An error δ in the final position alone, with the previous position unchanged, shifts the next block's mean path by up to 2.2δ (unladen) or 2.3δ (laden). An error shared by the last two positions shifts it by up to 1.0δ. The next block's first-step noise SD is only σ_f/m = 0.05 (unladen) or 0.031 (laden) | σ_f (process noise) |

**Consequences for the plan.**
- An error of 0.02 in the final generated position is small against the per-coordinate SD (about 0.33). It is still comparable to the first-step noise of the next block, so the motion channel can show a C-like effect even at τ = 0.25. Boundary continuity is therefore a metric (§6), and a process-noise experiment (E7-D) is kept as a contingent option.
- In the decision channel the law's readout is a smooth probit with full support. There is no fine fingerprint as in C. Exact conditioning is wrong only when the generated s_h is distributed wrongly (§8.2).

---

## 3. Model

One backbone serves every weak-link experiment, as in C (D8).

- **Tokens.** One token per time step (a 2D position) and one per decision, placed in time order: a block's L position tokens, then its decision token. That gives (H + 1) L + H tokens (50 at H = 2, 152 at H = 8).
- **Embeddings.** Each token carries a type (position or decision), its step index, and its own noise time. Position tokens use t_X of their block; decision tokens use t_D of their decision.
- **Network.** A bidirectional Transformer (width 128, depth 6, 4 heads, about 2M parameters, as in C). It uses relative or rotary time encoding, and per-token AdaLN conditioning on that token's noise time. A causal attention mask is *not* built in. Causality comes from the samplers and the training mixture, so that one network serves every sampler.
- **Outputs.** Clean positions, with VP preconditioning x̂₀ = α x_t + σ F as in C, and decision logits.
- **Loss.** Position MSE in per-axis standardised units (mean and SD from `metadata.json`), plus λ_D × BCE on decisions. λ_D = 1 is declared and fixed; a sweep is optional (E8-D; C's W6 was inconclusive).
- **Noise processes.** Cosine VP for positions (`processes/continuous_noise.py`, α = cos(πt/2), ancestral steps with the q-posterior variance) and absorbing masks for decisions (`processes/discrete_noise.py`), unchanged from C.
- **Training.** As in C: AdamW at 5 × 10⁻⁴ with warm-up and cosine decay, batch 1,024, fp32, EMA 0.999 with warm-up, and raw and EMA weights both saved; raw weights are primary (DD4). The step budget comes from an E0-D learning curve judged on sample metrics, not loss (C: 100k steps). Data are drawn online with a training seed stream.

### 3.1 Training noise-time mixture (DD5)

Every sampler in §4 queries only regimes listed here. The shares are drafts, fixed at E0-D and recorded in `run_config.json`.

| Regime | Noise times | Supports | Draft share |
|:--|:--|:--|:--|
| joint | all blocks and decisions at one t | joint parallel sampler | 30% |
| per-block independent | each block and decision its own uniform t | flexible and causal schedules, E3 arms with separate levels | 18% |
| block-AR, motion | blocks < h at t_ctx, block h at t, later blocks and decisions at 1 | block-AR motion step | 15% |
| block-AR, decision | blocks ≤ h at t_ctx, decision h at t, the rest at 1 | block-AR decision step | 8% |
| causal pyramid | noise time rising with position in the sequence; finished blocks may carry one context level in {0} ∪ [0.005, 0.3] (amended 2026-11-23) | causal / diffusion-forcing sampler | 15% |
| corners | everything clean except one token group | conditional tasks, endpoints, decisions-first second stage | 6% |
| decisions-first stage | all decisions at t, all motion at 1 | decisions-first cascade, first stage | 8% |

**Context noise t_ctx (revised).** In the two block-AR regimes, the past is clean (t_ctx = 0) half of the time. Otherwise its level is drawn **log-uniformly on [0.005, 0.3]** (widened from 0.2 on 2026-11-23: E0-S gives rule levels up to 0.247 at H = 4) with real forward noise added, the same level for every past block. The earlier range (0, 0.05] was too narrow, for two reasons:
- The no-tuning rule (§8.2) asks for a level that makes up the variance the generated history is missing. For a mean-step history at N = 4–8 this can exceed 0.05 (E0-S computes the range).
- E3's grid goes to 0.2.

E0-S checks that the rule's predicted levels sit inside the training range with margin. If they do not, the range is widened before training.

**Decisions-first share (revised).** The share rises from 3% to 8%. In C the X-first stage had 3% of draws, and the C report names regime density as a contributor to its weakness. 8% keeps that confound out of E2-D's order comparison.

---

## 4. Samplers and cost

| Sampler | Order | NFE |
|:--|:--|:--|
| joint parallel | all tokens denoised together over N steps | N |
| block-AR | for h = 0…H: denoise block h over N steps given the generated past, then decision h in one call | (H + 1) N + H |
| causal interleaved | a pyramid schedule; earlier tokens are always less noisy (block b lags by b × offset steps; decision h follows block h + 1) | N + H × offset (corrected 2026-11-23: H + 1 blocks have H lags) |
| decisions-first cascade | all decisions over N steps with motion fully noised, then all motion over N steps given the clean decisions | 2N |
| oracle versions | each sampler with the mean or sampling oracle, or a ladder rung (§5.3), in place of the network | as above |
| mixed-source (E3b) | block-AR in which the history blocks come from one denoiser (sampling oracle, mean oracle or network) and the decision and next-block steps from another | as block-AR |

- **The block-AR decision step uses one call (correction).** The decision is one binary absorbing token. Its context, the generated past, is fixed, and nothing else is being denoised. So every call returns the same probability, and the final draw is exactly a Bernoulli with that probability, however many steps are used. One call is exact; the earlier formula's H × N_D overstated block-AR's cost.
- **Context arms (E3).** Block-AR and causal samplers can report their generated past in the ways listed in §7.2 (arms A0–A9). Only the reported level differs between A0, A1, A3, A7 and A9; A2 also adds real noise.
- **Final projection (from C, report §6.5).** Every sampler can end with one extra network call that treats the finished sample as noisy at a stated level t_proj and keeps the network's estimate. t_proj is tuned on the holdout split. Its effect is judged on spread, boundary continuity and decision calibration together, never on one metric alone: being a posterior-mean step, it may shrink spread (E6-D).
- **Cost (DD6).** Comparisons run at matched NFE and are timed on one GPU type, over a budget sweep. Block-AR is about H + 1 times costlier per step.

---

## 5. Oracles and gate (DD1)

The target is a finite mixture over decision sequences, so an exact oracle is tractable at small H.

### 5.1 Exact posterior with per-token noise levels

The oracle must accept **a separate noise level for every block and every decision token**. Block-AR, causal and E3 samplers all need this. For a noisy state, with masked decisions summed over:
- **Posterior given $d$.** For each sequence $d$ consistent with the unmasked decisions, the Gaussian prior $\mathcal{N}(\mu_d, \Sigma_d)$ and the Gaussian observation give a Gaussian posterior $\mathcal{N}(m_d, S_d)$ for $x_0$, with evidence $Z_d$. Each block is observed as $\alpha_i x + \sigma_i \varepsilon$ at its own level; a block at $t = 1$ carries no information. This is still conjugate.
- **Decision-rule tilt.** Multiplying by $\prod_h \Phi(\pm(a_h \cdot x_0 - c_h)/\tau)$ tilts that posterior. Its normaliser is an $H$-dimensional normal probability in the projected variables $a_h \cdot x_0$.
- **Mean oracle.** Mixture weights $w_d \propto Z_d \cdot (\text{that probability})$, combined with tilted means. The tilted mean is $m_d + S_d A^\top \nabla_u \log P(u)$ at $u = A m_d$, where $A$ stacks the $a_h$; for $H = 1\text{–}2$ this is closed form or 2D quadrature. For a masked decision token the mean oracle returns that token's exact marginal probability, which is what a network's decision head learns. So parallel unmasking of several decision tokens with the mean oracle has the factorisation error of A.
- **Sampling oracle.** Draw $d \propto w_d$, then $x_0$ from the tilted Gaussian by rejection: propose from $\mathcal{N}(m_d, S_d)$ and accept with probability $\prod \Phi$. This is exact. The drawn $d$ is used for the decision tokens too, so the step is a coupled draw.

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-2-of-3.md
