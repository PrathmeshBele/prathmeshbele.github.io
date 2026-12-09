> Plain text version of "Dataset D Specification: Alternating Sequential Continuous-Discrete Generation", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_SPEC.html)

### 9.3 Oracles and gate

- **Preferred: a tractable target.** If segment dynamics are linear-Gaussian given the decisions, p(X \| do(D)) is Gaussian (with decisions set, not observed). If each decision depends on the past through a probit of a *linear* statistic of the past segment, the joint posterior over clean data given a noisy state is a finite mixture (over decision sequences) of Gaussians truncated by probit terms. That makes the posterior mean and posterior sampling computable exactly, or to numerical precision, for small H and K (for example H = 2, K = 2 needs bivariate normal probabilities). The Euclidean-distance sigmoid in §3 is not linear; replacing it with a signed-distance probit along the approach direction keeps the physical story and the tractability. **Decided 2026-11-20 and implemented (§10).** Only the *interventional* law X | do(d) is Gaussian; the observed conditional X | d is tilted by the probit factors, which the exact oracle includes.
- **Fallback: an empirical-bank oracle,** exact for the bank's law, as in C. Its limitation is worse in D: the continuous state has L × 2 × (H + 1) dimensions, far more than C's 10, so the bank posterior collapses onto single items at much higher noise. Report ESS on a (noise level × block) grid, and treat oracle results below the noise level where ESS ≈ 1 as bank lookups.
- **Gate G0-D (before training).** The sampling oracle through the unchanged sampler code reproduces the reference within floors for every sampler and N, on decision frequencies, decision calibration, downstream dispersion and the encoding-scale metric (DD3). Pass rule as in C: no value above 1.5 × q95 and at most 10% of tests above q95, on three evaluation seeds.

### 9.4 Metric revisions (supersede §7 where they conflict)

All metrics are two-sided against the reference, with floors (DD8).
- **Decision calibration replaces argmax DCS.** The generator gives p(D_h \| past) for every row. Report the log score and a reliability table of generated decision frequencies against the true probability, by probability bin; report frequency TV within the ambiguous band separately. Forcing the most likely decision is an error near the boundary (B's agreement illusion).
- **Branch averaging (the D analogue of chord collapse).** For each decision event, the fraction of downstream segments whose kinematic summary (for example peak acceleration or displacement) lies between the two branch-conditional distributions, outside both of their central 99% ranges. Primary readout for W4 in D, with a dispersion ratio as secondary (C: CDR alone can miss collapse).
- **Conditional dispersion ratio.** tr Cov of downstream segment features given (past summary, D_h), generated over reference. This is the D analogue of B's VR and C's CDR, judged with seed SEs and against the mean oracle.
- **Encoding-scale metric (DD3).** The fine-scale statistic through which the data encode D, at the scale the audit identifies.
- **Error A and Error B** as in §4, measured as calibration (A) and as decision-conditional downstream W1 and dispersion (B), each against both oracles.
- **Horizon drift:** every metric by event index h, to separate local error from accumulation.
- **CAR is exploratory only.** A decision legitimately informs future motion, so information about the future is not a causal violation. The interventional test (fix the past, set D_h, compare the downstream response with the simulator) is the causal check.

### 9.5 Draft experiments (predictions to be fixed in the log before data)

| ID | Question → candidate problem | Design (one variable changed) |
|:--|:--|:--|
| **E0-D** | Is the infrastructure sound? | Generator audit (DD2, DD3); oracle construction (§9.3); floors; Gate G0-D; a warmed GPU profile to set the training budget. A short learning-curve pilot sets the step budget, judged on sample metrics, not loss. |
| **E1-D (core)** | Does W4 appear as branch averaging, and does the learned model add error beyond the mean oracle? → P1 | Core setting H = 2, K = 2, one backbone, 3 training seeds. Samplers: joint diffusion (parallel), block-autoregressive, and causal/interleaved, over an NFE sweep. Learned results against both oracles, raw and EMA. |
| **E2-D** | Does joint diffusion accumulate less error than block-AR, at matched cost? → P6 | H ∈ {2, 4, 8} on the E1-D configuration (and, if the oracle allows, both oracles per H). Error by event index; matched NFE and wall-clock. |
| **E3-D** | What noise level should a sampler report for generated context, and does it depend on decision sharpness? → P6 | Block-AR and causal samplers with the past reported as exact (t = 0) against a matched noise level (tuned on the holdout split), crossed with τ ∈ {0.05, 0.1, 0.25} (amended 2026-11-22; plan §7). Directly tests the C finding in a sequential setting. |
| **E4-D** | What does supporting causal/AR conditionals cost? → P2 | Diagonal (joint-only) time distribution against the full per-block mixture, 3 seeds each. |
| **E5-D** | Do models keep the right decision uncertainty? → P1, W8 | Decision ambiguity Δ (τ_dec sweep) on the E1-D configuration: calibration and branch averaging as the boundary sharpens. |

**Deliberately not run at first:** the full H × K × R × κ grid (depth over breadth, as in C); K > 2 until K = 2 is understood; architecture comparisons (one backbone, as C's D8). A loss-weight sweep (W6) is optional: in C it moved precision, not dispersion.

### 9.6 Statements in §§1–8 superseded by this section

- §6, joint diffusion "(+) Zero exposure bias": joint samplers that unmask or denoise blocks in stages also condition on generated values; the noise level they report for them is tested in E3-D, not assumed.
- §7 item 1, DCS (argmax agreement): replaced by decision calibration (§9.4).
- §7 item 4, CAR: exploratory only (§9.4).
- §3 decision law (Euclidean-distance sigmoid): replaced by the linear-statistic probit of §10.
- §5 parameter ranges: experiments start at H = 2, K = 2, R = 1 and expand only as §9.5 requires.

### 9.7 Amendments (2026-11-22, second plan revision)

These amend §9.2–§9.5 after the literature reviews. Details and reasons are in [the plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md) (status note at the top) and the research log entry `PLAN-20261122-D-REV2`.
- **§9.4, decision calibration.** Split into two metrics:
  - *consistency given the full generated past* (per-row, the analogue of C's validity);
  - *calibration given the generated past before the block* (whole-dataset).
  Scoring against the full generated past rewards reading that past as exact, so it cannot judge E3-D. E3-D's primary metric is the second. Metrics are reported in three groups: per-row consistency, whole-dataset fidelity and interface diagnostics (plan §6).
- **§9.4, branch averaging.** The primary form is the share of generated rows whose exact motion-only posterior is ambiguous (0.2–0.8). The kinematic-summary form above is secondary.
- **§9.3, oracles.** Oracles must accept a separate noise level for every block and decision token. The gate adds four exactness checks for the oracle ladder and the closed-form noisy-context readout (plan §5.5).
- **DD5, support.** The context noise level in the block-AR regimes is drawn log-uniformly on [0.005, 0.2] (half of the draws; the other half clean). The decisions-first stage gets 8% of draws, not 3%.
- **§9.5, E3-D.** Run first on the exact oracles (E3a), then on learned models with all context arms (E3b). The prediction is mechanistic (plan §8.2): reporting a level helps whole-dataset decision fidelity only when the generated history is under-dispersed along the decision axis, by the closed-form amount, at the level given by a no-tuning rule.
- **New oracle-only experiments:** E0-S (interface sensitivity), E1a (2×2 oracle ladder), E2a (sampler-order map). **New sampling experiments:** E6-D (final-step refinement); E2d, exploratory decision remasking in the joint and causal samplers (FlowMol3 reports remasking helps a joint molecule generator). **Contingent or optional:** E7-D (process noise σ_f = 0.025), A5 (noise-unconditional model), E8-D (decision loss weight).
- **Pre-registration (DD9).** Four primary hypotheses H1–H4 with Holm correction; everything else secondary (logged prediction, no confirmatory claim) or exploratory (plan §8.1).


### 9.8 Amendments (2026-11-23, after the Phase 0 implementation)

Decided by the user after the oracles, metrics and samplers were built and tested (research log `IMPL-20261122-D-INFRA`, `AMEND-20261123-D-PHASE0`; plan status note).
- **§9.4, branch averaging.** G3 out-of-support (whole row) and a new per-event form (excess Mahalanobis of the block after the decision above the reference's 99.9% quantile) are the primary readout. The posterior-ambiguity form (§9.7) is reported without a verdict: it calls even the midpoint of two branch means decisively because the branch covariances differ.
- **§9.3, gate.** Soft rule unchanged (at most 10% of tests above q95). The hard rule applies to seed-averaged deviations, with a multiplier c calibrated on 200 null gates of exact law draws (95% quantile of the largest ratio), fixed before the gate is read.
- **DD5, support.** The context range is widened to [0.005, 0.3], and the causal regime lets finished blocks carry a context level.
- **§9.5, E3-D.** E3a adds one H = 4, τ = 0.05 cell; otherwise τ is varied at H = 2 and H at τ = 0.25.
- **Compute.** Oracle experiments are CPU jobs (about 42 local CPU-hours, an upper bound), run on the cluster only.

---

## 10. Implemented generator law (revised 2026-11-22)

Implemented in `datasets/dataset_d.py` with parameters in `configs/dataset_d_config.py`; tested in `tests/test_dataset_d.py` (21 tests); audited by `scripts/audit_dataset_d_generator.py`. The model, metric and experiment plan is [`docs/DATASET_D_PLAN.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md); a data report with figures is [`docs/DATASET_D_DATA_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_DATA_REPORT.md).

**Revision.** The 2026-11-20 version was revised after an independent review: the feedback now follows a pick-and-place task, the exactness statement was corrected, interventions were added, scaling became per axis, settings got separate random streams, and the decision window was restricted. The earlier splits (`data/dataset_D/v1`) were deleted. See the research log, `FIX-20261122-D-DATA`.

**State.** H binary decisions and H + 1 blocks of L = 16 positions in ℝ² (gripper), with K = 2. Larger K is deferred (ordered probit planned).

**Task logic.** The object is at (4, 0) and the deposit at (4, 2.5).
- **Block 0** heads to the object, not holding anything.
- **Success at the object (grasp):** the object is now held, and the next block heads to the deposit.
- **Success at the deposit (place):** the object is released, and the next block heads back to the object.
- **Failure:** the holding state is unchanged, and the next block retries the same waypoint.
- **Approach axis $e_h$:** the unit vector from the previous waypoint (home for block 0) to the current one; a retry keeps the previous axis.
- **Fixed-waypoint mode** (`goal_feedback = False`): the waypoint alternates by block index whatever the decisions.

**Motion in block $h$**, towards waypoint $g_h$:

$$v_{t+1} = (1-\gamma)\,v_t + \frac{k\,(g_h - x_t) + \sigma_f\,\varepsilon_t}{m_h},\qquad x_{t+1} = x_t + v_{t+1},\qquad \varepsilon_t \sim \mathcal N(0, I_2),$$

with $k = 0.03$, $\gamma = 0.35$ and $\sigma_f = 0.05$. The start is $x_0 \sim \mathcal{N}(\text{home}, 0.15^2 I)$ with $\text{home} = (0, 0)$, and $v_0 \sim \mathcal{N}(0, 0.05^2 I)$; $x_0$ is not recorded. Position and velocity carry over between blocks.

**Mass and kick.**
- The mass is $m_h = 1 + \kappa_{\text{feed}} \cdot 0.6$ while holding, and $1$ otherwise.
- After a failure, the next block starts with a velocity kick of $-\kappa_{\text{feed}} \cdot 0.5 \cdot e$ (backwards along the failed approach).
- $\kappa_{\text{feed}} = 1$ is physical. $\kappa_{\text{feed}} = 0$ gives unladen mass and no kick everywhere, so block 0 is identical in every setting.

**Decision at the end of block $h$:**

$$z_h = \frac{e_h\cdot \bar x_h - c_h}{\tau},\qquad P(D = 1 \mid \text{past}) = \Phi(z_h),\qquad c_h = e_h\cdot g_h - 1.0,\quad \tau = 0.25,$$

where $\bar{x}_h$ is the mean of the block's last $R$ positions. $R = 1$ by default, and $1 \le R \le L/2$ is enforced because the threshold is not adjusted for $R$.

**Exactness.**
- **Under an intervention**, with the decisions *set*: $X \mid \operatorname{do}(d) \sim \mathcal{N}(\mu_d, \Sigma_d)$ exactly (`trajectory_moments`).
- **Joint law:** $p(x, d) = \mathcal{N}(x; \mu_d, \Sigma_d) \prod_h \Phi(\pm z_h(x, d))$, and `decision_posterior` gives the exact $p(d \mid x)$.
- **Observed decisions:** the conditional $p(x \mid d)$ is the Gaussian *tilted* by the probit factors, not Gaussian. The audit confirms this. Rows with observed $d = (1, 1)$ are 0.03 SD from reweighted $\operatorname{do}(d)$ samples, but 0.70 SD from the plain $\operatorname{do}(d)$ mean.

**Interventions and continuation.** `sample(…, forced_decisions=…)` sets any subset of decisions (−1 means drawn). `sample(…, past={X, D})` continues from given blocks; the velocity is recovered from the last two positions.

**Stored per row:** positions X; decisions D; probit arguments Z (float64; use log Φ(±Z) for scoring, because float32 P rounds to exactly 1 in the tails); P; S; the waypoint index W of each block; and the mass M of each block.

**Splits** (`data/dataset_D/v2/<tag>/`):
- **Always written:** val (5k) and test (10k).
- **With `--large` (cluster):** reference (200k; the metric reference for every reported number) and holdout (200k; for tuning only).
- **Seeds:** each split's seed is derived from a base seed and the setting tag, so no two settings share a random stream.
- **Settings:** core (H = 2); h4; h8; and null (fixed waypoints, κ_feed = 0). In the null, motion does not depend on past decisions, but decisions still depend on the motion before them.
- **Model scaling:** per-axis mean and SD, computed on a separate stream, are stored in `metadata.json`. Core: mean (2.98, 0.46), SD (1.10, 0.62).

**Audit results** are in the plan (§2.1) and the data report. In brief:
- forced-decision moments match within 2.8–3.3 SE;
- calibration is within 0.009, about 2 SE;
- P(D₁ = 1) = 0.60, and at least 54% of decisions are ambiguous at every event;
- decisions are visible in the subsequent motion at the coarse scale: motion-only accuracy is 100% up to noise SD 0.1, and 87–95% at SD 1.


---

## 11. Next steps: execution plan (2026-11-22)

**Where we are.**
- **Done:** the data phase (generator, splits, audit, figures, 21 tests); the plan, revised after both literature reviews ([plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md), §9.7 above, research log `PLAN-20261122-D-REV2`); and the discussion brief.
- **Not built yet:** oracles, samplers, metrics, model.
- **What this section is:** the order of work from here to the D report. Each step says what it delivers, when it counts as done, what it costs, who does it, and when to stop and rethink. Experiment designs, metrics and predictions are in the plan (§5–§8); this section only sequences them.
- **Who does what:** I write and test code locally (CPU/MPS, `gnn_course_project` environment). You submit cluster jobs, because SSH needs your password, and paste the output back. The pattern is the same as C's push / submit / pull scripts.

### 11.1 Decisions needed from you before any code

| # | Decision | Default if you do not change it |
|:--|:--|:--|
| 1 | **Approve the E0-D budget (plan O4):** about 1.5–2.5 GPU-hours on the cluster, covering floors, the oracle-only experiments, the GPU profile and the 30k-step pilot | — (needs a yes) |
| 2 | Core size H = 2, L = 16; K = 2 only (plan O2, O3) | yes |
| 3 | The four primary hypotheses H1–H4 as worded in plan §8.1 | yes |
| 4 | Contingent runs (E7-D, A5) start automatically when their triggers fire; optional E8-D only on request (plan O5) | yes |
| 5 | E3 reports one shared context level as primary, separate levels as secondary (plan O6) | yes |

The full D programme (core about 13.5–14.5 GPU-hours, plan §7.3) is approved separately at step 9, after the profile gives real numbers.

### 11.2 Steps

**Phase 0: infrastructure and oracle-only science (no training)**

| Step | Work | Done when | Compute / who |
|:--|:--|:--|:--|
| **0. Housekeeping** | Add the τ = 0.05, 0.1, 0.5 settings to `SETTINGS` in `scripts/generate_dataset_d_splits.py` (σ_f = 0.025 prepared but not generated). Generate the small splits; re-run the audit per new setting (ambiguity share, calibration, encoding audit). Write `scripts/soc_push_dataset_d.sh`, `soc_pull_dataset_d.sh` and a `submit_d_*.sh` skeleton, following C's | Full test suite passes; audit JSON for every setting; research log entry | Local, minutes / me |
| **1. Exact oracles** | `samplers/oracle_samplers_d.py`: the posterior with a separate noise level per block and decision; the probit tilt; mean oracle; sampling oracle; the closed-form noisy-context readout; ladder rungs B0, B1, B2, B2c, B2c-f, B3 (plan §5) | The four gate checks of plan §5.5 pass as unit tests: B1 exact under do(d) at every N; B0 matches the closed-form recursion; the readout matches Monte Carlo; the per-token posterior reduces to single-t. Plus shape, dtype and seed tests | Local CPU / me |
| **2. Metrics and floors** | `evaluation/trajectory_metrics_d.py`: groups L, G and I, plus horizon drift and cost (plan §6). Floors from 200 × 5,000-row draws for every setting | Tests show the metrics separate reference samples from mean-collapsed, branch-blended, shuffled-decision and over-dispersed samples (required by AGENTS.md); floor files written per setting | Tests local; floors on the cluster or local CPU / me (+ you to submit) |
| **3. Samplers** | `samplers/sequence_samplers_d.py`: joint, block-AR (decision in one call), causal, decisions-first; context arms A0–A9; mixed-source; final projection; decision remasking (E2d); an NFE counter on every call | Smoke tests with both oracles at small N; NFE counts match plan §4 | Local / me |
| **4. Gate G0-D** | Sampling oracle through every sampler × N ∈ {1…64} × 3 evaluation seeds, on the primary metrics of both groups | Pass rule: no value above 1.5 × q95 and at most 10% of tests above q95. Logged as `EXP-…-D-G0` | Under 0.3 GPU-h / you submit. **Stop rule:** a failure is a code bug. Fix and re-run; read nothing else until it passes |
| **5. E0-S sensitivity** | `scripts/dataset_d_interface_sensitivity.py`: exact gains of the next decision and next motion with respect to history errors; DR_s and DR_v of the mean oracle at N = 4, 8, 16, 32; the levels the no-tuning rule asks for, per τ | A table in `outputs/dataset_d/e0s/`. The rule levels sit inside [0.005, 0.2]; if not, widen the training range (plan §3.1) before step 8 | Local CPU / me |
| **6. Pre-register the oracle predictions** | Write P-a to P-d (plan §8.2) and the E1a, E2a, E3a and H1 predictions in the research log, with numbers from step 5 | Log entry `PLAN-…-D-ORACLE` exists before step 7 is run | — / me, you review |
| **7. Oracle experiments** | E1a (ladder), E2a (order map), E3a (context arms under exact denoisers) | Results logged against the step-6 predictions. **Stop rule:** if E3a contradicts the derivation, find out why before any E3b design is fixed | Under 1 GPU-h / you submit |

**Phase 0c: model, pilot and budget**

| Step | Work | Done when | Compute / who |
|:--|:--|:--|:--|
| **8. Model and training code** | `models/sequence_transformer_d.py`, `processes/time_mixture_d.py` (plan §3.1 shares and context range), `scripts/train_dataset_d.py`, reusing C's EMA with warm-up, the checkpoint manager and health telemetry | Overfit test on 16 rows; save and resume restore optimizer, scheduler, EMA and RNG exactly; every sampler's queries fall in a declared regime (support test) | Local / me |
| **9. Profile, pilot, budget** | 1,000 warmed steps on the cluster GPU (fp32, bf16, compile); a 30k-step pilot with sample metrics every 5k steps. Fix the step budget by a rule written beforehand (for example, the step after which G1 and G3 change by less than 1 seed SE per 10k steps) | Real per-run cost; updated plan §7.3; **your approval of the full D budget** | About 1 GPU-h / you submit and approve |

**Phases 1–3: learned experiments (each preceded by its log entry)**

| Step | Work | Log first | Compute |
|:--|:--|:--|:--|
| **10. Core models** | E1-D (core, 3 seeds, raw and EMA), null control (1 seed); evaluate E1-D and E6-D | H2, E6-D and null predictions | ~2.5 GPU-h |
| **11. Sharpness and context** | Train τ = 0.1 and 0.5 (E5-D) and τ = 0.05 (E3), 3 seeds each; tune A1, A2, A6 and A9 on the holdout; compute the A7 rule on the holdout; evaluate E3b and E5-D on the reference | H3, with numbers from steps 5 and 7 | ~4.5 GPU-h |
| **12. Horizon, order and support** | Train h4 and h8 (E2-D) and joint-only (E4-D); evaluate at matched NFE and wall-clock; exploratory E2c (rollout beyond the trained length) and E2d (decision remasking) | H4, with numbers from E2a | ~4.5 GPU-h |
| **13. Contingent and optional** | Check the E7-D and A5 triggers (plan §7.2) and run if they fire; E8-D only if requested | Their predictions | up to 3 GPU-h |

**Phase 5: report**

| Step | Work | Done when |
|:--|:--|:--|
| **14. Report and review** | `docs/DATASET_D_MILESTONE_REPORT.md` with every number from committed code (DD11); a refreshed short literature search (most relevant work is under 12 months old); independent read-only verification (DD12, adapted from `docs/DATASET_C_VERIFICATION_PROMPT.md`); fixes applied; brief and AGENTS.md updated; D archived | The verification finds no verdict-changing error, or its fixes are applied and logged |

### 11.3 What to do first (this week)

1. **Approve the E0-D budget** (11.1, decision 1), or change the defaults.
2. **Steps 0–3 locally:** settings, oracles with their four exactness tests, metrics, samplers. No cluster time. A self-contained prompt for an agent doing this is in [`DATASET_D_IMPLEMENTATION_PROMPT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_IMPLEMENTATION_PROMPT.md).
3. **Steps 4–7 on the cluster** as one small batch: floors, gate, oracle experiments. After that we know whether D shows the effects at all, and with what numbers, before any model is trained.

### 11.4 Rules that apply at every step

- No prediction concerning model data is read before its log entry exists (DD9). Oracle results may inform later learned predictions.
- Tuning touches only the holdout split (DD10).
- Raw weights are primary, and EMA is always also scored (DD4).
- Every headline result uses 3 training × 3 evaluation seeds (DD7).
- Failed or inconclusive results stay in the log.
- Any surprise triggers an audit of generator, oracle, sampler, metric and seeds before interpretation.

> End of the document.
