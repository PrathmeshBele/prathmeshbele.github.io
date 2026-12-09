> Plain text version of "Dataset E Oracle-Phase Report: Action Plans with Amounts and Anticipatory Motion", part 1 of 2. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-2-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_ORACLE_REPORT.html)

# Dataset E Oracle-Phase Report: Action Plans with Amounts and Anticipatory Motion

**Status: mid-milestone report, 2026-11-28.** Updated 2026-12-02: §9.5 adds the plan_first confirmation run (`EXP-20261202-E-UNIFORM-CONFIRM`). Updated 2026-12-01: §9 adds the full oracle grid under uniform action noise (`EXP-20261201-E-UNIFORM-FULL`). Updated 2026-11-29: §8 now points to the finished learned phase ([`DATASET_E_LEARNED_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md)), and §7 adds a sampler-configuration caveat (`EXP-20261129-E-DDIM`). The oracle phase and stage 1 (the re-scoped step 4.0b) are complete. E stays open for a learned phase (stage 3), which needs a GPU profile and the user's budget approval first (`DEC-20261128-E-SCOPE`, `DEC-20261128-E-STAGE3`). This is not a closure: unlike D, E's formulation matches the intended question.

**Where the numbers come from.** Every number is from committed code and a stored result file:
- **Oracle phase:** `outputs/dataset_e/oracle/<S>/<cell>.json`, `floors.json`, `check.json` and `verdicts.json` (from `python -m scripts.dataset_e_oracle_verdicts`).
- **Closed form:** `outputs/dataset_e/phase4a/p4a_<S>_<part>.json`.
- **Stage 1:** `outputs/dataset_e/step4b/<S>/<cell>.json` and `verdicts.json` (from `python -m scripts.dataset_e_step4b_verdicts`).
- **E0-S:** `outputs/dataset_e/e0s/`.
- **Gates:** `outputs/dataset_e/phase2b/`.

The research-log entries named in each section hold the full tables. The corrections of `FIX-20261128-E-LOG` are applied throughout (§5).

**Evidence labels:**

| Label | Meaning |
|:--|:--|
| **[V]** | Pre-registered prediction, verdict from the verdict script |
| **[D]** | Holds by derivation, confirmed numerically |
| **[C]** | Closed form: Gaussian algebra per plan, no sampler run |
| **[S]** | Synthetic rows from a closed-form Gaussian, scored by the exact metrics |
| **[X]** | Measured on oracle sampler runs but not pre-registered (exploratory) |
| **[P]** | Post-hoc reading or interpretation |

## 1. What E is

A 2D tabletop episode: one gripper, one object, one goal, four action segments.

- **Row:** scene $S$, an 8-step approach $C_0$, then per segment an action $A_h \in \{\text{REACH}, \text{PUSH}, \text{PULL}, \text{GRASP}, \text{PLACE}\}$, its amounts $U_h$ (2 numbers) and 16 motion steps (gripper position and opening, object position).
  - That is 4 discrete tokens and 372 continuous numbers.
  - A grammar allows 142 plans.
- **Couplings, both ways:**
  - actions read the continuous state;
  - amounts read the state;
  - motion depends on the actions;
  - the transition at the end of a segment anticipates the next action (it moves to that action's pre-pose).
- **Two laws in one family:**
  - **F** (forward): the choice is made from the state, then the arm prepares.
  - **J** (joint, β > 0): the choice also reads how the arm is prepared, so plan and motion are selected together and there is no forward simulator.
  - β = 0 gives F exactly.
- **Exact oracles:** given the plan the motion is linear-Gaussian, so the joint law is a Gaussian per plan times probit choice factors. Every oracle is exact up to a reported RQMC error.
- **Lean settings used here:** F-core, J-core (main interest), J-no-anticipation (λ = 0: no anticipatory transition) and open-loop (choices ignore the state).

Spec: [`DATASET_E_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md). Data, calibration and audit: [`DATASET_E_DATA_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_DATA_REPORT.md).

**Rungs of the oracle ladder** (each is a reverse-step rule given the exact posterior):

| Rung | Step uses |
|:--|:--|
| B0 | posterior mean, then the ancestral q-posterior step: what an MSE-trained network computes |
| B1 | one moment-matched Gaussian (the mixture's exact mean and covariance): the best any Gaussian covariance head can do |
| B1-diag / B1-iso / B1-adpm | B1 with its covariance replaced by its diagonal / a per-row mean variance / Analytic-DPM's data-averaged scalar per call pattern (§3.7) |
| B2 | a plan drawn by its posterior weight, then that plan's mean |
| B2c | B2 plus the within-plan (tilted) covariance |
| B3 | exact sampler |

**Samplers** (NFE = network calls per row; H = 4):

| Sampler | Order | NFE |
|:--|:--|:--|
| joint ($\gamma$) | all tokens over $N$ steps; a masked action unmasks by time $t$ with probability $(1 - t)^\gamma$ | $N$ |
| plan_seq | $H$ action calls with motion unobserved, then motion over $N$ steps | $H + N$ |
| plan_first | actions over $N$ steps, then motion over $N$ steps | $2N$ |
| block_seg | segment-aligned block-AR; $C_h$'s transition is drawn **before** $A_{h+1}$ | $(H + 1)N + H$ |
| block_dec | decision-aligned block-AR (law F's generating order); each transition is drawn **after** the action it anticipates | $(H + 1)N + H$ |

**Metrics** (against exact per-row quantities, with floors at matched n):
- per-decision calibration, log score, next-action inconsistency (nac) and ambiguity (amb);
- out-of-support (oos) and too-typical (typ) rates of transition and whole-row log densities;
- motion noise: the mean squared recovered step innovation divided by the law's value, so law = 1;
- amount innovation, plan TV and grammar violations.

## 2. What was done

| Step | Log entry | Result |
|:--|:--|:--|
| Phase 1: generator, calibration, splits, audit | `AUDIT-20261124-E-DATA` | 9 settings; reference and holdout 200k rows each |
| Phase 2a: oracle core, exactness tests, timing | `EXP-20261125-E-2A-QMC` | prioritised RQMC GHK meets the precision criterion (b′) at 1,024 points |
| Phase 2b: samplers, metrics, floors, gate | `EXP-20261125-E-2B-GATE` | B3 gates pass in F-core, J-core and J-no-anticipation (3.3–5.4% of 390 tests above q95) |
| Job 2c: plan_seq, open-loop, B2c, E0-S | `EXP-20261126-E-2C` | gates pass; B2c precision met; E0-S surrogate N\* = 1–3 |
| Step 2d: §11 closed form | `EXP-20261126-E-2D` | B0 keeps 2–28% of the step-innovation variance at N ≤ 32 [C] |
| Oracle grid | `EXP-20261126-E-ORACLE` | 268 cells; X check plus predictions P-E1 to P-E7 |
| Step 4.0a, round 2, pre-run | `EXP-20261127-E-STEP4A`, `EXP-20261127-E-STEP4A-R2`, `EXP-20261128-E-STEP4B-PRE` | closed form for covariance shapes |
| Stage 1 (re-scoped 4.0b) | `EXP-20261128-E-STEP4B` | 62 cells: exact B1, and B1-diag/iso/adpm |

- Every cluster job ran the Dataset E tests first (48 → 133 tests over the phases).
  - One Phase-2b array (job 1196145) stopped at a failing test: a stale cached posterior, fixed in `FIX-20261125-E-ORACLE-CACHE`.
  - Every run whose results are used here passed all its tests.
- Compute (CPU, 8 threads per task):
  - the oracle grid took 37.5 task-hours of cell time (`PLAN-20261126-E-PHASE4`), against an estimate of about 80;
  - stage 1 took about 31 including tests.
- One recurring failure was node xcng1, which cannot load torch; jobs are submitted with `--exclude=xcng1`.

## 3. Results

### 3.1 Exactness

- **[V] X:** B3's whole-row log density matches the reference within ±0.04 nats in every setting (Stouffer z −0.13 for lp_row, −0.37 for innov_step). The weak Phase-2b hint (−0.2 to −0.3 nats) is not reproduced.
- **[V] Gates:** B3 passes through every sampler in all four lean settings, against a null-calibrated rule.

### 3.2 Main finding: B0 misses the motion noise in every sampler

- **[C] Prediction** (`EXP-20261126-E-2D`): B0 on a Gaussian keeps only part of each direction's variance. Small-variance directions keep about λ / (λ + σ²_{1/N}).
  - The per-step process noise is small next to the standardised scale.
  - So B0 keeps 0.000 / 0.015 / 0.046–0.052 / 0.097–0.107 / 0.164–0.180 / 0.255–0.281 of the law's step-innovation variance at N = 1 / 2 / 4 / 8 / 16 / 32.
- **[X] Measured on the oracle grid:**
  - At ≤ 84 calls per row, no B0 cell with a resolved plan keeps more than 0.452 of the law's step-innovation variance. The block orders keep at most 0.18.
  - Every row is too typical: lp_row excess +99 to +190 nats in cells with < 5% violations.
  - B2c restores it: innov_step 0.996–1.005, typ_row ≤ 0.004 in all 40 cells [V, P-E5c].
- **[V] P-E7** (dispersion against the Gaussian algebra) **failed as written.**
  - Innovations were within ±30% in 55 of 72 cells. The 17 misses are where motion is drawn before the plan is resolved (joint at N ≤ 4, block_seg's transition), where recovered "innovations" are misfit to the final plan.
  - typ_row was < 0.99 in 51 of 132 cells, all through stopped rows.
  - The plan_seq lp_row clause held (12 of 12 within 1%).
- **Figures:**
  - fig60: B0 motion noise against N, every sampler and setting, with the closed form and the B2c cells.
  - fig61: matched calls, J-core; one file per setting.

### 3.3 Sampler order at matched calls (B0)

All [X], J-core, budgets 9–84 calls (`EXP-20261126-E-ORACLE`, matched-call table).
- **Consistency:** nac excess is 0 for joint, plan_seq and block_dec at every budget (F and J). Only block_seg is inconsistent (N ≤ 4).
- **Low budgets (9–24 calls) trade two errors.**
  - block_dec is calibrated given its own past (true by construction [D]: its decision call sees exactly the reference's context; [V] P-E3a: 13 of 176 tests above q95, none hard) but distorts plan frequencies. Plan TV is 0.51 / 0.25 / 0.18 at N = 1 / 2 / 4 in J-core (q95 0.139).
  - plan_seq gets plan frequencies right but is miscalibrated given its motion ([V] P-E3b).
  - **[P] Reading:** B0's motion concentrates the state at each decision. Each decision is exact given that state, but state-dependent choice probabilities at concentrated states give wrong marginal plan frequencies.
  - So "calibrated given the generated past" does not imply "right plan distribution".
- **High budgets (44–84 calls):** calibration and plan TV reach floor for joint, plan_seq and block_dec. Joint and plan_seq keep 2.5–3.2× more motion noise than the block orders.
- **plan_first** is dominated by plan_seq at every matched budget.
- **Grammar violations under joint γ = 1:** 61–73% (N = 1), 20–27% (N = 2), 7–9% (N = 4), 2–3% (N = 8–9), ≤ 0.2% (N = 84).
- **Calibration averages differ:** this subsection's mean calibration averages decisions 1–4 (q95 0.030). Everywhere else calibration means average decisions 2–4 (J-core q95 0.035).
- **Figures:** fig61 (per setting) and fig62 (the two block orders).

### 3.4 Anticipatory blending and mode collapse (block_seg, B0)

- **[V] P-E1** (the narrow blending window from the E0-S two-mode surrogate) **failed in all four settings.**
  - In F and J the window is wider than predicted (nac excess 0.001–0.002 still at N = 4).
  - Open-loop at N = 1 is 0.009–0.012, against a prediction of > 0.2.
  - **[P] Why:** with five actions and unequal covariances, the B0 blend at small N sits nearest one mode. So block_seg **collapses** onto one next action instead of producing inconsistent rows.
- **[X] Collapse, plan TV at N = 1:** F-core 0.75 (every row takes GRASP at decision 2), J-core 0.94, open-loop 0.98.
  - B2 (exact plan, mean motion) brings it to 0.08–0.15. B2c reaches 0.03–0.07 at N = 1–2 in F-core, J-core and J-no-anticipation.
- **[V] P-E6 held:** block_dec and plan_seq B0 consistency does not depend on the law (0 tests above q95 under F and J). J's tilt on decision-aligned blocks is small (SD 0.12–0.19 nats [C]).
- **Figure:** fig63, the ladder.

### 3.5 What a Gaussian covariance can do (closed form)

`EXP-20261127-E-STEP4A`, `-R2`, `EXP-20261128-E-STEP4B-PRE`.
- **[C][D] Exact B1:** innovation dispersion 1.000 in every setting, order and N (1–20), and amounts equal to the law's. With the exact posterior covariance the sampler reproduces each plan's Gaussian at any N.
- **[C] Every coordinate-space structured covariance over-disperses the motion steps.** The cause is that positions integrate the steps: independent noise per coordinate is amplified in the step increments.

  | Shape | plan_seq N = 2 | N = 4 | N = 20 |
  |:--|:--|:--|:--|
  | diag | 200–393× | 59–97× | 8.7–11.8× |
  | iso | 380–700× | 171–200× (F-core, J-core) | — |
  | lr16 | 26–32× | 20–24× | 7–9× |
  | lr64 | 10–14× | 10–14× | 6–8× |

  - Only block_dec lr64 at N ≥ 2 is near 1 (0.996–1.07): its 82-coordinate blocks fit in rank 64.
  - iso's amounts are 1.36–1.66× at N = 4 and 1.03–1.13× at N = 8 (open-loop 0.85–0.89× at N = 4).
- **[S] Synthetic plan_seq rows:** every structured shape puts every row out of support, while decision calibration improves. This is the first sight of the dissociation in §3.7.
- **[C] Plan-independent bases fail; plan-dependent ones work.**

  | Basis | Motion steps | Amounts |
  |:--|:--|:--|
  | law-average, prior precision, increments, full-within-segment | 1.2–30× | — |
  | diagonal in the plan's own conditional Cholesky basis (B1-plan) | 0.999–1.015 | 1.00–1.37× |
  | diagonal in the plan's untilted basis (B1-act) | 0.999–1.015 | 1.04–1.37×; block_dec 1.000–1.257 |

  - B1-act does not restore F-core calibration [S].
- **[C] Autoregressive (Vecchia) shapes:**
  - Each coordinate regressed on the previous 2 motion steps plus anchors (amounts, object anchor states): motion 1.00–1.04.
  - Same-step only (ar0): 10–55× at N ≥ 2 and 38–159× at N = 1 in block_dec.
  - The Vecchia fit minimises KL(posterior ‖ approximation), the direction of Schäfer, Katzfuss and Owhadi's Eq. 2 (`LIT-20261128-E-ORDER`).
  - **Status:** the proposed scene-anchor fix for amounts was not computed. These shapes are diagnostics that locate the missing structure (time-local, about 2 steps plus anchors). They are not proposed as a method (`DEC-20261128-E-SCOPE`).
- **[C] Spectrum of B1's covariance:** the between-plan share of the trace is 0.43–0.55 for joint at t = 0.9, ≈ 0 by t ≤ 0.5, 0.31–0.51 for block_seg at t = 0.9 (J-no-anticipation 0.06), ≤ 0.07 for block_dec and 0 for plan_seq. This located where one Gaussian would bridge modes before stage 1 measured it.
- **Figures:** fig65 (shapes, per setting), fig66 (spectrum), fig67 (synthetic rows).

### 3.6 Stage 1: exact B1 through the samplers

`EXP-20261128-E-STEP4B`: 62 cells, all seven predictions hold.
- **[V] P-4B-1 [D]:** B1 has B2c's distribution at plan_seq N = 4 in all four settings (permutation null; above q95 in 0–2 of 39 tests, the null's own rate).
- **[V] P-4B-2 [D]:** B1 + block_dec is an exact sampler at N = 1, 2, 4 in F-core and open-loop (5.1% and 1.7% of 117 tests above q95, none hard).
- **[X] Wherever each call's posterior is near unimodal, B1 performs like B2c.** These cells are plan_seq, block_dec, block_seg at N = 8 and joint at N ≥ 8.

  | Metric | B1 | B2c | B0 |
  |:--|:--|:--|:--|
  | innov_step | 0.997–1.006 | 0.996–1.004 | 0.00–0.23 |
  | innov_amount | 0.97–1.09 | 0.96–1.03 | 0.00–0.77 |
  | typ_row | ≤ 0.004 | ≤ 0.004 | 0.97–1.00 |

  - [V] P-4B-3: under J, B1 block_dec's step innovation is within 0.55% of the law.
- **[V] P-4B-4 and [X]: the one failure is block_seg at small $N$**, which draws the transition $C_h$, anticipating $A_{h+1}$, before $A_{h+1}$ is decided.

  | B1 in block_seg | F-core | J-core | open-loop |
  |:--|:--|:--|:--|
  | oos_row at N = 1 / 2 / 4 / 8 | 0.519 / 0.134 / 0.010 / 0.000 | 0.695 / 0.239 / 0.018 / 0.000 | 0.691 / 0.456 / 0.123 / 0.007 |
  | plan TV at N = 1 (B2c) | 0.39 (0.05) | 0.53 (0.06) | 0.60 (0.08) |
  | amb excess at N = 1, decisions 2–4 | 0.020–0.026 | 0.025–0.036 | 0.057–0.058 |

  - The amb excess is above q99 in every decision. At N = 8 it is at most 3.8% of its N = 1 value.
  - **Control:** J-no-anticipation (same sampler, no anticipation) is clean at N = 1: oos_row 0.001, plan TV 0.037, amounts 1.00.
  - Its ambiguity excess of about 0.017 at N = 4–8 is measured against a nonzero law ambiguity (0.20–0.54) and is within its floors (q95 0.023–0.043 at 1,000 rows).
  - B0 and B2c have zero ambiguity excess in the same cells.
  - **[P] Mechanism:** $C_h$'s posterior is a mixture over the next action, and one Gaussian bridges its modes. Recovery by $N = 8$ agrees with the modes resolving at $t \approx 0.5\text{–}0.7$ (E0-S). No Gaussian covariance removes this error; it belongs to the order.
- **[X] Joint γ = 1:** B1 fixes the motion noise (innov_step 0.998–1.057) but keeps the discrete factorisation error at small N. Grammar violations are 3.9–6.9% at N = 4 and 0.1–1.2% at N = 24; amounts are 1.15–1.25× at N = 4.
- **[X] Under J, block_dec's full floor rule is exploratory:**
  - J-core passes (6.0%).
  - J-no-anticipation fails on one tail count (typ_t4: 3 rows in 1,000 against an allowance of 1). At N = 2 its lp_row (1.51 against B2c's 0.12) is above q99, and this is gone at N = 4.
  - J-core's decision-1 log-score excess is shared by B2c, so it is the J tilt, not B1.
- **Figures:**
  - fig68: block_seg against N, with the J-no-anticipation control and B2c hollow.
  - fig69: motion noise of B0, B1 and B2c in every stage-1 cell.

### 3.7 Analogues of existing variance fixes

**Definitions** (exact forms checked in the papers: `LIT-20261128-E-VARIANCE`):
- **B1-diag** is the exact-mean optimum shared by Improved DDPM's learned variance (unconstrained v), SN-DPM and NPR-DPM.
- **B1-iso** is one variance per row and noise-time group. It is not Analytic-DPM.
- **B1-adpm** is Analytic-DPM generalised to per-token noise times: one scalar per noise-time group and sampler call, averaged over 512 held-out rows, clipped at σ²/α². By Tweedie's formula this equals Analytic-DPM's scalar with the exact posterior; the derivation is ours.

**Results**, in F-core and J-core at plan_seq N = 4, 20 and block_dec N = 2:
- **[V] P-4B-5: every row is out of support** (oos_row 1.000 in all 18 cells), and motion steps are over-dispersed 8.9–339×.
  - The sampled plan_seq cells match the closed form within 0.8%.
  - block_dec N = 2 first appeared 11–18% (diag) and 4–5% (iso) above the stored closed form. The stored values used the tilted per-plan target, while block_dec's blocks are untilted given the past.
  - **[C] Resolved** (`EXP-20261128-E-UNTILTED`): with the untilted target the sampled cells match within 0.6–0.9% under F, where it is exact, and 1.5–1.6% under J.
- **[X] Per-row adaptivity buys nothing:** B1-adpm and B1-iso agree within 0.1% (plan_seq) and 1.9–3.1% (block_dec N = 2).
  - **[P] Reading:** given the plan, the posterior covariance does not depend on the noisy values. So with every action revealed, a per-row variance varies only through the plan.
- **[V] P-4B-6, the dissociation:** B1-diag's decision calibration is within law noise (signed mean 0.015 / 0.017, against the law rows' mean |deviation| of 0.019 / 0.028 at 1,000 rows), against B0's 0.050 / 0.063, while every row is out of support.
  - **[X]** B1-iso and B1-adpm also break anticipation consistency at plan_seq N = 4 (nac_e2 0.063 F-core, 0.040 J-core; the law's is 0).
- **[V] D-adpm** (derivation check) holds trivially: no entry is clipped. The exact posterior variance is far below σ²/α² at these times.
- **Figure:** fig70.

### 3.8 Verdicts at a glance

| Prediction | Verdict | Note |
|:--|:--|:--|
| X (B3 exactness) | holds | |
| P-E1 (blending window) | fails | collapse instead of inconsistency; window wider |
| P-E3 (calibration) | fails | (c) only: under open-loop, calibration tests plan frequencies |
| P-E4 (matched calls) | fails | dispersion order at 2 of 20 pairs |
| P-E5 (ladder) | fails | (a) only: the typ floors' null is misscaled away from the law's value; no error found |
| P-E6 (law dependence) | holds | |
| P-E7 (dispersion) | fails | per-plan algebra assumed a resolved plan |
| P-4B-1 to P-4B-6, D-adpm (stage 1) | all hold | |

fig64 shows the oracle-phase verdicts. The common cause of the oracle-phase failures [P] is that the per-plan algebra is accurate to within 3% wherever one plan is live when the motion is drawn, and fails where it is not.

## 4. What we infer

1. **Two separable error sources, both measured with exact oracles on this dataset.**
   - **Covariance error.** The posterior-mean step drops most of the motion noise [C][X]. One correctly shaped Gaussian per call removes it in every order except block_seg [V][X].
   - **Order × anticipation error.** A sampler that draws continuous tokens anticipating a discrete token not yet decided faces a mixture posterior. A Gaussian step bridges its modes (out of support, ambiguous next actions, wrong plan frequencies), and a mean step collapses onto one mode.
     - It shrinks with N, is absent without anticipation [V][X], and no single Gaussian per call removes it at small N (by N = 8 exact B1 recovers).
     - This is the hybrid-specific candidate for the learned phase's problem statement.
2. **Existing variance fixes are the wrong shape for integrated continuous tokens.**
   - At their exact-mean optima, the diagonal (Improved DDPM / SN-DPM / NPR-DPM) and isotropic (Analytic-DPM) variances restore decision calibration but over-disperse motion steps by one to two orders of magnitude [V].
   - A decision-only evaluation would call them a success. The size depends on the integrator-like motion: tokens that are not integrated may show much less [P].
3. **The missing structure is local in time and depends on the plan** [C]. It is diagonal in the plan's own basis, or about 2 steps plus anchors in an autoregressive factor. This is recorded as a diagnosis, not as a proposed method.
4. **Plan-first against co-evolving** has no single winner at matched calls under B0 [X]. block_dec wins conditional calibration, and plan_seq wins plan frequencies at low budgets. Joint and plan_seq keep more motion noise at high budgets.
5. **Law F against J** does not change sampler consistency at a resolvable level in the lean settings [V, P-E6], because J's tilt is small.

**Predictions for the learned phase** (to be logged with numbers before training; spec §10):
- an MSE-trained network will inherit B0's missing motion noise;
- the two existing-method arms will over-disperse motion as their oracle optima do;
- learned block_seg will show the order × anticipation failure at the N where B1 and B0 do.

## 5. Corrections applied (from `FIX-20261128-E-LOG`)

1. **P-E7:** typ_row < 0.99 in 51 (not 52) of 132 cells. The matched-call calibration means average decisions 1–4 (q95 0.030); elsewhere decisions 2–4.
2. **Step 4.0a:**
   - iso amounts are 1.36–1.66× at N = 4 and 1.03–1.13× at N = 8 (not "near the law");
   - diag at N = 20 is 8.71–11.84×.
3. **Round 2:** B1-plan motion reaches 1.015 at N = 20; its amounts are 1.00–1.37×.
4. **Naming:** the "law row" of the synthetic tables is the **law-approximation row**, i.e. the 1,000-row synthetic Gaussian with exact moments (calibration 0.020 / 0.031 / 0.021 / 0.038). It is not the 10,000-row reference (0.007 / 0.009 / 0.005 / 0.013).
5. **Pre-run:**
   - ar0 block_dec is 10–55× at N ≥ 2 (38–159× at N = 1);
   - ar0 amounts are 0.70–1.00;
   - tilted anchored-shape amounts are 1.15–1.17 at N = 2 and 3.9–5.4× at N = 1 (untilted ar2a 1.21–1.24 and 3.9–10.2×);
   - B1-act is 4.3–16.8% cheaper than B1;
   - the scene-anchor fix was proposed, not computed.
6. **Spec §10:**
   - H-E1's "±0.1 in dispersion ratio" is meaningless when B0's step-innovation ratio is 0.015–0.45;
   - H-E3 needs τ variation and context-noise arms that the lean scope lacks.
   Both are rewritten in the spec (§10).

## 6. Literature context (verified sources only; no novelty claim)

Sources were checked on fetched pages (`LIT-20261128-E-VARIANCE`, `LIT-20261128-E-ORDER`).
- **Few-step reverse kernels become non-Gaussian** for mixture data:
  - DDGAN (ICLR 2022): "the true denoising distribution becomes more complex and multimodal";
  - GMS (NeurIPS 2023);
  - GMFlow (ICML 2025).
  E's block_seg result is an instance specific to the generation order and the anticipation, measured with exact oracles.
- **Learned and analytic reverse variances** (Improved DDPM; Analytic-DPM, ICLR 2022; SN-/NPR-DPM, ICML 2022; OCM) are diagonal or isotropic. None discusses trajectory data.
- **Structured reverse covariance:** K-DCT is for images. Temporally correlated forward noise or priors exist for time series and motion planning (Biloš et al., ICML 2023; Structured-Diffuser). They are not reverse covariances.
- **Order in hybrid or multimodal diffusion:**
  - the Hybrid Diffusion Planner (RA-L 2026) denoises plan and trajectory jointly and says this avoids "multimodal confusion", with no order ablation;
  - Discrete Forcing (preprint) compares some orders without a continuous-then-discrete or joint variant;
  - MiDi, Interleaved Gibbs Diffusion and adaptive-order masked diffusion address order for other reasons.
- **No source found states the order × anticipation blending failure.** That search was 58 tool calls by one agent. It is not evidence of absence: a novelty claim would need a systematic search and the user's approval.

> End of part 1 of 2. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-2-of-2.md
