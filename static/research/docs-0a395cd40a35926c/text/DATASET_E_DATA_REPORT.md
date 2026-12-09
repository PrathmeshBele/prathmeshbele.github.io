> Plain text version of "Dataset E: What the Data Look Like", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_DATA_REPORT.html)

# Dataset E: What the Data Look Like

**Data report, 24 November 2026.** This report shows the Dataset E data, explains what each picture means and records how well the data follow their law. It covers the generator only: no oracle and no model has been run on E yet. The law is in [E specification](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md) (v2) §2–§5. Figures come from `python -m visualization.plot_dataset_e`. Each figure has a matching `.npz` file of the plotted numbers in `figures/dataset_e/`, and all figures are drawn from the val split. Other numbers come from:
- `data/dataset_E/v1/calibration.json`;
- `outputs/dataset_e/audit/<setting>.json` (computed on the 200,000-row reference split unless a val or test split is named);
- the split metadata;
- the research-log entries `AUDIT-20261124-E-PREVIEW`, `AUDIT-20261124-E-PREVIEW2` and `AUDIT-20261124-E-DATA`, which also list every pre-registered expectation and its outcome.

---

## 1. In one paragraph

Each example is a 2D tabletop episode: one gripper, one object and one goal region. The arm carries out a plan of **four actions**, chosen from REACH, PUSH, PULL, GRASP and PLACE. Each action has **continuous amounts**: a push distance, a grip force, a place location. Between actions, the arm **moves towards the next action's starting pose and gripper opening** (anticipation). Two laws share one family:
- **Law F (forward).** Each action is decided from the object's offset to the goal, then the arm moves. It is a forward process: decide, then move.
- **Law J (joint).** The decision also depends on how the arm is already prepared, and the arm prepared for that decision. There is no forward simulator: plan and motion are generated together, "everything affects everything".

One knob, β, moves from F (β = 0) to increasingly joint versions of J. Nine settings vary that knob, the choice sharpness τ and the anticipation λ, and include two controls where actions ignore the motion. Every quantity is linear-Gaussian given the plan, and choices are probit. So every probability needed later can be computed exactly.

---

## 2. Anatomy of one example

![One J-core episode](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig50_episode_J-core_PUSH-PULL-GRASP-PLACE.png)

**Figure E1. One J-core episode (val row 0): PULL > GRASP > PLACE > PUSH.**
- **Left:** the 2D path. The gripper path goes light to dark through the approach $C_0$ and segments 1–4. The object is dashed, the goal region is the yellow disc, and a marker sits at each decision (shape = action).
- **Right, top:** gripper opening $w$ over the 72 steps.
- **Right, bottom:** gripper position relative to the object.
- **Shading:** grey is the 8-step approach $C_0$; blue are the transition phases (steps 11–16 of each segment), where the arm prepares for the next action.

A row stores:
- **Scene $S$ [4]:** object start $q_0$ and goal centre $g$.
- **Actions $A$ [4]:** four action tokens.
- **Amounts $U$ [4, 2]:** two amounts per action.
- **Motion:** the 8-step approach $C_0$ and four 16-step segments of $(p_x, p_y, w, q_x, q_y)$. That is 372 continuous numbers and 4 tokens.

Each 16-step segment has three phases:
- **align** (4 steps): move to the action's contact pose;
- **act** (6 steps): carry out the action;
- **transition** (6 steps): move to the *next* action's pre-pose and pre-shape.

How to read the example:
- **Approach.** The arm ends on the far side of the object ($p_x - q_x \approx +0.3$) with the opening near 0.4. That is the PULL pre-pose, prepared before the first decision.
- **PULL.** It drags the object 0.24 to the left.
- **Transition to GRASP.** The arm opens wide ($w \approx 1.2$), which is GRASP's pre-shape.
- **GRASP and PLACE.** It closes on the object and carries it to the goal region (PLACE location $(2.77, 0.34)$).
- **PUSH.** It moves round to the near side ($p_x - q_x \approx -0.3$) and pushes.
- **End.** After the last action the arm lifts to the neutral pose (0.9 above the object).

The probabilities of the chosen actions given the state were 0.854, 0.993, 1.000 (forced) and 0.898. Alongside each row the generator stores exact quantities that are never shown to models: the decision features, the prepared-arm readout, the float64 log choice factors and the plan index.

---

## 3. What episodes look like

![J-core gallery](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig51_gallery_J-core.png)

**Figure E2. One real J-core episode per plan type.** There is one gallery per setting (`fig51_gallery_<setting>.png`) and one episode figure per plan type for F-core, J-core and J-strong (`fig50_episode_*`).

The panels show the vocabulary at work:
- PUSH and PULL slide the object along x;
- GRASP + PLACE lift it into the goal region;
- REACH repositions the gripper above and behind the object without contact.

Grammar: after GRASP the arm is holding and only PLACE is allowed. That leaves **142** allowed 4-action plans, 33 of which end while holding.

![Gripper paths](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig56_paths.png)

**Figure E3. Gripper paths relative to the object start, coloured by the first action (150 val rows per setting).**
- **λ = 1 settings:** paths fan out by action: PUSH along the x axis, GRASP/PLACE upwards, REACH to the hover region up and to the left.
- **J-no-anticipation:** transitions converge on the neutral pose above the object, whatever comes next.
- **Open-loop and independent:** the first action ignores the scene, so the colours mix.

---

## 4. How actions are chosen

At each free decision the utilities are:
- b_PUSH = −0.3 + 2.5 Δ;
- b_PULL = −0.45 − 2.5 Δ;
- b_GRASP = −0.8 + 1.5 Υ;
- $b_{\text{REACH}} = 0$.

Here $(\Delta, \Upsilon)$ is the object's offset to the goal at the end of the previous act phase. Under J each utility also loses $(\beta/2)\lVert r - m_k \rVert_W^2$, where $r$ is the prepared arm (position relative to the object, and opening) and $m_k$ is action $k$'s nominal pre-pose. The choice is the argmax of $V_k + \tau e_k$ with Gaussian $e_k$ (probit).

![Actions by position](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig52_actions.png)

**Figure E4. Action shares by position (top) and the eight most frequent plan types (bottom), per setting (val).**

| Setting | REACH | PUSH | PULL | GRASP | PLACE | plans with freq $\ge 10^{-4}$ | most frequent plan (share) |
|:--|--:|--:|--:|--:|--:|--:|:--|
| F-core | 0.273 | 0.262 | 0.085 | 0.194 | 0.186 | 98 | PUSH > GRASP > PLACE > REACH (0.247) |
| J-weak | 0.279 | 0.266 | 0.109 | 0.178 | 0.167 | 111 | same (0.191) |
| J-core | 0.290 | 0.284 | 0.156 | 0.150 | 0.119 | 130 | same (0.080) |
| J-strong | 0.277 | 0.309 | 0.192 | 0.142 | 0.081 | 142 | PUSH > PULL > REACH > GRASP (0.013) |
| J-sharp | 0.303 | 0.285 | 0.156 | 0.144 | 0.112 | 130 | PUSH > GRASP > PLACE > REACH (0.076) |
| J-soft | 0.269 | 0.281 | 0.151 | 0.166 | 0.133 | 132 | same (0.084) |
| J-no-anticipation | 0.366 | 0.214 | 0.032 | 0.198 | 0.190 | 89 | same (0.313) |
| open-loop | 0.210 | 0.210 | 0.210 | 0.210 | 0.160 | 142 | GRASP > PLACE > GRASP > PLACE (0.063) |
| independent | 0.210 | 0.210 | 0.210 | 0.209 | 0.160 | 142 | same (0.062) |

(Reference split, 200,000 rows per setting.)

- **F-core is task-driven.** The goal is usually to the right of and above the object, so the first action is PUSH (0.669) or GRASP (0.239). Once the object is at the goal, the last action is mostly REACH (0.565). One plan, push, grasp, place, then reposition, makes up a quarter of the rows.
- **Coupling spreads the plans.** As $\beta$ grows, the prepared arm takes a larger say. Choices follow the arm as well as the task: more PULL, less GRASP/PLACE, and a flatter plan distribution ($98 \to 111 \to 130 \to 142$ plans above $10^{-4}$). In J-strong no plan exceeds 1.3%.
- **J-no-anticipation differs in its action mix, not only in its anticipation.** At $\lambda = 0$ the arm waits at the neutral pose, which is not equally close to every action's pre-pose. Its proximity cost $\lVert \text{neutral} - m_k \rVert_W^2$ is 8.1 for REACH, 10 for GRASP, 14 for PUSH and 19 for PULL (hand arithmetic from the configured poses and scales). So REACH is favoured (0.366) and PULL nearly vanishes (0.032). Comparisons between J-core and J-no-anticipation must condition on the plan (§9).
- **Open-loop and independent:** each free choice is uniform over the four allowed actions. Plans with two free decisions (GRASP > PLACE > GRASP > PLACE) therefore get $(1/4)^2 = 0.0625$, as observed.

**Choice sharpness.** The share of free choices whose largest factor probability is below 0.9 (target T2 for F-core: 40–60%) is:
- 0.526 in F-core;
- 0.293 in J-core;
- 0.082 in J-sharp (τ = 0.045);
- 0.580 in J-soft (τ = 0.3);
- 0.038 in J-strong.

Under J this readout uses the stored factors, which condition on the prepared arm. The arm has already moved towards the chosen action, so the factors look sharper than the law's conditional given the past. That is why T2 is reported, not required, for J (user decision 2026-11-23). The law's conditionals come from the Phase-2 oracle.

---

## 5. How the arm anticipates the next action

![Prepared arm by next action](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig53_readout.png)

**Figure E5. The prepared arm just before each free decision, coloured by the action that follows (val).** Top: position relative to the object. Bottom: x position against opening.
- **$\lambda = 1$:** four clusters, one per next action:
  - REACH at the hover point $(-0.8, 0.6)$, open;
  - PUSH at $-0.3$ with $w \approx 0.6$;
  - PULL at $+0.3$ with $w \approx 0.4$;
  - GRASP at $0$ with $w \approx 1.2$.
- **$\lambda = 0$ (J-no-anticipation, independent):** one cluster at the neutral pose $(0, 0.9)$ with $w \approx 1$, whatever comes next.

PUSH, PULL and GRASP sit only 0.3 apart in position. GRASP lies at their midpoint, so only the opening separates a PUSH/PULL blend from a GRASP.

![Transitions by next action](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig57_timecourse.png)

**Figure E6. Transition phases coloured by the next action (F-core, J-core).** Opening (top) and gripper-to-object distance (bottom). Within six steps the paths split by next action.

**How separated the next-action modes are (target T3: closest pair 4–8 Mahalanobis SD at step 16).** For every λ = 1 setting, the closest pair is REACH–PUSH:

| Readout | Closest-pair separation |
|:--|:--|
| Conditional on a fixed past (the calibrated readout) | 7.53–7.61 SD |
| Marginal over the data | 7.48–7.76 SD |
| λ = 0 settings | 0.00–0.01 SD (no anticipation) |

The modes are distinct but not trivially so. When a diffusion model generates a noisy transition, the next action is ambiguous at high noise and becomes clear as the noise falls; the Phase-3 analysis turns this separation into the step count N\* at which mean-step samplers stop blending.

---

## 6. Amounts

![Amounts](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig54_amounts.png)

**Figure E7. Amounts per setting (val).** Left: PUSH/PULL distance against the goal offset Δ at the decision. Middle: GRASP force. Right: PLACE location minus goal.

- **State-dependent settings:** distances are linear in the state:
  - PUSH d = 0.2 + 0.8 Δ + noise;
  - PULL d = 0.2 − 0.8 Δ + noise.

  In F-core the PUSH distance has mean 0.706 and SD 0.404; PULL has 0.408 and 0.173.
- **Open-loop and independent:** distances ignore the state and are drawn from N(0.706, 0.405²), F-core's PUSH mean and SD from the calibration stream. That gives 4.0–4.1% negative distances (T6 reported only; user decision 2026-11-23).
- **J-strong: 7.55% negative PUSH/PULL distances** (1st percentiles −0.14 on val), above T6's 2%. Under strong coupling PUSH is chosen whenever the arm is at the PUSH pre-pose, even when the goal is behind the object (Δ < 0). The state-dependent distance is then negative: the blue points below zero in the J-strong panel. This is a property of the law at strong coupling, not a generator error. T6 is reported, not required, for J-strong (user decision 2026-11-24).
- **Other state-dependent settings:** 0.05–0.78% negatives (F-core 0.11%, J-core 0.41%, J-soft 0.78%).
- **Contact matches the commanded amount:** the act-phase object displacement minus d has mean −0.002 and SD 0.036 for both PUSH and PULL. Without contact the object's increments have SD 0.0050, the configured object noise.

---

## 7. Calibration: how the values were fixed

All "(cal)" values were set on the cluster, on three separate calibration seed streams, before any split was written. Each step searched a grid declared in `configs/dataset_e_config.py`. Among the grid points meeting every target, it took the one closest to the spec's v1 values. If no point met every target, the run stopped with status "fail" and wrote no data.

![Calibration](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig55_calibration.png)

**Figure E8. Calibration readouts.**
- **Left:** step response, T4.
- **Middle:** closest-pair separation over the noise grid, T3 (the circle is the choice).
- **Right:** flip share and acceptance against β under J, with the three flip-share bands and the chosen β values.

| Step | Chosen values | Targets |
|:--|:--|:--|
| 1. Dynamics (deterministic) | double pole $\rho = 0.3$: spring gain 0.49, damping 0.91; opening gain 0.35 | T4: align 96.9% in 4 steps, act and transition 99.6% in 6, approach 99.96% in 8, no overshoot, free and holding alike |
| 2. Noise | force 0.02, opening 0.08, object 0.005 | T3: closest pair REACH–PUSH 7.53 SD |
| 3. Choice (law F) | $\tau_0 = 0.15$, PULL intercept $-0.45$, GRASP intercept $-0.8$ | T1: min share 0.085 (PULL); T2: 0.522; T6: 0.09% |
| 3b. Open law | state-free distance $\mathcal{N}(0.706, 0.405^2)$ | T6 reported only |
| 4. Coupling (law J; $s_p = 0.3, s_w = 0.2$) | $\beta_{\text{weak}} = 0.01$, $\beta_{\text{core}} = 0.056$, $\beta_{\text{strong}} = 0.562$ | T7 flip share 0.132 (band 10–20%), 0.419 (30–50%), 0.704 (60–80%); J-core T1 min share 0.119; T6 required for J-weak and J-core, reported for J-strong |

**Flip share** (T7) is the share of accepted free decisions whose argmax changes when the proximity term is removed, with the same utility noise. It measures how much of the choice the prepared arm decides. It rises with $\beta$ to a plateau of 0.772 ($\beta \ge 5.6$), so the strong band sits near the top of what this mechanism can reach. J-sharp and J-soft reuse $\beta_{\text{core}}$ at $0.3 \tau_0$ and $2 \tau_0$.

**Four targets were relaxed by user decision.** None was loosened by the code itself:

| Target relaxed | Decision | Reason |
|:--|:--|:--|
| T2 (choice sharpness) | τ grid extended downwards, target kept | it was met at no point of the first grid |
| T6 (negative distances), open-loop and independent | reported only | their state-free distances give 4% negatives |
| T2 for J-core | reported only | the J factors condition on the prepared arm |
| T6 for J-strong | reported only | see §6 |

The research log entries are `FIX-20261123-E-CAL-TAU`, `-OPEN`, `-JT2` and `FIX-20261124-E-CAL-STRONG-T6`.

**Generation.** Law F and J-no-anticipation (J at λ = 0 is a forward process) are sampled forward. Law J is sampled by exact rejection from a uniform plan prior. Its acceptance (reference split) rises with β:

| Setting | Acceptance |
|:--|--:|
| J-weak | 0.0113 |
| J-core | 0.0451 |
| J-strong | 0.513 |
| J-sharp | 0.0511 |
| J-soft | 0.0355 |

Under F, rejection would accept exactly 1/142 ≈ 0.0070.

Splits per setting:
- val: 5,000 rows;
- test: 10,000 rows;
- reference: 200,000 rows;
- holdout: 200,000 rows.

All were generated on CPU in float64 (motion stored as float32), torch 2.15.0. The reference and holdout splits (346.8 MB each per setting, about 6.2 GB in total) stay on the cluster.

---

## 8. Checks that the data follow their law

Expectations were written in the research log before any data (`IMPL-20261123-E-PHASE1`, `FIX-20261124-E-AUDIT-NULL`).

| Check | Result | Verdict |
|:--|:--|:--|
| F-core: plan probabilities sum to 1 (Rao–Blackwell, $4 \times 10^6$ proposals) within 3 SE | $0.9930 \pm 0.0035$ | met |
| F-core: forward sampling equals rejection from the uniform prior (plan TV $\le$ null q95; max mean $\lvert z \rvert \le 4.5$) | TV $0.022 \le 0.032$; max $\lvert z \rvert = 2.31$ | met |
| F-core: rejection acceptance $= 1/142$ | 0.007085 vs 0.007042, $z = 0.86$ | met |
| J-no-anticipation: the same three | sum $0.9969 \pm 0.0038$; TV $0.019 \le 0.027$; max $\lvert z \rvert = 2.15$; acceptance $z = 0.14$ | met |
| J: generation acceptance $= \sum Z_a / 142$ implied by the plan probabilities | $z = -0.44$ (core), $+0.86$ (weak), $-0.80$ (strong), $-0.19$ (sharp), $+0.46$ (soft) | met |
| J: acceptance above $1/142$ and rising with $\beta$ | $0.0113 < 0.0451 < 0.513$ | met |
| Recovered step noises standard normal | variance 0.9967–1.0022 in every setting | met |
| Recovered scene and amount noises standard normal | met under F, the open law and J-no-anticipation; under J the scene mean is $-0.02$ to $-0.065$ | **expectation wrong** (see below) |
| Contact: displacement within 10% of $d$; no-contact SD = object noise | $-0.002 \pm 0.036$; 0.0050 | met |
| Plan frequencies against plan probabilities, every setting (reference split, null including the reference's error) | 8 of 9; **F-core $0.0119 > 0.0117$** | **not met for F-core** (see below) |

**Scene noises under J.** Under J, whether a proposal is accepted depends on its scene and amounts, so their marginals are tilted away from $\mathcal{N}(0, 1)$ by construction. Only forward laws keep them standard normal. The expectation should have been stated for proposals, not for accepted rows. The check's purpose, exact recovery of the noises, is met by the forward settings and by the round-trip and Jacobian unit tests.

**Plan frequencies.** The plan probabilities under F and J have no closed form. They are estimated by Rao–Blackwellisation: weights $\prod P(a_h \mid \cdot)$ averaged over proposals from a uniform plan prior.
- **The original null was too strict.** It treated that estimate as exact. On the preview, three test-split checks failed that null and passed once the estimate's own error was included (`AUDIT-20261124-E-PREVIEW2`). The audit now reports both nulls.
- **F-core's remaining miss** comes from a few rare plans ($n = 200{,}000$ rows; per-plan $\chi^2$ with the reference SE included):

| Setting | $\chi^2$, all plans ($\text{df} \approx 141$) | $p$ | $\chi^2$, plans with $p \ge 10^{-4}$ | $p$ | rare plans, observed / expected rows |
|:--|--:|--:|--:|--:|--:|
| F-core | 204.1 | 0.0004 | 122.0 (df 100) | 0.067 | 224 / 210.2 |
| J-core | 146.6 | 0.36 | 116.5 (129) | 0.78 | 85 / 71.6 |
| J-weak | 103.1 | 0.99 | 78.9 (108) | 0.98 | 230 / 228.5 |
| J-strong | 152.8 | 0.24 | same | 0.24 | — |
| J-sharp | 164.6 | 0.085 | 116.1 (129) | 0.79 | 69 / 52.2 |
| J-soft | 157.2 | 0.17 | 142.2 (131) | 0.24 | 89 / 94.5 |
| J-no-anticipation | 163.2 | 0.097 | 110.1 (85) | 0.035 | 193 / 178.4 |
| open-loop (exact probabilities) | 136.9 | 0.58 | same | 0.58 | — |
| independent (exact probabilities) | 151.0 | 0.27 | same | 0.27 | — |

  The excess comes from plans whose estimated probability and standard error are both about 0, yet which occur in the data. In F-core, one plan occurs twice (z = 6.7) and another four times (z = 3.3). Such plans get their mass from rare regions of the scene and noise that the uniform proposals can miss. The estimate is then too low and its SE too small. Rare plans appear more often than estimated in 5 of the 6 settings that use the estimate, mostly by 1–2σ, the direction this explains. The settings with exact probabilities show no excess. For F-core, the checks that do not use the estimate all pass.

**Conclusion.** There is no evidence of a generator error. At 200,000 rows, the plan-frequency check is limited by the precision of the estimated reference for rare plans, not by the samplers.

---

## 9. What this means for the next phases

- **The data are ready for the oracle phase.**
  - Every setting is generated, audited and frozen: calibration status "pass", seeds per split in the metadata.
  - val/test are reproducible: the data-stage rerun gave the preview's val acceptances to every stored digit.
- **The J oracles stay exact.** The proximity term is quadratic in the arm position, but its quadratic part is common to all actions and cancels in the argmax comparisons. So J's choice constraints are linear in the continuous variables (spec §3.5), and the Gaussian-times-probit machinery covers both laws. Within one decision the constraint noises are correlated, so E needs its own tilt module (spec §6).
- **Stored plan probabilities.** The Rao–Blackwell plan probabilities are not reliable for plans below 10⁻⁴. An oracle or metric that needs them should integrate each plan directly or use plan-specific importance sampling.
- **Under J, the stored factors are not conditionals.** Choice calibration and next-action consistency under J must be scored against the law's conditionals from the oracle (spec §8).
- **The J-core vs J-no-anticipation contrast is confounded by the action mix** (PULL 0.156 vs 0.032). Use plan-conditional or reweighted comparisons.
- **J-strong's amounts include 7.6% negative distances.** Metrics on amounts compare against the law's own conditional, so this does not bias them. It should be stated wherever J-strong's "push" is read as a physical push.
- **The coupling sweep has its full range.** Flip shares 0, 0.13, 0.42 and 0.70 run from forward to strongly joint, near the 0.77 ceiling of this mechanism.

---

## Reproduce

All compute runs on the cluster (CPU, partition `long`). The Dataset E tests run first in every job.

```
scripts/soc_push_dataset_e.sh
# preview: tests, calibration, val/test, audit, figures (about 30 min)
ssh xlogin 'cd /mnt/scratch/p/<user>/hybrid_diffusion_research && STAGE=preview sbatch --partition=long scripts/submit_e_phase1.sh'
# data: adds reference/holdout, audit on reference (about 47 min)
ssh xlogin 'cd /mnt/scratch/p/<user>/hybrid_diffusion_research && STAGE=data RB_PROPOSALS=4000000 RB_SEED_OFFSET=11 sbatch --partition=long scripts/submit_e_phase1.sh'
scripts/soc_pull_dataset_e.sh
```

Jobs behind this report:
- 1189963 (preview, calibration of record);
- 1190138 (data stage).

Code:
- `configs/dataset_e_config.py`
- `datasets/dataset_e.py`
- `scripts/calibrate_dataset_e.py`
- `scripts/generate_dataset_e_splits.py`
- `scripts/audit_dataset_e.py`
- `visualization/plot_dataset_e.py`
- `tests/test_dataset_e.py` (24 cases)

> End of the document.
