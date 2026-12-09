> Plain text version of "Phase 3.0: do few-step robot policies lose fine motion detail on real demonstrations? A closed-form check on Robomimic", part 1 of 2. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-2-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_0_REPORT.html)

# Phase 3.0: do few-step robot policies lose fine motion detail on real demonstrations? A closed-form check on Robomimic

**Status (9 Dec 2026):** complete. All 16 estimate runs are done and checksum-verified. The verdicts come from a script whose rules were frozen before any estimate was read. Nothing here trains or runs a policy.

**Reviews:**
- **Verdict reading:** two attempts at Gemini's review failed (a 30-minute timeout, then a network error).
- **This report:** one Gemini review (8 findings, all checked against the files and fixed). It caught narrow number ranges, the exemption rules of the margins, and an overclaim about schedules "avoiding" the loss.

**Log entries:**
- the frozen plan and its rules: `PLAN-20261205-PHASE3-0`, `PLAN-20261209-P3-VERDICTS` (FINAL), `PREREG-20261209-AFTER-GO0`;
- the results: `EXP-20261209-P3-GO0-VERDICTS`, `EXP-20261209-P3-BUILD-COMPARISON`, `EXP-20261209-P3-REPLAY-FRESH`, `EXP-20261208-P3-REPLAY`.

---

## 0. The short version

### Why this check exists

**What Dataset E showed.** On a synthetic task with an exact law, a reverse diffusion step that uses only the posterior *mean* loses the fine, within-mode variability of the motion. Few steps make it worse. On E, this loss was the main error of every sampler.

**The question here.** Does the same thing happen to the robot policies people actually deploy, Diffusion Policy (DP) and flow-matching policies, trained on real demonstrations, at the call counts they ship with?

**Why the first answer can be cheap.** Training policies is expensive, but this question has a cheap first answer. Assume the policy's network is perfect (it returns the exact posterior mean) and that, given what the robot sees, the next action chunk is Gaussian. Then the variance a sampler keeps can be computed in closed form from the data's own covariance. If even a perfect network would not lose much, training policies to look for the loss is not worth it. If it would, the expensive phase (3.1) has a target.

**What this check is called.** It is "GO 0", one of the plan's go/no-go checks. Phase 3.0 also checked that the data, the simulator and the phase labels can be trusted, and picked a second, non-robot domain.

### Quick reference

| Item | What it is here |
|:--|:--|
| Data | Robomimic **Can** and **Square**, proficient-human (**PH**, 200 demos each) and multi-human (**MH**, 3 quality groups × 100 demos), in DP's own files |
| Action chunk | 16 future actions predicted from 2 observations; DP executes chunk steps 1–8 |
| Two action spaces | **abs**: absolute end-effector targets (DP's default for these tasks). **native**: the controller's delta commands |
| What is measured | **R_N** (retention): how much of the variance of the executed steps' *first differences* (step-to-step changes) a sampler keeps at N network calls |
| The yardstick | **E_N** (excess ratio): R_N divided by what the same sampler keeps of plain, structure-free noise at the data's own scale. E_N < 1 means the fine detail is lost more than generic noise would be |
| Deployed samplers (Tier A) | **DP-DDIM-lead** (DP's real-robot DDIM) at 8, 10 and 16 calls; **FM-Euler-u** (flow matching, Euler, uniform grid) at 4 and 10 calls |
| Verdict | **GO**: some cell is clearly below the 0.8 line (a loss worth measuring with trained policies). **NO-GO**: every cell clearly not. **UNCLEAR**: neither |
| Trust | GO can be trusted; NO-GO is weak (§4.4) |

### What we found

1. **Seven of the eight deployed-sampler verdicts are GO, and the eighth is UNCLEAR.** No Tier A verdict is NO-GO.
   - GO: Can (both samplers, both action spaces) and Square abs (both samplers), plus Square native for FM-Euler-u.
   - UNCLEAR: Square native for DP-DDIM-lead.
2. **In abs (DP's own action space), the predicted loss is large and consistent.**
   - In the primary cell (position, phases pooled), DP-DDIM-lead keeps 29–38% of the first-difference variance (E 0.40–0.45), and FM-Euler-u keeps 3–13% (E 0.07–0.17). Over all of their verdict cells E is 0.34–0.70 and 0.03–0.64.
   - This holds on both tasks, in all six MH groups, and under a different normaliser.
3. **For DP, most of the abs loss is there even at 100 calls.**
   - DP-DDIM-lead keeps only 48–52% at N = 100 (E 0.49–0.54). Its noise schedule stops at a smallest noise level that is larger than the tiny step-to-step changes of absolute targets in DP's normalised units.
   - Few steps add a further factor of 0.62–0.74 at 8–16 calls.
   - FM-Euler-u's loss, by contrast, is mostly few-step.
4. **In native (delta) actions, the predicted loss is small.**
   - In the primary cell, E is 0.76–0.93 at the deployed call counts (DP-DDIM-lead 0.86–0.93, FM-Euler-u 0.76–0.89). The GOs rest on one or two cells, and Square's DP verdict is UNCLEAR.
   - Under a z-score normaliser, native DP-DDIM-lead becomes NO-GO.
5. **Can a better solver or time grid remove the *excess* loss?** (The overall shrinkage that every few-step sampler has would remain.)
   - **In native, yes.** A quadratic DDIM grid, a quadratic flow grid or a tuned Karras grid show no excess loss from about 8 calls on Can, and from 4 calls on Square. The fine detail is then lost no more than structure-free noise would be, though up to about 60% of the variance is still shrunk away.
   - **In abs, no:** no grid tested shows no excess loss in every verdict cell (only Heun, below).
   - **Heun** formally "shows no excess loss" in abs at 4–8 calls, but only because it **over-disperses**: at 4–5 calls its output has tens of thousands of times the target variance. That warning binds by the frozen rule, but it is not evidence of a fix (§7).
6. **Clipping changes no deployed verdict.** DP clips its predicted clean chunk to [−1, 1]; this was checked by simulation.
7. **The data and labels can be trusted.**
   - The simulator reproduces the recorded dynamics (P-REP-0 holds).
   - Can's subtask tokens pass their checks. Square's do not, so Square uses gripper segments.
   - DP's very first absolute action of each demo is wrong; leaving out that chunk is the binding choice, and including it changes no verdict.
8. **Of the 27 predictions written before any data, 18 hold and 8 fail.** The 27th splits: the closed-form gate passed and the estimator gate failed. For GO 0 alone, 6 of 11 hold (§9).

### What follows

**The branch.** By the rule written before any estimate was read (`PREREG-20261209-AFTER-GO0`), a Tier A GO on Can means branch **(b)**:
- Phase 3.1 is limited to Can, with Diffusion Policy only.
- It runs GO 1 (do trained policies actually lose the detail?) and GO 2 (does it cost anything downstream?), plus a solver/schedule competitor check.
- Its cap is about 3 weeks, with a GPU budget the user approves. **GO 2 decides: if it fails, the thread closes.**

**What the warnings add.** The pre-registered check already covers Heun and DPM-Solver. The binding warnings add the schedule competitors in native: DDIM on a quadratic grid and the tuned Karras grid. The flow-matching quadratic grid also binds, but 3.1 is DP-only; how to treat it is a question for the user (§11).

**What needs separate approval.** Any method work (a learned or structured reverse covariance) needs separate, explicit approval. The 3.1 plan is written after the advisor meeting.

---

## 1. The question, in one picture

**What a policy does.** A diffusion or flow policy turns noise into an action chunk in N steps. At each step its network predicts the clean chunk, and the sampler moves part of the way there. The prediction is an average: the posterior mean of the clean chunk given the noisy one.

**Why few steps lose variation.** With many steps, the small moves add back the variation that each average removes. With few steps, they cannot. The sampler lands near the average, and the fine variation around it (the small, demo-to-demo differences in how a motion is executed) is lost first.

**What we can compute without training anything.**
- Take the covariance Σ of the next chunk given the observation.
- For each direction of Σ with variance λ, a sampler with a perfect network keeps a predictable share g_N(λ). Small-variance directions lose the most.
- So from Σ alone we can predict how much of each kind of variation a sampler keeps, at every N, for every sampler.

**What "fine detail" means here.** It is the variance of the **first differences** over the executed steps: the step-to-step changes a_k − a_{k−1} for chunk steps k = 1–8 (the first uses chunk step 0, the re-predicted previous action), in metres for position. Rotation is scored in each action space's own coordinates. The gripper is left out.

**Why closed form first.** Phase 3.1 measures the loss in trained policies, which costs GPU weeks. GO 0 asks the cheaper question first: would even a perfect network lose this detail?

---

## 2. Data, simulator and phase labels (steps 3.0a and 3.0b)

### 2.1 Data and code

**Data:** Robomimic Can and Square, PH and MH, in DP's own HDF5 files. These contain absolute-action files for both tasks, alongside the native delta files. All 12 sets were checked at the expected demo counts (PH 200, MH 300). DP's native files equal the Hugging Face v1.4.1 files exactly (largest difference 0.0) (`AUDIT-20261205-P3-ENV`).

**External code:** pinned at fixed commits. DP is used with its own environment (diffusers 0.11.1, torch 1.12.1); a recent environment is used for the estimator.

### 2.2 Can the recorded demos be trusted? The replay audit

**What the audit did.** Every demo (1,000) was replayed in two simulator environments (`audit_replay.py`):

| Check | What it asks | Result |
|:--|:--|:--|
| RF0 | Reset to a stored state and apply the stored action: does the simulator reach the stored next state? | **passes** on the rerun: object-position error p95 0.50–0.74 mm against a 1 mm limit, every set, both environments. The first run's flag came from our replay code reading a held (stale) observation; fixed in `fresh_observation` |
| RF1 | Are the stored observations fresh for their states? | passes: 100% of steps |
| RF2 | Does replaying the actions open-loop still succeed? | PH 98% (Square), 100% (Can) |
| RF3a | Do DP's absolute actions match the controller's goal? | **fails only at each demo's first step**: median 0.02 m and 0.07 rad off, max 0.06 m and 0.22 rad; every later step agrees to 10⁻⁷. DP's converter carries the comment "first step have high error for some reason" |

**What the RF3a failure means for GO 0.** The first difference at chunk index 1 uses index 0. So each demo's first chunk carries a jump of about 2 cm, against per-step changes of a few millimetres. The binding build therefore **leaves out each demo's first chunk** (1–3% of chunks). The build with it is reported beside it (§6.8).

### 2.3 Phase labels

**Why phases are needed.** GO 0 measures retention within a phase, because a residual covariance pooled over a switch would mix "when the switch happens" into "how finely the motion varies".

**How the labels are built** (`demo_tokens`):
- **Can:** the first subtask ends at the first rise of the simulator's grasp flag. Its checks pass: T1, a single rise before success, holds for 99% of PH demos; T2, a rise within the window after a close command, holds for 100%.
- **Square:** the subtask tokens fail both checks (T1 86.5%, T2 64.5%).
  - Contact comes a median of 9 steps after the close command, often beyond the window.
  - 27 demos show pad-contact flicker during insertion.
  - Square therefore uses **gripper segments** (open, closed, open again), as the plan prescribes. No rule was relaxed.

![Phase segments of the first 15 demos of each PH set](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/phase_tokens.png)

*Figure 1. Phase labels of the first 15 demos. Can (left): approach, then grasp-and-place. Square (right): gripper open, closed, open again (the third segment is short and has too few demos to get its own verdict). Data: `phase_tokens.npz`.*

**A determinism check.** The replay was rerun from scratch with the fixed code. The tokens it wrote are **byte-identical** to the ones every estimate used (`compare_tokens.py`).

---

## 3. How GO 0 predicts retention

### 3.1 Action chunks, and four ways to write them

**What a chunk is.** DP predicts 16 actions from 2 observations and executes steps 1–8 (step 0 re-predicts the previous action). A chunk can be written in four ways (`coordinates`):
- **abs:** the absolute targets (position plus a 6-number rotation). DP's default for Can and Square.
- **native:** the controller's delta commands (the original Robomimic actions).
- **chunk_delta:** targets relative to the current pose.
- **step_incr:** step-to-step increments.

**Normalisers.** Each is put into model units by a normaliser:
- **DP's** maps each coordinate's range to [−1, 1] for abs positions, and leaves rotations and native actions as they are.
- A **z-score** normaliser is reported beside it.

**Scoring.** Retention is always scored back in physical units through a map L: un-normalise, then take first differences (`score_map`).

### 3.2 The covariance of the next chunk, given what the robot sees

**What Σ is.** Σ_p is the covariance of the chunk given the observation and the phase p. It is estimated from the demos by **local linear regression** (`residual_covariance.fit`):
- For each chunk, every *other* demo contributes its nearest chunk in the same phase (by distance on the two stacked observations).
- A ridge regression on the K nearest predicts the chunk.
- The residuals, corrected for the fit's own leverage, give Σ.

**Members.** K and the ridge are chosen by cross-validation. Three neighbouring settings (half K, double K, the other kernel) form the "sensitivity members", and a verdict needs them to agree. A k-nearest-neighbour estimate is reported but never decides anything.

### 3.3 From Σ to retention: the closed form

**The per-direction share.** For a Gaussian direction of variance λ, the sampler's output variance with an exact posterior mean is g_N(λ). It is computed by replaying the sampler's own step arithmetic (`linear_map`, arms in `samplers.py`).

**Retention.** For a cell (task, action space, normaliser, sampler, N, coordinate group, phase):

> **R_N = Σ_i g_N(λ_i) w_i / Σ_i λ_i w_i**, with w_i = ‖L u_i‖² the weight of eigen-direction u_i in the scored quantity.

**Pooling.** The pooled cell pools phases as a ratio of chunk-weighted sums (`retention_tables`).

### 3.4 The yardstick: the excess ratio E_N

**Why R alone is not enough.** Every first-order sampler loses variance at 4–8 calls, whatever the data: even a direction at the prior's own scale keeps only 0.63 under DP's DDIM at N = 4. So "R below 0.8" alone would fire for any data set.

**The yardstick.** GO 0 compares R_N with what the same sampler keeps of **structure-free noise at the data's own scale**: white in time, with each coordinate at its marginal variance, scored with the same L. That is R_N^marg (`white_reference`).

> **E_N = R_N / R_N^marg.** White noise gives E_N = 1 exactly, whatever the normaliser. **E_N < 1 means the data's fine detail is lost more than generic noise would be.**

**Two more numbers per cell:**
- R_100 (the 100-call value);
- the few-step factor **F_N = R_N / R_100**, which is what a later comparison "the same policy at 100 calls" could see.

### 3.5 The samplers

| Tier | Sampler | What it is | Read at |
|:--|:--|:--|:--|
| A (deployed) | DP-DDIM-lead | DP's real-robot DDIM (diffusers 0.11.1, leading timesteps) | 8, 10, 16 calls |
| A (deployed) | FM-Euler-u | flow matching, Euler steps on a uniform grid (as in GR00T and π0) | 4, 10 |
| B (shipped at 100 steps, read "as if run fast") | HDP-cont, DP-DDPM | DDPM loops of Hierarchical Diffusion Policy and of DP's simulation setup | 4, 8, 16 |
| solver/schedule competitors | DDIM on a smoothed grid (DDIM-sm) or a quadratic grid (DDIM-quad); Heun; DPM-Solver++ (2M); FM-Euler on a quadratic grid | better integrators or time grids at the same call count | 4–16 |
| competitor | DP-tuned | 12 Karras-grid candidates (DDIM or DPM-Solver++), chosen on one half of the demos and scored on the other | 4–100 |
| report only | CP-teacher | Consistency Policy's EDM teacher sampler, as its pinned code runs it | 4–100 |

The arm definitions are in `samplers.py` and the closed form is checked against each library's own scheduler (§5).

---

## 4. How a verdict is read (rules fixed before any estimate was read)

### 4.1 Cells and families

**Verdict cells:**
- position and rotation;
- first differences of executed steps 1–8;
- the pooled phases, and each phase with at least 50 demos and 50 chunks.

**Families.** An arm's family is all its verdict cells at all its deployed N, for one task, action space and normaliser.

### 4.2 Uncertainty

**Half-samples.** Each set's demos are split into 500 halves, in 250 complementary pairs, and the whole estimate is redone on each half (`member_bounds`). The spread of log R and log E over halves gives a standard error.

**Two kinds of bound:**
- **upper bounds** use a family-wide simultaneous critical value (2.6–2.8 here), so that every cell in the family is covered at once;
- **the lower bound of E** is pointwise (1.645 standard errors).

### 4.3 Classes

Each cell gets a class (`classify`):
- **UNDER:** both upper bounds, of R and of E, are below 0.8. The fine detail is clearly lost, beyond generic noise.
- **NO-EXCESS:** the lower bound of E is at least 0.8.
- **UNCLEAR:** otherwise.

**Two conditions on the class:**
- **Members must agree.** All four sensitivity members must give the same class.
- **The stability guard** (`guard`) asks that the half-samples' centre lies near the whole-set estimate and gives the same class.

Otherwise the cell is UNCLEAR.

**Descriptive labels** on NO-EXCESS cells: GLOBAL (R low but no more than white noise), OVERSHOOT (R above 1.25), EDGE and so on.

### 4.4 Arm verdicts, and what can be trusted

**The verdict** (`family_result`):
- **GO** if some cell is UNDER (the GO window is the set of N with an UNDER cell);
- **NO-GO** if every cell is NO-EXCESS;
- **UNCLEAR** otherwise.

**Why GO can be trusted and NO-GO is weak.** Before real data, the estimator was checked on synthetic demos with a known answer (the recovery gate, `EXP-20261207-P3-G0EST-GATE`). It **failed as written**, and the user chose to go on under a waiver (`DEC-20261207-P3-G0EST-GATE`):
- **The upper bounds, which GO uses, covered the truth in 10 of 10 replicates** for both Tier A samplers. A GO is a one-sided screen and can be trusted.
- **The pointwise lower bounds, which NO-GO uses, did not.** Coverage was 0.51 pooled, 0.20 in the worst phase and 0.00 in the clear case: *these lower bounds are not calibrated*. A NO-GO therefore binds only when every cell clears extra margins (`bias_cells`): lower bound of E at least 0.90 and R at least 0.2, and at least 100 demos. Cells labelled OVERSHOOT or HIGH-EDGE are exempt from the first two margins, but not from the demo count. Otherwise the NO-GO is reported as "untrusted".

**How the results are counted.** No Tier A verdict here is NO-GO, so the weak side never decides anything below.

### 4.5 DP clips its prediction: the clip_sample check

**What clipping does.** DP's schedulers clip the predicted clean chunk to [−1, 1] at every step; the closed form ignores this.

**How it was checked.** DP's own pinned schedulers were run with clipping on and off (`run_arm`):
- on Gaussians built from each phase's covariance, centred on 4,000 real chunks;
- 16,000 trajectories per phase;
- the same random numbers for both runs.

**The rule** (`clip_flags`). A cell is forced to UNCLEAR if clipping changes its class, or moves R by more than 0.05, unless both versions are NO-EXCESS with OVERSHOOT.

**Bias of the check.** Centring on real chunks slightly *overstates* clipping, so any error leans towards UNCLEAR, never towards a false GO.

### 4.6 Early warnings: would something cheaper avoid the loss?

**The rule** (`early_warnings`). For every GO deployed arm, three kinds of warning are tested:
- **normaliser:** the same arm under z-scores;
- **representation:** the same arm in chunk_delta and step_incr;
- **solver/schedule:** each competitor arm at each N ≤ 16.

**Fires and binds.**
- A warning **fires** when every cell it reads is NO-EXCESS.
- It **binds** when, in addition, every cell has a lower bound of E of at least 0.90, R of at least 0.2 and at least 100 demos (`robust_no_excess`). Unlike the NO-GO margins, there is no exemption for OVERSHOOT cells, so a sampler that over-disperses can bind a warning.
- Binding warnings on a Tier A arm name competitors that the next phase must include.

### 4.7 The plain rule beside every verdict

**What it is.** A second, simpler reading (`secondary_rule`): NO-GO if the whole-set R lies in [0.8, 1.25] in every cell, else GO. It is reported beside each verdict, and each disagreement is named.

---

## 5. Checks that the machinery is right

**G0-CF (closed form against the libraries).** Each sampler's closed-form variance map was checked against the library's own scheduler, on Gaussian targets (`legacy_checks`):
- diffusers 0.11.1: 51 checks;
- diffusers 0.27.2: 31 checks;
- extension checks (DPM-Solver++ grids, the tuned candidates, Consistency Policy's own scheduler code): 106 checks.
- The grids are exact. Deterministic samplers agree to 8 × 10⁻¹⁴, and stochastic ones within Monte Carlo error (largest |z| 2.87 against a limit of 4).

**The estimator recovery gate.** It failed as written (§4.4); its result decides what the verdicts can be trusted for.

**GPU against CPU.** The production runs used one H100 NVL card. Before production, the GPU path was checked against the CPU on synthetic and real data, and the two cleared card families (A100, H100 NVL) agreed on real data to within 0.5% of the verdict-level allowance.

**The clip simulation against the closed form.** Without clipping, the simulation reproduces the stored closed-form R over 144 cells: z-scores with mean about 0, SD 1.15–1.21, worst cell 3.2% of R. This confirms the unit conversions and score maps.

**Input checks on every run.** Before any verdict was written, every run was checked:
- data fingerprint and source hashes matching its export;
- the right first chunk;
- 500 halves;
- float32 storage as recorded;
- no GPU eigendecomposition fallbacks;
- complementary half masks.

All 16 runs pass.

---

## 6. Results

### 6.1 The verdicts

**Tier A, the binding verdicts** (clean build, DP's normaliser). The primary cell is position, pooled phases.

| Task | Sampler | Action space | Verdict | GO window | UNDER cells | Primary cell at deployed N: R / E |
|:--|:--|:--|:--|:--|:--|:--|
| Can | DP-DDIM-lead | abs | **GO** | 8, 10, 16 | 18 of 18 | 0.29 / 0.40 (N 8), 0.35 / 0.41 (N 16) |
| Can | DP-DDIM-lead | native | **GO** | 8, 10 | 2 of 18 | 0.63 / 0.86 (N 8) |
| Can | FM-Euler-u | abs | **GO** | 4, 10 | 12 of 12 | 0.04 / 0.08 (N 4), 0.13 / 0.17 (N 10) |
| Can | FM-Euler-u | native | **GO** | 4, 10 | 2 of 12 | 0.35 / 0.76 (N 4) |
| Square | DP-DDIM-lead | abs | **GO** | 8, 10, 16 | 12 of 18 | 0.32 / 0.44 (N 8), 0.38 / 0.45 (N 16) |
| Square | DP-DDIM-lead | native | **UNCLEAR** | — | 0 of 18 | 0.62 / 0.89 (N 8) |
| Square | FM-Euler-u | abs | **GO** | 4, 10 | 9 of 12 | 0.03 / 0.07 (N 4), 0.12 / 0.16 (N 10) |
| Square | FM-Euler-u | native | **GO** | 4 | 1 of 12 | 0.34 / 0.81 (N 4) |

**Counts:** 7 GO, 0 NO-GO, 1 UNCLEAR.

**The plain rule** agrees with every Tier A verdict except Square native DP-DDIM-lead. There the plain rule says GO, because R lies below 0.8, but the main rule says UNCLEAR, because E's bounds sit just above the line.

> End of part 1 of 2. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-2-of-2.md
