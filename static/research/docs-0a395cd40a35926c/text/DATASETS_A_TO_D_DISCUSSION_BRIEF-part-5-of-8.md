> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 5 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-4-of-8.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-6-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

### 8.9 What it means

- The average step's missing spread carries over to trajectories, now as missing **fine** motion noise that position and decision scores do not see.
- E shows the coupling failure D could not: **continuous tokens that anticipate a discrete choice must not be finished before that choice at coarse budgets.**
- A variance fix must have the right shape: correlated in time and dependent on the plan.
- The literature review for E (v4) found the mechanism itself to be prior art. A within-mode measurement against held-out data, and calibration of decisions that read generated continuous data, were not found, within a search that stopped at its budget.
- This led to the **problem statement** for the next phase (v2.1, confirmed 5 December; [problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)), framed beyond robotics with robotics as the main testbed. It has three tiers: first measure the fine-detail loss on real data at about 16 calls or fewer; then its cost for the decisions that read it; only then a method. Phase 3.0 is the first tier (§9). The pre-read of 11 December narrows this: the main domains are tables and robots, and the order of work is set by a short test before starting, not by these tiers. The Robomimic check (the first tier) and the Robomimic training continue alongside the three papers (§1.4).

---

## 9. Phase 3.0: would deployed robot policies lose fine motion detail? (real data, closed form)

### 9.1 What we asked

E showed, on synthetic data with an exact law, that an average step loses the fine motion variability within a mode. Does the same happen to the robot policies people actually deploy, **Diffusion Policy** (DP) and **flow-matching** policies, trained on real demonstrations and run at the call counts they ship with?

**Why the first answer can be cheap.** Training policies is expensive. But assume the policy's network is perfect (it returns the exact posterior mean) and that the next chunk of actions, given what the robot sees, is Gaussian. Then the variance a sampler keeps can be computed in closed form from the data's own covariance. If even a perfect network would not lose much, there is no point training policies to look for the loss. If it would, the expensive phase (3.1) has a target. This check is called **GO 0**. Nothing in Phase 3.0 trains or runs a policy.

### 9.2 Data, simulator and phase labels

- **Data:** Robomimic is a standard benchmark of simulated robot-arm tasks with human demonstrations. **Can** (pick up a can and place it in a bin) and **Square** (pick up a square nut and fit it on a peg), in DP's own files: **PH** (proficient human, 200 demos each) and **MH** (multi-human, 3 quality groups × 100 demos). All 12 data files checked (both tasks and both demo sources, in their action formats) have the expected demo counts.
- **Action chunk:** DP predicts 16 future actions from 2 observations and executes chunk steps 1–8.
- **Two action spaces:** **abs**, absolute end-effector targets (DP's default for these tasks); and **native**, the controller's delta commands.
- **Can the demos be trusted? A replay audit** of all 1,000 demos in the simulator (replay checks RF0–RF3a):

| Check | What it asks | Result |
| --- | --- | --- |
| RF0 | reset to a stored state and apply the stored action: is the stored next state reached? | passes on the rerun (object position error, 95th percentile, 0.50–0.74 mm against a 1 mm limit). The first run's flag came from our replay code reading a stale observation; fixed |
| RF1 | are stored observations fresh? | passes, 100% of steps |
| RF2 | does replaying the actions open-loop still succeed? | PH 98% (Square), 100% (Can) |
| RF3a | do DP's absolute actions match the controller's goal? | fails **only at each demo's first step** (median 0.02 m and 0.07 rad off); every later step agrees to 10⁻⁷. So each demo's first chunk is left out of the binding build (1–3% of chunks). Putting it back changes no binding verdict (it lowers some phase-0 rotation values, because the faulty first action raises that phase's rotation spread by 38% on Square), so leaving it out is the cautious choice |

- **Phase labels.** Retention is measured within a phase, because a covariance pooled over a switch would mix "when the switch happens" into "how finely the motion varies". Can's subtask labels pass their two checks: a single rise of the simulator's grasp flag before success (99% of demos), and a rise soon after a close command (100%). Square's do not (86.5% and 64.5%): contact comes a median of 9 steps after the close command, and 27 demos flicker in and out of contact. So Square uses **gripper segments** (open, closed, open again). A rerun of the replay wrote byte-identical labels.

### 9.3 How GO 0 predicts what a sampler keeps

**Derivation 5: retention from the data's covariance.**
1. Estimate Σ, the covariance of the next chunk given the observation and the phase, from the demos. For each chunk, the nearest chunks of *other* demos in the same phase are found, a local linear regression predicts the chunk, and the leftovers (residuals) give Σ. Settings are chosen by cross-validation, and three neighbouring settings must agree.
2. For a Gaussian direction with variance λ, a sampler with a perfect network keeps a predictable share $g_N(\lambda)$ of it, computed by replaying the sampler's own step arithmetic (a one-number recursion like the one in §2.3, for each library's exact scheduler).
3. What is scored is the **fine detail**: the variance of the step-to-step changes $a_k - a_{k-1}$ over the executed steps (position in metres, and rotation), through a scoring map L. With $u_i$ the directions of Σ and weights $w_i = \lVert L u_i \rVert^2$,

$$R_N = \frac{\sum_i g_N(\lambda_i)\, w_i}{\sum_i \lambda_i\, w_i}.$$

**Why R alone is not enough: the excess ratio.** Every first-order sampler loses variance at 4–8 calls whatever the data; even a direction at the prior's own scale keeps only 0.63 under DP's DDIM at N = 4. So GO 0 compares R with what the same sampler keeps of **structure-free noise** at the data's own scale (white in time, each coordinate at its own variance), $R_N^{\text{marg}}$:

$$E_N = R_N / R_N^{\text{marg}}.$$

White noise gives E = 1 exactly. **E below 1 means the fine detail is lost more than generic noise would be.** Two more numbers per cell: $R_{100}$ (100 calls), and the few-step factor $F_N = R_N / R_{100}$.

**Samplers.**
- **Tier A (deployed):** **DP-DDIM-lead**, the DDIM sampler (a deterministic first-order sampler) that DP uses on real robots, with its library's "leading" spacing of time steps, at 8, 10 and 16 calls; **FM-Euler-u**, flow matching with Euler steps on a uniform time grid (as in the GR00T and π0 robot models) at 4 and 10 calls.
- **Tier B (shipped at 100 steps, read "as if run fast"):** the stochastic DDPM loops of the Hybrid Diffusion Planner (HDP, Høeg et al., a published planner that generates symbolic plans and motion together; the Phase 3.0 report calls it "Hierarchical Diffusion Policy") and of DP's simulation setup.
- **Competitors:** better solvers or time grids at the same calls: DDIM on a smoothed or a quadratic grid (more steps near the clean end), Heun (a second-order solver), DPM-Solver++ (2M) (a popular multistep solver), flow Euler on a quadratic grid, and a tuned **Karras grid** (a family of grids that packs steps near the clean end, with an exponent ρ; chosen on half the demos, scored on the other half).
- **Normalisers:** DP maps each absolute position coordinate's range to [−1, 1] ("DP's normaliser"); a **z-score** normaliser (subtract the mean, divide by the SD) is reported beside it.

**How a verdict is read** (rules frozen before any estimate was read).
- Uncertainty comes from 500 random halves of each set's demos.
- A cell is **UNDER** when the upper bounds of both R and E are below 0.8 (the loss is clear, beyond generic noise); **NO-EXCESS** when the lower bound of E is at least 0.8; otherwise **UNCLEAR**.
- A **verdict cell** is one sampler, call count, coordinate group (position or rotation) and phase (or phases pooled). An arm is **GO** if some cell is UNDER; **NO-GO** if every cell is NO-EXCESS; otherwise UNCLEAR.
- **Early warnings** ask whether something cheaper (another normaliser, action format, solver or grid) shows no excess loss. A warning **fires** when every cell it reads is NO-EXCESS, and **binds** (so the next phase must include that competitor) when every cell also clears extra margins: lower bound of E at least 0.90, R at least 0.2, and at least 100 demos.
- **Why GO can be trusted and NO-GO is weak.** Before real data, the estimator was tested on synthetic demos with a known answer, and it failed that test as written. The user chose to go on under a waiver. The upper bounds (used by GO) covered the truth in 10 of 10 replicates. The lower bounds (used by NO-GO) did not (coverage 0.51 pooled, 0.20 in the worst phase). So a NO-GO binds only when every cell also has a lower bound of E of at least 0.90, R of at least 0.2, and at least 100 demos.
- **Checks on the machinery:** each sampler's closed form matched the library's own scheduler in 188 checks (deterministic ones to 8 × 10⁻¹⁴). DP clips its predicted clean chunk to [−1, 1] at every step, which the closed form ignores; a simulation with DP's own schedulers changed no Tier A verdict (it mostly touches native position and Square abs rotation, where it makes the loss larger, so the rule that marks those cells UNCLEAR is conservative). Two GPU card types agreed at the verdict level. All 16 production runs passed their input checks.

### 9.4 What we found

**Table P1. The eight binding verdicts** <span class="preread">Pre-read</span> (DP's normaliser, clean build). The primary cell is position, phases pooled.

| Task | Sampler | Action space | Verdict | Calls with an UNDER cell | UNDER cells | Primary cell: R / E |
| --- | --- | --- | --- | --- | --- | --- |
| Can | DP-DDIM-lead | abs | **GO** | 8, 10, 16 | 18 of 18 | 0.29 / 0.40 (N 8), 0.35 / 0.41 (N 16) |
| Can | DP-DDIM-lead | native | **GO** | 8, 10 | 2 of 18 | 0.63 / 0.86 (N 8) |
| Can | FM-Euler-u | abs | **GO** | 4, 10 | 12 of 12 | 0.04 / 0.08 (N 4), 0.13 / 0.17 (N 10) |
| Can | FM-Euler-u | native | **GO** | 4, 10 | 2 of 12 | 0.35 / 0.76 (N 4) |
| Square | DP-DDIM-lead | abs | **GO** | 8, 10, 16 | 12 of 18 | 0.32 / 0.44 (N 8), 0.38 / 0.45 (N 16) |
| Square | DP-DDIM-lead | native | **UNCLEAR** | — | 0 of 18 | 0.62 / 0.89 (N 8) |
| Square | FM-Euler-u | abs | **GO** | 4, 10 | 9 of 12 | 0.03 / 0.07 (N 4), 0.12 / 0.16 (N 10) |
| Square | FM-Euler-u | native | **GO** | 4 | 1 of 12 | 0.34 / 0.81 (N 4) |

**7 GO, 0 NO-GO, 1 UNCLEAR.** A simpler second rule (NO-GO if R is within [0.8, 1.25] in every cell) agrees with every verdict except Square native DP-DDIM-lead, where R is below 0.8 but E's bounds sit just above the line.

**Figure P1. The excess ratio E against calls, abs and native side by side** <span class="preread">Pre-read</span> (deployed samplers, Can and Square). E = 1 means no excess loss; the grey line is 0.8. Filled markers are UNDER cells. Solid lines pool both phases, dashed lines are phase 0 only. The band is the pooled cell's pointwise 95% half-sample interval, which is narrower than the bounds the verdict uses. Source: Phase 3.0 meeting pack, Figure 1.

![Excess ratio of the deployed samplers against calls](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/excess_tier_a.png)

**abs: a large, consistent loss.** <span class="preread">Pre-read</span>
- DP-DDIM-lead keeps 29–38% of the step-to-step variance at its deployed 8–16 calls (E 0.40–0.45). FM-Euler-u keeps 3–13% at 4 and 10 calls (E 0.07–0.17). Every abs primary cell is UNDER.
- The abs GO verdict holds on both tasks, in all six MH quality groups (report-only), and under z-scores (where retention is higher; for DP-DDIM-lead E is still 0.49–0.59).

**Where the abs loss comes from: mostly the noise floor, for DP.** <span class="preread">Pre-read</span>
- At 100 calls DP-DDIM-lead still keeps only 0.48 (Can) and 0.52 (Square). DP's schedule (100 training steps) has a smallest noise level of about 0.025 in model units, and the last step returns the posterior mean there. Under DP's [−1, 1] normaliser, absolute positions span the whole workspace, so their step-to-step changes are a few thousandths in model units: well below that floor, so they are averaged away even at 100 calls.
- Few steps add a further factor $F_N$ = 0.62 (N 8), 0.63 (N 10) and 0.73–0.74 (N 16).
- FM-Euler-u's loss is mostly few-step ($F_N$ 0.04–0.18). At 100 calls it keeps 69–74% (E 0.71–0.76), still under the line.

**Table P2. Noise floor against few steps** <span class="preread">Pre-read</span> (primary cell; $F_N$ at N = 8 / 10 / 16 for DDIM and N = 4 / 10 for flow Euler). Source: meeting pack, Figure 2.

| Arm, task | abs (DP normaliser) | native (DP normaliser) | abs (z-scores) |
| --- | --- | --- | --- |
| DP-DDIM-lead, Can | R₁₀₀ 0.48; F 0.62 / 0.63 / 0.74 | R₁₀₀ 0.94; F 0.67 / 0.70 / 0.82 | R₁₀₀ 0.72; F 0.54 / 0.58 / 0.71 |
| DP-DDIM-lead, Square | R₁₀₀ 0.52; F 0.62 / 0.63 / 0.73 | R₁₀₀ 0.94; F 0.66 / 0.69 / 0.82 | R₁₀₀ 0.76; F 0.51 / 0.54 / 0.69 |
| FM-Euler-u, Can | R₁₀₀ 0.69; F 0.05 / 0.18 | R₁₀₀ 0.95; F 0.36 / 0.67 | R₁₀₀ 0.84; F 0.12 / 0.35 |
| FM-Euler-u, Square | R₁₀₀ 0.74; F 0.04 / 0.16 | R₁₀₀ 0.95; F 0.35 / 0.67 | R₁₀₀ 0.86; F 0.10 / 0.34 |

DP's few-step factor is about the same in abs and native; the gap between the two action spaces is almost all in R₁₀₀. That is the noise floor at work.

**Figure P2. Where the loss comes from.** <span class="preread">Pre-read</span> Blue: R₁₀₀, the share kept at 100 calls (for DP, the most its schedule allows). Orange: F_N, the further share kept at the deployed call count, so R_N = R₁₀₀ × F_N. Source: meeting pack, Figure 2.

![Where the abs loss comes from: R at 100 calls and the few-step factor](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/loss_decomposition.png)

**Would a lower noise floor help? (exploratory, report-only)** <span class="preread">Pre-read</span> Same covariances, DP-DDIM-lead, abs, primary cell:

| Schedule | Smallest noise level | Can R₈ / R₁₆ / R₁₀₀ | Square R₈ / R₁₆ / R₁₀₀ |
| --- | --- | --- | --- |
| DP's (100 training steps) | 0.025 | 0.29 / 0.35 / 0.48 | 0.32 / 0.38 / 0.52 |
| first level halved | 0.013 | 0.27 / 0.35 / 0.57 | 0.27 / 0.35 / 0.60 |
| first level quartered | 0.006 | 0.19 / 0.27 / 0.53 | 0.17 / 0.24 / 0.54 |
| same schedule, 400 training steps | 0.011 | 0.25 / 0.34 / 0.63 | 0.24 / 0.33 / 0.67 |
| same schedule, 1000 training steps | 0.006 | 0.20 / 0.28 / 0.63 | 0.17 / 0.26 / 0.66 |

A lower floor raises what the full schedule keeps (up to 0.85–0.89 at 1,000 calls with 1,000 training steps), but at the deployed 8–16 calls it **lowers** retention: the last jump down to the floor gets coarser. So the floor loss and the few-step loss trade off, and a smaller floor alone is not a cheap fix.

**native: a small excess loss.** <span class="preread">Pre-read</span> Pooled E at the deployed calls is 0.76–0.93 (DP-DDIM-lead 0.86–0.93, FM-Euler-u 0.76–0.89), close to generic noise, although the total shrink is still real (R 0.62–0.63 for DP at 8 calls, 0.34–0.35 for flow Euler at 4). The GOs rest on one or two position cells in the approach phase, before the first grasp (E 0.745–0.771 for DP at 8 and 10 calls on Can; 0.55–0.58 for flow Euler at 4 calls, and 0.77 at 10 calls on Can). Square's DP verdict is UNCLEAR because its phase-0 cells sit just at the line (E 0.77–0.79, upper bounds 0.80–0.82). Under z-scores, native DP-DDIM-lead becomes NO-GO on both tasks (untrusted: its smallest lower bound of E is 0.85–0.88, under the 0.90 margin). So the native result leans on the normaliser; the abs result does not.

**Report-only verdicts.** In the six MH quality groups, abs is GO for both samplers in every group; native DP-DDIM-lead is NO-GO in five groups and UNCLEAR in one, and native FM-Euler-u is GO in one, UNCLEAR in four and NO-GO in one (100-demo groups, so these NO-GOs are weak anyway).

**What the covariances look like.** In abs the eigenvalues fall by about eight orders of magnitude over 144 directions, and most sit far below the schedule's noise floor (σ²_min ≈ 6 × 10⁻⁴). In native the 96 directions span about five orders. Many small directions in abs, far fewer in native: that is the shape behind both results.

**Figure P3. Eigenvalues of the covariance of the next chunk given the observation and phase,** in DP's model units. Source: Phase 3.0 report, Figure 4.

![Eigenvalue spectra of the residual covariances](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/spectra.png)

### 9.5 Can a better solver or time grid remove the excess loss?

**Figure P4. E of the deployed DDIM and the competitors on Can PH** (log scale; lines at 0.8 and 1). Source: Phase 3.0 report, Figure 5.

![Excess ratio of solver and schedule competitors on Can PH](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/gate_arms_excess.png)

- **49 solver/schedule warnings bind** on the Tier A arms; no normaliser or action-format warning binds.
- <span class="preread">Pre-read</span> **native: yes, the time grid alone.** DDIM on a quadratic grid (from 5 calls on Can, 4 on Square), flow Euler on a quadratic grid (from 8 on Can, 4 on Square) and the tuned Karras grid (from 8) show no excess loss in every verdict cell, with E 0.92–0.99 on Can and 0.92–1.06 on Square. They still shrink the motion (R 0.40–0.83), but evenly, not the fine detail in particular. So **the quadratic and Karras DDIM grids must be competitors in Phase 3.1.**
- **abs: nothing tested removes it.** E over the verdict cells at N 4–16:

| Competitor | Can | Square |
| --- | --- | --- |
| DDIM, smoothed grid | 0.33–0.61 | 0.42–0.69 |
| DDIM, quadratic grid | 0.43–0.70 | 0.58–0.83 |
| flow Euler, quadratic grid | 0.23–0.81 | 0.37–0.85 |
| DPM-Solver++ (2M), far worse | 0.02–0.49 | 0.02–0.63 |
| tuned Karras grid | 0.59–1.53 | 0.53–1.55 |

Some single cells clear the line (the tuned grid reaches E above 1 in some cells, and fires once, at 4 calls on Can, without the binding margins), but no competitor shows no excess loss in **every** verdict cell at any N ≤ 16.

- **Heun "passes" only by over-dispersing.** Its abs warnings bind at 4, 5 and 8 calls on Can and 8 on Square, because at 4–5 calls its output has tens of thousands of times the target variance (R ≈ 32,000–85,000 on Can). "No excess loss" is literally true and binds by the frozen rule, but Heun does not keep the fine detail; it inflates it. Heun is already in 3.1's solver check.
- **Tier B samplers** (100-step DDPM loops run at 4–16 calls) also over-disperse massively (R from about 8 to about 78,000), because that library's DDPM step always moves one training timestep per call. Their verdicts (report-only): Can NO-GO "overshoot", Square UNCLEAR.

### 9.6 Is there anticipation in the demos? (report-only)

GO 0 measures fine detail within a phase. It says nothing about whether the motion before a switch already "knows" the switch is coming. The PH sets have essentially one plan (0.5% regrasps), so their switches differ in **timing**, not in which decision is taken.

**Figure P5. Switch timing and anticipation.** <span class="preread">Pre-read</span> Left: for a query 1–16 steps before a demo's switch, the median share of its 16 nearest demos whose own switch follows within 8 steps. Right: how far apart the next chunk's actions are between neighbours switching "soon" (in 5–8 steps) and "not yet" (0 = no difference, 1 = one within-group SD). Source: meeting pack, Figure 3.

![Switch rate and pre-switch separation by lead](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/switch_anticipation_gaps.png)

- <span class="preread">Pre-read</span> **Gripper timing is uncertain given the state:** for close and release the neighbours disagree right up to the switch (median rate 0.25–0.38). Contact becomes predictable in its last 2–5 steps.
- <span class="preread">Pre-read</span> **Actions before a switch already shift with the time left to the switch** (median separation for position: contact 0.33–0.72 on Can and 0.63–1.10 on Square; Square close 0.13–0.38 and release 0.34–0.66). Can's close shows none.
- <span class="preread">Pre-read</span> **Actions add information about an imminent switch.** A classifier predicts "switch within 8 steps" from the state alone, then from the state plus the next chunk's first 4 actions. "Bits added" is how much the actions reduce the uncertainty (log score gain); AUC is the classifier's ranking accuracy (0.5 chance, 1 perfect):

| Switch | Bits added | AUC, state only → with actions |
| --- | --- | --- |
| Square contact | +0.12 | 0.86 → 0.93 |
| Can contact | +0.07 | 0.84 → 0.89 |
| Square close | +0.08 | 0.80 → 0.84 |
| Square release | +0.05 | 0.76 → 0.81 |
| Can close | −0.03 (nothing) | 0.86 → 0.84 |

- <span class="preread">Pre-read</span> **There is rarely a gap to bridge:** for position, "soon" and "not yet" leave a gap between them in at most 5.1% of queries per lead at leads with at least 30 queries (11% at one Square-contact lead with only 9 queries), and 0–1.2% pooled over leads; for rotation at most 3.7%. So the anticipation is a **shift within one broad mode**, not two separate modes. E's bridging failure has little room to appear here.
- **Regrasps (MH):** states after the first close predict a later regrasp (AUC 0.80 on Can, 0.67 on Square), but the pre-regrasp actions add little (+0.006 and +0.03 bits).

> End of part 5 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-6-of-8.md
