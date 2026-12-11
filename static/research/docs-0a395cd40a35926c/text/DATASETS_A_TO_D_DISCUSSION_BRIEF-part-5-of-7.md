> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 5 of 7. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-4-of-7.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-6-of-7.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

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

### 9.7 Predictions, a second domain, and what follows

**Predictions.** Of the 27 predictions written before any data, 18 hold and 8 fail; one splits (the closed-form check passed, the estimator check failed). For GO 0 alone, 6 of 11 hold. The failures include: native Square is UNCLEAR, not GO; solver/schedule warnings do fire; Consistency Policy's teacher sampler, as its pinned code runs it, does not over-disperse (Consistency Policy distils a diffusion policy into a few-step "student"; its "teacher" sampler should start from noise at σ_max = 80, but the pinned code starts from unit noise); Square does not keep less than Can; MH groups do not keep more than PH. The full table is in Appendix D.

**A second, non-robot domain** (desk audit). **FlowMol3**, a published generator of 3D molecules, trained on GEOM-Drugs (a public set of drug-like molecules with several 3D shapes each), passes all five criteria: public code and weights, open data, atom and bond tokens generated together with coordinates, a settable step count, and several shapes per molecule. Other molecule generators (MiDi, SemlaFlow, EQGAT-diff) fail on a locked step count, one shape per molecule or weights on request; the driving planners (nuPlan, NAVSIM) fail; the sports model JointDiff has no released code. A FlowMol3 smoke test (one CPU job: install at a fixed version and sample 20 molecules at 249 and 20 calls, recording only time and success) has been prepared but not submitted.

**The Hybrid Diffusion Planner check** (the same HDP repository whose sampler is a Tier B arm; a likely baseline): its code is public (MIT licence, one commit, which we already pin), but no trained models or datasets are released, so every task's data would have to be regenerated with its scripted experts.

**What follows: branch (b).** By the rule fixed before any estimate was read, a Tier A GO on Can gives branch (b):
- **Phase 3.1** runs on **Can only**, with **Diffusion Policy only**, capped at **about 3 weeks**.
- **GO 1:** do trained policies at the deployed calls actually lose the detail?
- **GO 2:** does the loss cost anything downstream (decision calibration, coverage, success rate)? **GO 2 decides: if it fails, the thread closes.**
- A solver/schedule check: Heun and DPM-Solver, plus the quadratic and Karras DDIM grids.

**The 3.1 budget request** asks for 80 A100 GPU-hours (estimates: training 30–60, sampling 2–4, rollouts 8–15) and about 150 CPU-hours:
- **Step 0 (days 1–2):** check DP's released Can checkpoints (action space and normaliser, from the config) and run a warmed-up 1,000-step benchmark, whose timings replace the estimates.
- **Models:** Diffusion Policy's low-dimensional U-Net, abs and native × 3 seeds, trained by us with a larger held-out split (DP's checkpoints hold out only 4 of 200 demos), at N ∈ {4, 5, 8, 10, 16, 32, 100}.
- **GO 1** (is there a within-mode deficit with learned weights?): the variance ratio of generated step increments ≤ 0.5 against both the PH data and the same model at 100 calls; or a spread-skill ratio ≤ 0.7 with the usual signs of under-dispersion.
- **GO 2** (does it cost anything?), at deployed N ≤ 16 against the same model at 100 calls: decision calibration (timing of the gripper-close command) or coverage worse by more than 2× its floor, or success lower by at least 5 points (150 episodes per cell).
- **Same-weights competitors:** the deployed DDIM, DDIM on a quadratic grid, DDIM on Karras grids (ρ 7 and 10), Heun and DPM-Solver++ (2M).
- **Stop rule:** if GO 2 fails, the thread closes as a write-up; if it passes, method work needs separate approval. **GO 0's closed form already predicts that GO 1 as written fails for DP in both action spaces**, because the few-step part alone never reaches 0.5:

| DP-DDIM-lead, Can, primary cell | total, against the data | few-step part, against 100 calls |
| --- | --- | --- |
| abs, N 8 / 10 / 16 | R 0.29 / 0.30 / 0.35 | F 0.62 / 0.63 / 0.74 |
| native, N 8 / 10 / 16 | R 0.63 / 0.66 / 0.77 | F 0.67 / 0.70 / 0.82 |

So the meeting must choose which loss 3.1 is about: **(A)** the few-step loss only (GO 1 as written, predicted to fail), or **(B, recommended)** the loss DP has at deployment, whatever its cause (GO 1 reads the total against the data; predicted to pass in abs and fail in native). (B) supports only a narrower claim: "DP's deployed sampler loses fine variability, mostly through its schedule floor." These predictions assume a perfect network; a trained network's own error can move them either way, which is what GO 1 measures.

### 9.8 What it means, and its limits

- **On real demonstrations, a perfect-network closed form predicts a large loss in absolute actions.** For DP it comes mostly from the schedule's noise floor; for flow Euler mostly from few steps. In delta actions the excess loss is small, and a better time grid removes it.
- **What GO 0 assumes:** a perfect network and a Gaussian conditional law. Trained networks have their own errors, which can add variance back (as in E's few-call cells) or remove more. Only GO 1 can say.
- **It predicts a loss, not a cost.** Some of the fine variability may be teleoperation jitter rather than useful motion; that is GO 2's question.
- **Other limits:** NO-GO evidence is weak; distilled or straightened samplers (Consistency Policy's student, reflow, shortcut models) are outside GO 0; two tasks with one plan each, so switches differ in timing, not choice; Square's phases are gripper segments.

---

## 10. Blueprint 1 and Dataset F: when output is frozen chunk by chunk

### 10.1 The claim under test

**Blueprint 1** is a candidate thesis direction ("anticipatory hybrid generation"), not adopted. Its claim, narrowed after checking it against E:
- Some generators **commit** their output piece by piece (streaming, receding-horizon and block-causal samplers). A committed piece is frozen.
- In sequential hybrid data, a continuous piece can prepare for a discrete decision that comes after it. If that decision is still open when the piece is committed, the piece's true law is a **mixture** over the open choices.
- A sampler that takes a few single-mode (mean or Gaussian) steps per piece then averages the modes or collapses onto one. Either way the later decision no longer matches the motion that prepared for it.

E already shows simple escapes (choose first; plan first; more steps; a mixture step). So the claim is worth making only where they are unavailable or costly: (1) committed execution, (2) switches whose timing varies and does not line up with chunk ends, (3) motion that anticipates a choice two or more blocks ahead, (4) learned samplers at 1–4 calls per block. Dataset F builds (1)–(3) with an exact law; (4) is F's learned phase, not yet run.

**Two facts from desk analysis** shape the test:
1. <span class="preread">Pre-read</span> **Deciding first makes one Gaussian step exact.** If an order decides every discrete variable a piece depends on before committing it, that piece's law is a single Gaussian, so a perfect single-Gaussian step (B1) is exact there. A Gaussian "revision" step can then only match such an order, never beat it.
2. **A restart without new information is just a time grid.** In a stochastic sampler, the step from t = 1 to s draws $x_s = \alpha_s \hat x_0 + \sigma_s \varepsilon$, which is exactly re-noising the prediction to time s. So "re-noise and re-denoise" acts largely like a choice of time grid, unless a decision arrives in between.

So with perfect Gaussian steps, revision can win only where something cannot be decided first. In F that is **segment timing**, which is hidden (not a token), as in real demonstrations.

**Kill rule (the user's):** if, in every structural variant and at both budgets, some cheap fix (block_dec, plan_seq or receding-horizon replanning) matches revision (its L within δ = 0.02 of revision's; it need not be within its own floor), the verdict is **SHRINK**: Blueprint 1 shrinks to a "barrier-plus-ordering" paper. If revision wins in at least one variant at both budgets and is never worse, the verdict is SURVIVES; anything else is PARTIAL.

> End of part 5 of 7. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-6-of-7.md
