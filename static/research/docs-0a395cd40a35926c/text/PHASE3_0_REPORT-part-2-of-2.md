> Plain text version of "Phase 3.0: do few-step robot policies lose fine motion detail on real demonstrations? A closed-form check on Robomimic", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_0_REPORT.html)

### 6.2 abs: a large, consistent loss

![Retention R_N against network calls, deployed samplers](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/retention_by_budget.png)

*Figure 2. Retention R_N of the primary cell against N (log scale), with pointwise 95% half-sample bands (not calibrated). Data: `retention_by_budget.npz`.*

![Excess ratio E_N against network calls, deployed samplers](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/excess_by_budget.png)

*Figure 3. The excess ratio E_N for the same cells; the verdict line is 0.8. Data: `excess_by_budget.npz`.*

**How large the loss is.** In abs, both deployed samplers lose the executed steps' fine detail well beyond generic noise:
- DP-DDIM-lead keeps 29–38% of the first-difference variance at its deployed 8–16 calls (E 0.40–0.45).
- FM-Euler-u keeps 3–13% at 4 and 10 calls (E 0.07–0.17).
- Every abs primary cell is UNDER.

**Where the loss comes from differs between the two samplers:**
- **DP-DDIM-lead: mostly the noise floor.**
  - At N = 100 it still keeps only 48% (Can) and 52% (Square), with E 0.49–0.54.
  - DP's schedule (100 training steps, `squaredcos_cap_v2`) has a smallest noise level of σ_min ≈ 0.025 in model units. The last step returns the posterior mean there.
  - Under DP's [−1, 1] range normaliser, absolute positions span the workspace. So their step-to-step changes are a few thousandths in model units, well below that floor, and largely averaged away even at 100 calls.
  - Few steps add a further factor: F_N = 0.62 (N 8), 0.63 (N 10) and 0.73–0.74 (N 16).
  - **This matters for 3.1.** A comparison with "the same policy at 100 calls" would see only the few-step factor. A comparison with the demonstrations sees the whole loss.
- **FM-Euler-u: mostly few-step.**
  - F_N is 0.04–0.18 at 4 and 10 calls.
  - At 100 calls it keeps 69–74%, with E 0.71–0.76, still under the line.

### 6.3 native: a small loss

**How small.** In native actions, E at the deployed N is 0.76–0.93 (DP-DDIM-lead 0.86–0.93, FM-Euler-u 0.76–0.89). The loss is close to what generic noise would suffer.

**What the GOs rest on.**
- The Can GOs rest on 1–2 position cells in the approach phase (phase 0), e.g. E 0.74–0.77 for DP-DDIM-lead at N 8 and 10.
- Square's DP-DDIM-lead verdict is UNCLEAR. It was UNCLEAR before clipping too: its phase 0 position cells have E 0.77–0.79, but upper bounds of 0.80–0.82.

**Under z-scores (report-only).** Native DP-DDIM-lead becomes **NO-GO** on both tasks, with 7 of its 18 cells changing class on each. These NO-GOs are untrusted: the smallest lower bound of E is 0.85–0.88, under the 0.90 margin. abs stays GO. So the native result leans on the normaliser, and the abs result does not.

**A note on Square's native rotation.** Its scored output is dominated by one direction: the top eigenvalue holds 73–81% of the trace. Its participation ratio (sum of eigenvalues squared over the sum of squared eigenvalues, an "effective number of directions") is 1.5–1.8. So its R is nearly the same in every phase (e.g. 0.580 at N 8 for DP-DDIM-lead), with E 1.11–1.25 for DP-DDIM-lead and 1.17–1.80 for FM-Euler-u. This binds nothing.

### 6.4 Clipping

**Effect on the verdicts.** Clipping changed no Tier A verdict: every unclipped verdict equals the final one.

**Where it acts** (ρ here is the clip ratio: output variance with clipping over without):
- **Native position:** cells with ρ = 0.89–0.93 are forced to UNCLEAR by the 0.05 rule. There clipping makes the loss *larger*, so the rule is conservative.
- **Square abs rotation:** similar (ρ 0.88–0.96).
- **abs position:** essentially untouched (ρ ≥ 0.999).

### 6.5 Tier B: 100-step samplers run fast (report-only)

**What happens.** HDP's and DP's DDPM loops, run at 4–16 calls, **over-disperse massively**: R ranges from about 8 to about 78,000 across their cells (abs position 62–2,800). diffusers 0.11.1's DDPM step always moves one training timestep per call, whatever the grid, so a short run ends while still very noisy.

**The verdicts:**
- Can: NO-GO "overshoot";
- Square: UNCLEAR (its rotation cells fail the stability guard).

**The plain rule** says GO for all of them, because R lies far above 1.25. The disagreement is overshoot, which the main rule counts as no excess *loss*.

### 6.6 MH quality groups (report-only)

**abs.** DP-DDIM-lead and FM-Euler-u are GO in all six MH groups (Can and Square × better, okay, worse). The abs result does not depend on demo quality.

**native:**
- DP-DDIM-lead is NO-GO in five groups and UNCLEAR in one.
- FM-Euler-u is GO in one group, UNCLEAR in four and NO-GO in one.
- These are 100-demo groups; two have 99 demos in a phase, so their NO-GOs are untrusted anyway.

### 6.7 What the covariances look like

![Eigenvalue spectra of the residual covariances](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/spectra.png)

*Figure 4. Eigenvalues of the whole-set residual covariance given the observation and phase, in DP's model units. Data: `spectra.npz`.*

**What the spectra show.**
- In abs, the spectrum falls by about eight orders of magnitude over its 144 directions. Most directions sit far below the schedule's noise floor (σ_min² ≈ 6 × 10⁻⁴).
- In native, the 96 directions span about five orders, and the largest are 0.1–0.4.
- This is the shape behind §6.2 and §6.3: many small directions in abs, far fewer in native.

### 6.8 Leaving out each demo's first chunk (build comparison)

**What changes when the faulty first chunk is put back in** (`compare_builds`):
- **No Tier A verdict or GO window changes**, on any of the 8 sets.
- **abs rotation cells** in phase 0 get *lower* R and E (e.g. Square, N 8: E 0.665 → 0.592). A few borderline UNCLEAR cells become UNDER.
  - The cause is the faulty first action, about 0.07 rad off. It falls in phase 0 and raises that phase's rotation spread by 38% on Square.
  - Scales, marginal variances and estimator settings are unchanged.
- **So leaving the chunk out is the cautious choice:** it never creates a GO.
- **native is the control** (it has no faulty action). A handful of borderline native cells flip class, with R moving by less than 1%. They come from the 200 extra legitimate chunks, and no native verdict changes.

---

## 7. Can a better solver or time grid avoid the loss?

![Excess ratio of solver and schedule competitors on Can PH](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/gate_arms_excess.png)

*Figure 5. E_N of the deployed DDIM and the competitors on Can PH (log scale; lines at 0.8 and 1). Data: `gate_arms_excess.npz`.*

**49 solver/schedule warnings bind** on the Tier A arms; no normaliser or representation warning binds. What they say depends on the action space. Throughout, "no excess loss" means the fine detail is lost no more than structure-free noise would be; the overall few-step shrinkage remains.

### 7.1 native: the time grid alone removes the excess loss

**Three schedule changes show no excess loss** in every verdict cell, with the binding margins:
- DDIM on a quadratic grid: from 5 calls on Can, from 4 on Square;
- flow Euler on a quadratic grid: from 8 calls on Can, from 4 on Square;
- the tuned Karras grid, from 8 calls. The held-out choice was the DDIM grid with Karras exponent 10 in every half at 8 and 10 calls, and 7 at 16.

**Their E is 0.92–0.99 on Can and 0.92–1.06 on Square**, with R 0.40–0.83. They still shrink the motion, but evenly, not the fine detail in particular.

**Heun's native warnings also bind,** from 8 calls on Can and 10 on Square, but again because it over-disperses (R 1.6–21), not because it keeps the detail.

**What this means for 3.1.** In native, the excess loss of the deployed samplers is a property of their time grids. **The DP-lineage competitors (quadratic and Karras DDIM grids) must be in 3.1.**

### 7.2 abs: nothing tested removes it, and Heun's warning is misleading

**No grid helps.** In abs, no competitor grid shows no excess loss in every verdict cell at any N ≤ 16; some cells stay UNDER or UNCLEAR. E over the verdict cells at N 4–16:

| Competitor | Can | Square |
|:--|:--|:--|
| DDIM on a smoothed grid | 0.33–0.61 | 0.42–0.69 |
| DDIM on a quadratic grid | 0.43–0.70 | 0.58–0.83 |
| flow Euler, quadratic grid | 0.23–0.81 | 0.37–0.85 |
| DPM-Solver++ (2M), far *worse* | 0.02–0.49 | 0.02–0.63 |
| tuned Karras grid | 0.59–1.53 | 0.53–1.55 |

- Some single cells clear the line. For example, flow Euler's quadratic grid on Square at 16 calls has its rotation cells NO-EXCESS (E 0.84–0.86), but its position cells are UNCLEAR.
- The tuned grid fires once (Can, 4 calls), without the binding margins.

**Heun.** The abs warnings that **bind** are all Heun's: 4, 5 and 8 calls on Can, and 8 on Square. Heun also fires at 10 calls on Square without binding. It fires because Heun **over-disperses**: on Can, R ≈ 32,000–85,000 at 4–5 calls and 9–22 at 8 (on Square, 8–29 at 8 calls). "No excess loss" is literally true, and the frozen rule makes this warning bind. **But Heun does not keep the fine detail; it inflates it.**
- The report states this, and no rule is changed.
- In practice nothing changes: Heun is already part of 3.1's solver check.

### 7.3 Other warnings (fire, do not bind)

- **Normaliser:** native DP-DDIM-lead under z-scores (Can).
- **Representation** (would writing actions differently, as offsets from the current pose or as step increments, avoid the loss?): step_incr under z-scores for DP-DDIM-lead (both tasks), and for FM-Euler-u under both normalisers (Can).

---

## 8. Around the switches: is there anticipation in the data? (report-only)

### 8.1 Why look

**What GO 0 cannot see.** GO 0 measures fine detail *within* a phase. It says nothing about what happens around a phase switch: whether the motion before a switch already "knows" the switch is coming, and whether one Gaussian step would blur two kinds of upcoming behaviour.

**What the switches are in this data.** The PH sets have essentially one plan (0.5% regrasps), so their switches differ in *timing*, not in which decision is taken. This is timing anticipation, not a choice between alternatives.

**Which switches were studied:**
- Can: grasp contact and gripper close;
- Square: gripper close, release, and contact (rebuilt from the replayed grasp flag).

**Method.** For a query state, each other demo contributes its nearest state (on the two stacked observations), and the 16 nearest demos are kept (`lead_analyses`).

![Switch predictability and pre-switch separation by lead](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/switch_anticipation.png)

*Figure 6. Left (c1): of the 16 neighbours, the median share whose own switch follows within 8 steps, for queries 1–16 steps before the demo's switch. Right (c2): the bias-corrected separation of the next chunk's pre-switch actions (steps 1–4), position, between neighbours switching "soon" (in 5–8 steps) and "not yet" (more than 8). Data: `switch_anticipation.npz`.*

### 8.2 What the four analyses show

- **c1, the timing of gripper commands is uncertain given the state.**
  - For close and release, the neighbours disagree about when the switch comes right up to it: median rate 0.25–0.38, and 87–98% of queries at leads 1–8 have a rate strictly between 0.1 and 0.9.
  - Contact is more predictable in its last 2–5 steps (median rate up to 0.81–0.88, since the gripper is already closing). Further back it is uncertain again.
- **c2, the actions before contact already differ by time-to-contact** (`separation`). The measure ρ²_c is the squared distance between the two groups' mean actions, corrected for small-sample bias, over the groups' pooled within-group variance. 0 means no difference; 1 means the means differ by one within-group standard deviation.
  - position, median ρ²_c over the leads with at least 30 usable queries: 0.33–0.72 (Can contact), 0.63–1.10 (Square contact), 0.13–0.38 (Square close), 0.34–0.66 (Square release);
  - **Can close: none.** Medians around 0, and the demo-bootstrap intervals include 0.
- **c3, the actions add information about an imminent switch** (`switch_predictability`). Predicting "switch within 8 steps", from the state alone versus from the state and the pre-switch actions:

  | Switch | Bits added | AUC, state only → with actions |
  |:--|:--|:--|
  | Square contact | +0.12 | 0.86 → 0.93 |
  | Can contact | +0.07 | 0.84 → 0.89 |
  | Square close | +0.08 | 0.80 → 0.84 |
  | Square release | +0.05 | 0.76 → 0.81 |
  | Can close | −0.03 (nothing) | 0.86 → 0.84 |

- **c4, there is rarely a gap to bridge** (`gap_masses`). Projected on the direction between the groups, "soon" and "not yet" leave a gap in only 0–11% of queries for position and 0–4% for rotation (mostly under 5%). So the anticipation structure is a *shift* within one broad mode, not two separate modes that a single Gaussian step would blur together.
- **Regrasps (MH)** (`regrasp_predictability`):
  - States after the first close predict a later regrasp (AUC 0.80 on Can, 0.67 on Square).
  - The pre-regrasp actions add little (+0.006 and +0.03 bits).
  - Regrasp demos: 29 of 300 on Can, 37 of 300 on Square.

**In one sentence:** the demonstrations show timing anticipation before contact, a gradual shift rather than a split, so the "bridging" failure of Dataset E has little room to appear here.

---

## 9. Predictions, written before any data

The GO 0 predictions were written on 5 Dec, before any data was read; their scoring rules were fixed on 9 Dec, before any estimate was read (`score_predictions`). The table lists the 11 GO 0 predictions and the one replay prediction scored this week; the rest follow it.

| Id | Prediction (abridged) | Result |
|:--|:--|:--|
| P-G0-1 | DP-DDIM-lead abs keeps < 0.8 at N = 100 on both tasks | **holds** (0.48, 0.52) |
| P-G0-2 | its primary cell is UNDER at 8, 10 and 16 on both tasks | **holds** |
| P-G0-3 | FM-Euler-u abs is GO on both tasks | **holds** |
| P-G0-4 | native keeps more than abs at N 16, and native is GO, on both tasks | **fails**: native keeps more (0.77 vs 0.35 and 0.38), but Square native is UNCLEAR |
| P-G0-5 | z-scores keep more than DP's normaliser in all 4 action spaces, both tasks | **holds** (8 of 8) |
| P-G0-6 | step_incr under z-scores keeps ≥ 0.8 at N 16 on at least one task | **holds** (0.84, 0.85) |
| P-G0-7 | no solver/schedule warning fires | **fails** (§7) |
| P-G0-8 | CP-teacher over-disperses (lower bound of R > 1.25) at some N in 8–16 | **fails**: R is 0.0008–0.005 at 8–16 calls (abs). Its pinned code starts from unit noise instead of noise at σ_max = 80 (about 80² too little variance), which was known when the arm was coded |
| P-G0-9 | Square keeps less than Can (abs, N 16) | **fails** (0.38 vs 0.35) |
| P-G0-10 | each MH group keeps more than its task's PH set | **fails** (1 of 6; MH keeps slightly less) |
| P-G0-11 | at least one Tier A GO on each task | **holds** |
| P-REP-0 | RF0 raises no simulator-mismatch flag | **holds** (rerun) |

**The other predictions of Phase 3.0, scored in the log:**
- **Hold:**
  - P-ENV-1 and P-ENV-2: pinned code clones and env-DP builds; DP's default configs use native actions, with separate absolute-action configs.
  - P-DATA-1 and P-DATA-2: demo counts and demo lengths.
  - P-REP-1 and P-REP-2: fresh observations; open-loop replay succeeds in at least 80% of PH demos.
  - P-TOK-3 and P-TOK-4: MH regrasps more than PH; T4 uncertainty in at least 10% of steps.
  - P-D2-1 to P-D2-3: the second-domain audit.
- **Fail:**
  - P-REP-3: RF3a, DP's first absolute action.
  - P-TOK-1 and P-TOK-2: Square's subtask tokens.
- **Split:** P-G0-0's closed-form gate passed, and its estimator gate failed.

---

## 10. A second, non-robot domain (step 3.0d, desk only)

**The need.** The problem statement asks for a domain outside robotics where the same question can be tested (`AUDIT-20261205-P3-DOMAIN2`, decision `DEC-20261205-P3-DOMAIN2`).

| Candidate | Result |
|:--|:--|
| **FlowMol3** on GEOM-Drugs (3D molecules: atom and bond tokens with coordinates) | **passes** all five criteria: (1) public code and weights, (2) open data, (3) native discrete tokens generated together with continuous coordinates, (4) the step count can be set, (5) several conformations per molecule are kept, so within-mode spread exists. Here: code at a fixed tag (MIT), GEOM CC0 with the split on Zenodo (CC-BY), tokens by a masked CTMC with Euler-integrated coordinates, `n_timesteps`, all conformers kept |
| MiDi, SemlaFlow, EQGAT-diff (molecules) | fail (locked step count; one conformer per molecule; weights on request) |
| Driving planners (nuPlan, NAVSIM) | none passes (per-mode counts not verifiable; step count hard-coded) |
| Sports (JointDiff) | fails (no model code released) |

**The chosen domain: molecules with FlowMol3.** Nothing has been run on it.

---

## 11. What follows

**The branch.** By the rule fixed before any estimate was read, a Tier A GO on Can PH gives **branch (b)**:
- Phase 3.1 runs on **Can only**, with **Diffusion Policy only**, and is capped at **about 3 weeks** with a user-approved GPU budget.
- It measures **GO 1**: do trained policies at the deployed call counts actually lose this detail? Its references must separate the noise floor from few steps (§6.2).
- It measures **GO 2**: does the loss cost anything downstream? **GO 2 decides: if it fails, the thread closes.**
- It includes the solver/schedule competitor check: **Heun and DPM-Solver** by the pre-registered rule, plus, from the binding warnings in native, the **quadratic and Karras DDIM grids** (§7).
- **Open question for the user:** flow Euler on a quadratic grid also binds a warning (native, against both Tier A arms on Can). By plan §9 a named competitor becomes primary in 3.1, but branch (b) limits 3.1 to Diffusion Policy. Its DP-lineage analogue (DDIM on a quadratic grid) is included either way.

**What needs separate approval.** Any method work (a learned or structured reverse covariance) does not start without the user's explicit approval.

**Next step.** The 3.1 plan is written after the advisor meeting.

---

## 12. What this check cannot tell us

**What GO 0 assumes.**
- **It assumes a perfect network and a Gaussian conditional law.** Trained networks have their own errors, which can add variance back (as in Dataset E's few-call cells) or remove more. Only GO 1 can say.
- **It predicts a loss, not a cost.** Whether losing this detail hurts success, smoothness or safety is GO 2's question. Some of the fine variability may be teleoperation jitter rather than useful motion.

**Limits of the reading.**
- **NO-GO evidence is weak** (§4.4). Here it matters only for report-only cells.
- **Distilled and straightened samplers are outside GO 0:** Consistency Policy's student, reflow, shortcut models. CP-teacher is its teacher sampler as coded, not the student.
- **The data are two tasks with one plan each.** The switches differ in timing, not choice. The MH groups add regrasps, but no real alternative plans.
- **Square's phases are gripper segments**, not subtasks.

---

## Appendix A. How to reproduce

**Cluster jobs** (Slurm; outputs pulled with `realdata/cluster/soc_pull.sh`):
```bash
FAMILY=any SLICE=500 FLOAT32=1 realdata/cluster/submit_all_estimates.sh   # 16 GPU runs
sbatch --partition=long --exclude=xcng1 realdata/cluster/submit_clip_check.sh
sbatch --partition=long --exclude=xcng1 realdata/cluster/submit_switch_analysis.sh
```

**Local** (NumPy only):
```bash
python -m realdata.scripts.run_set_verdicts \
    --estimates outputs/realdata/estimates \
    --estimates-step0 outputs/realdata/estimates_with_step0 \
    --sets outputs/realdata/sets --sets-step0 outputs/realdata/sets_with_step0 \
    --clip-dir outputs/realdata/clip_check \
    --switch-dir outputs/realdata/switch_analysis \
    --out outputs/realdata/verdicts
python -m realdata.scripts.compare_tokens --reference outputs/realdata/tokens \
    --candidate outputs/realdata/tokens_fresh --sets outputs/realdata/sets \
    --out outputs/realdata/replay_fresh/tokens_comparison.json
python -m realdata.scripts.plot_set_verdicts --verdicts outputs/realdata/verdicts/clean \
    --clip-dir outputs/realdata/clip_check --tokens-dir outputs/realdata/tokens \
    --switch-dir outputs/realdata/switch_analysis --out figures/realdata
```

## Appendix B. Where things are

| What | Where |
|:--|:--|
| Verdicts (binding build) | `outputs/realdata/verdicts/clean/verdicts.json`, tables in `clean/tables/` |
| Report-only build, comparison | `outputs/realdata/verdicts/with_step0/`, `build_comparison.json` |
| Compact digest of the binding numbers | `outputs/realdata/verdicts/clean/binding_digest.md` |
| Clip check, spectra | `outputs/realdata/clip_check/` |
| Switch analysis | `outputs/realdata/switch_analysis/` |
| Replay audit and rerun | `outputs/realdata/replay/`, `replay_fresh/` |
| Figures and their data | `figures/realdata/` |
| Verdict rules | `verdict_rules.py`, `set_verdicts.py` |
| Plan, amendments, results | [`PHASE3_0_PLAN.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-1-of-3.md), `RESEARCH_LOG.md` |

## Appendix C. Words used

- **Action chunk:** the 16 future actions a policy predicts at once.
- **Network call:** one evaluation of the policy's network. N calls is the cost of one chunk.
- **Posterior mean:** the network's prediction of the clean chunk, an average over what the clean chunk could be.
- **Retention R_N:** the share of the data's variance (here, of executed step-to-step changes) a sampler's output keeps.
- **Excess ratio E_N:** R_N over the share kept of structure-free noise at the data's scale. Below 1 means the fine detail is lost more than noise would be.
- **Few-step factor F_N:** R_N over R at 100 calls.
- **Noise floor:** the smallest noise level a diffusion schedule was trained on. Variation below it is averaged away at the last step.
- **Half-samples:** re-estimates on random halves of the demos, used for uncertainty.
- **UNDER / NO-EXCESS / UNCLEAR:** a cell's class (§4.3). **GO / NO-GO / UNCLEAR:** an arm's verdict (§4.4).
- **Tier A / Tier B:** samplers deployed at few calls / shipped at 100 steps and read as if run fast.

> End of the document.
