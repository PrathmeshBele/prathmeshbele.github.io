> Plain text version of "Phase 3.0 plan: environment, replay audit, GO 0 spectral precheck, second-domain audit", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_0_PLAN.html)

# Phase 3.0 plan: environment, replay audit, GO 0 spectral precheck, second-domain audit

**Log id:** `PLAN-20261205-PHASE3-0`. **Status: APPROVED v7, 2026-12-05 (user: "go ahead"; `DEC-20261205-PHASE3-0-APPROVED`). Binding
from now on; any change is an `AMEND-…` entry written before the data it affects.** Phase 3.0 trains nothing
and runs no policy.

**Amendments in force** (in `RESEARCH_LOG.md`; they override the text below where they differ):
`AMEND-20261205-P3-DATA-VERSIONS`, `AMEND-20261205-P3-G0CF`, `AMEND-20261205-P3-GO0-EST`
(approved 2026-12-05, `DEC-20261205-P3-GO0-EST`: locally linear box estimator with leverage-scaled
selection as primary, kNN report-only, revised G0-EST criteria and seeds).

**Versions:** v1 (first draft) → v2 after Gemini debate round 1 (11 findings, all accepted) →
v3 after round 2 (F1–F11 conceded; 5 new findings on v2's changes, all accepted) →
v4 after round 3 (F12–F16 conceded; F17 accepted; class NO-EXCESS added by Claude). Round 4:
Gemini conceded F17 and NO-EXCESS, "All settled": the debate converged with no open item →
v5 after the user's decisions of 2026-12-05 (§2): storage rule, CPU-only, MimicGen generated data
deferred, fairness rules, problem-statement wording → v6 after the first round of a second Gemini
debate on fairness (12 findings): excess measured against the data's own scale, half-sampling,
simultaneous bounds for GO and pointwise bounds for NO-GO, two tiers, stronger controls → v7 after
rounds 2–3 (two revisions accepted: L-weighted marginal reference, drift limit in the stability
guard); "All settled", converged with no open item (see log)
(`GEMINI_DEBATE_LOG.md`). v1 is kept in the session scratchpad only.

**Binding once approved.** Every rule, threshold and prediction below is fixed before any
Robomimic, MimicGen or second-domain data is downloaded or read. Changes after approval are
amendments (`AMEND-…`), logged with the reason and written before the data they affect.

**Sources:** the approved Phase 3 design ([problem statement v2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)
§5, `DEC-20261205-PHASE3`), its full version in the
literature review v4 ("Phase-3 robotics design",
"Second, non-robotics testbed", "Risks"), the [handoff](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_HANDOFF.md),
`NOTE-20261203-E-FLOW` (GO 0 additions) and `NOTE-20261203-E-NEON` (run all of 3.0 before
judging). Facts about external code and data come from the literature notes in
`research_notes/Low NFE trajectory dispersion literature/` and are **unverified until the
step named next to them checks them**.

---

## 0. In one page

Phase 3 asks whether few-step diffusion and flow policies trained on real robot
demonstrations lose the fine within-mode variability that Dataset E showed a mean-only
reverse step loses, and whether that costs anything downstream. Phase 3.0 is the cheap part
that decides whether the expensive part (training, GO 1–4) is worth running.

| Step | What | Output | Compute |
|:--|:--|:--|:--|
| 3.0a | Cluster environments, pinned external code, Robomimic Square and Can (PH, MH) download, data manifest and integrity checks | `AUDIT-…-P3-ENV` | CPU, under 2 h of jobs |
| 3.0b | Replay audit: one-step dynamics, state replay, action replay, absolute-action conversion, subtask and gripper tokens, demo counts; HDP demo-noise desk check | `AUDIT-…-P3-REPLAY` | CPU, about 1 h |
| 3.0c | GO 0: two validation gates (closed form against the libraries' own schedulers; estimator recovery on synthetic demos), then predicted mean-only retention of increments for every baseline arm | `EXP-…-P3-GO0` | CPU, under 10 h |
| 3.0d | Second-domain feasibility audit (desk only): driving and 3D molecules first; sports only if JointDiff's model code is out | `AUDIT-…-P3-DOMAIN2` | none |
| 3.0-report | Story-style report for the advisor meeting, with the GO 0 verdict per arm | doc + figures | local plotting |

No GPU is used in Phase 3.0. Storage: under 30 GB on `/mnt/scratch`, and everything needed is
copied to the laptop after every step, because scratch is purged (§3.5).

**Two findings from writing this plan shape how GO 0 is read** (Appendix A):
- **Every first-order sampler loses variance at 4–8 calls, whatever the data.** Even a
  direction at the prior's scale (λ = 1 in model units) keeps only 0.63 / 0.78 under DP's
  shipped DDIM at N = 4 / 8, and 0.52 / 0.72 under flow Euler. So "retention below 0.8
  somewhere at N ≤ 16" would fire for any data set, and under DP's [−1, 1] normaliser even white
  noise sits below the prior's scale. GO 0 therefore asks whether the data's increments lose
  **clearly more than unstructured motion at the data's own scale would under the same arm and N**
  (the excess ratio E_N, §5.4), and reads each arm at its **deployed** call counts.
- **Diffusion Policy's schedule has a noise floor.** With 100 training steps and
  `squaredcos_cap_v2`, the smallest trained noise level is σ_min = 0.0251 in model units
  (σ_min² = 1 − ᾱ₀ = 6.3 × 10⁻⁴, from the schedule's formula; checked in gate G0-CF). The last
  step returns the posterior mean there, so a direction with standard deviation 0.01 keeps
  about 0.13 of its variance **even at N = 100**. A deficit can thus come from few steps or
  from the floor. GO 1's reference "the same model at N = 100" sees only the first; the
  reference "PH data" sees both. GO 0 reports them separately (F_N and R_100, §5.4).

---

## 1. What Phase 3.0 decides, and what it cannot

**Decides:**
1. Whether the external code and data are usable as the approved design assumes (pinned
   commits, licences, demo counts, a simulator that reproduces the recorded dynamics).
2. Whether time-indexed phase (subtask-termination) and gripper-transition tokens can be
   recovered reliably from replayed Robomimic states for Square and Can. GO 2 and GO 4 depend
   on them.
3. GO 0, per baseline arm at its deployed call counts: whether Gaussian closed-form theory
   predicts a loss of increment variance beyond the generic few-step shrink, large enough to
   be worth measuring with trained policies.
4. Which second domain, if any, is feasible.

**Cannot decide** (stated in the report, whatever the numbers):
- Whether trained policies actually lose the variability (GO 1). GO 0 assumes an exact
  posterior mean and a Gaussian conditional law; learned-network error can push the other way
  (Risk 3 of the review; E's few-call cells did).
- Whether any loss costs anything (GO 2), or survives better solvers and parameterisations
  with learned weights (GO 3).
- Whether the fine variability is task-relevant motion or teleoperation jitter (Risk 6).
- Anything about distilled or straightened samplers (Consistency Policy's student, reflow,
  shortcut, MeanFlow): outside GO 0's scope, tested only in GO 1–3.

---

## 2. Decisions taken with the user (2026-12-05) and the rules for a fair test

The user answered the five open choices on 2026-12-05. Items 1–3 are decided; items 4–5 asked for
Claude's best recommendation, which is written here, was debated with Gemini to agreement, and goes
to the user with the final plan.

1. **Code location (decided: the recommendation).** A new top-level package in this repo, named for
   its content: `realdata/` (code files may not carry phase labels), with its own tests, cluster
   scripts and push/pull scripts. External repositories (DP, HDP, Consistency Policy, robomimic,
   robosuite, MimicGen) are cloned at pinned commits on the cluster under
   `/mnt/scratch/p/<user>/external/`, never vendored or edited; any patch we need is kept as a diff
   inside `realdata/` and logged.
2. **Cluster resources (decided: whatever is best; CPU and GPU both available).** Phase 3.0 runs on
   **CPU only** (partition long, `--exclude=xcng1`), under about 15 CPU-hours. Nothing in it is
   GPU-shaped: the closed forms are small eigendecompositions, and the neighbour searches over about
   30,000 chunks take seconds to minutes per refit on CPU, run as parallel array jobs. A GPU job
   would only add queue time. Pre-authorised fallback: if the CPU runs would exceed about 25
   CPU-hours (§8), the neighbour search and ridge solves move to one GPU for at most 2 GPU-hours;
   that changes no result. GPU budget for 3.1+ comes with the 3.1 plan. Scratch use stays within
   about 30 GB.
3. **Storage (decided).** Scratch is not backed up and is purged (files untouched for about 30–60
   days, or when the disk is nearly full). So everything Phase 3.0 needs to reproduce or report its
   results is copied to the laptop at the end of **each** step, not at the end of the phase (§3.5).
   The **generated MimicGen Square set is deferred to 3.1**, when the external drive is available:
   it is report-only in GO 0, its size is unverified (several GB per set), and it would not fit the
   30 GB scratch and local-copy rule comfortably. In 3.0 only MimicGen's code and its Square
   *source* demos (small; needed for the subtask heuristics) are downloaded.
4. **Problem statement wording (recommendation: confirm v2, as v2.1 with three small edits; applied
   to the problem statement on 2026-12-05, revertible if you disagree).** v2
   is the better of the two: it is what you asked for (domain-general, robotics as the primary
   testbed), it was agreed with Gemini after the literature review, and the approved Phase 3 design
   (a second, non-robotics domain) already assumes it; v1 is robotics-only. Writing this plan showed
   that a measured deficit can come from sources the statement does not yet separate. The edits,
   nothing else changes:
   - **§1, "What is known", first bullet**, from "…unless many fine steps lie near t = 0" to "…unless
     many fine steps lie near t = 0 and the smallest noise level the sampler reaches lies below their
     scale" (the old wording contradicts the floor below).
   - **§1, tier 1, one added sentence:** "It must also separate the fine-detail-specific loss from
     the shrink that unstructured motion at the data's own scale also suffers at very few calls, and
     a few-step deficit from a noise floor: with a mean-only final step, a schedule whose smallest
     trained noise level lies above the fine detail's scale loses it even with many steps."
   - **§5, GO 1, a clarification in brackets** (no rule change): "(the same-model N = 100 reference
     sees only the few-step part; a schedule floor shows only against the data; Phase 3.1 states how
     the two are separated)".
5. **GO 0 rules (recommendation: the set below, built to be fair in both directions).** The approved
   one-line rule ("predicted retention in [0.8, 1.25] at the deployed N means that arm is NO-GO")
   stays at the core: each arm is read at its deployed N, the band [0.8, 1.25] means NO-GO, and
   nothing is pooled across arms. A rule that can only say yes is not a test, and a rule that hides
   its leniency is not fair, so the set is:
   - **(a) the excess rule.** An arm fires only if its increments lose clearly more than
     unstructured motion at the data's own scale would, under the same arm and N (E_N < 0.8,
     §5.4). Without it, GO 0 fires for any data set at 4–8 calls; and with a fixed prior-scale
     reference, DP's [−1, 1] normaliser alone would make white noise look like excess loss
     (Appendix A). A large loss that is not specific to fine detail is labelled SEVERE and
     reported, but is not a GO for this thread: the thread is about fine detail, and a generic
     few-step shrink is already known.
   - **(a′) two tiers.** Tier A, the samplers deployed at few calls (DP's real-robot DDIM, flow
     Euler), carries the main question. Tier B, samplers shipped at 100 steps (HDP, DP's simulation
     DDPM) read at {4, 8, 16}, is a labelled counterfactual speed-up question; it never counts as
     harm at a deployed step count, and alone it cannot open the main 3.1 study.
   - **(b) both errors held at 5%, each with the right construction.** GO claims that *some* cell
     shows excess, so it needs simultaneous bounds across all of the arm's verdict cells and N
     (false GO ≤ 5%). NO-GO claims that *every* cell shows none, which pointwise one-sided bounds
     already hold at 5% (intersection–union principle); simultaneous bounds there would make NO-GO
     harder than GO. Intervals come from half-sampling over demos, every estimator variant must
     agree, and a stability guard asks whether half the data would move the estimate or change the class (§5.5).
   - **(c) one normaliser per verdict, fixed now.** Every verdict is read under DP's normaliser;
     the 3.1 flow policy will use DP's pipeline, so only the sampler family differs (the
     fair-comparison rule of AGENTS.md). The z-score reading of every arm is reported beside it and
     flagged where it differs, and feeds the early warnings.
   - **(d) controls that show the test can say both yes and no.** Gate G0-EST has a clear positive,
     a boundary positive near the 0.8 line, a negative (white actions, E_N = 1 exactly), a rotation
     and heteroscedastic case, and a coverage check on 10 replicate data sets (§5.7).
   - **(e) UNCLEAR is not support.** UNCLEAR arms may go into 3.1 (a false NO-GO would end the
     thread unmeasured; a false GO only costs GPU time), but they face exactly the same GO 1–4
     thresholds, come after GO arms if the 3.1 budget forces a choice, and the report counts GO,
     NO-GO and UNCLEAR separately.
   - **(f) the approved plain rule is reported next to every verdict**, defined exactly in §5.6, and
     every disagreement is named with its reason, so the refinements cannot quietly drive the
     outcome.
   - **(g) the strongest competitors are binding.** A z-scored normaliser, delta parameterisations
     and better solvers or schedules get no verdict of their own; if any of them shows no excess
     loss where a deployed arm is GO, the 3.1 plan must include it as a primary competitor (early
     warnings, §5.6).
   - **(h) a negative result is a result.** If every Tier A arm is NO-GO, the report states that the
     mechanism is not predicted to matter on Robomimic, with the same prominence a GO would get.

---

## 3. Step 3.0a: environments and data manifest

### 3.1 External code, pinned

| Code | Commit / version | Used for | Source of the pin |
|:--|:--|:--|:--|
| Diffusion Policy (`real-stanford/diffusion_policy`) | `5ba07ac` | absolute-action conversion; DP schedules, normalisers, horizons, default Robomimic action space; later DP baselines | lit notes (code table) |
| diffusers | 0.11.1 (DP's pin) | the DDPM/DDIM schedulers whose arithmetic GO 0 reproduces | DP's `conda_environment.yaml` (notes) |
| diffusers, a recent release | version recorded | reference implementations of Heun and DPM-Solver++ for gate G0-CF (0.11.1 has no discrete Heun scheduler) | 3.0a |
| HDP (`sigmundhh/hybrid_diffusion`) | `e7706b9` | HDP's continuous schedule and samplers; demo-noise desk check | lit notes |
| Consistency Policy (`Aaditya-Prasad/consistency-policy`) | `eed0c46` | EDM teacher schedule (`CTM_Scheduler`) | lit notes |
| robomimic, robosuite, MuJoCo, MimicGen | versions recorded in the manifest; MimicGen at a commit recorded on clone | replay, subtask signals | 3.0a |

Every pin is checked on clone (commit hash, `LICENSE` file). A missing commit is a blocker
reported to the user, not silently replaced by HEAD. 3.0a also records, from `5ba07ac`'s
Robomimic low-dim task configs, **DP's default action space** (`abs_action` true or false)
and its normaliser for each action space.

### 3.2 Data

- **Robomimic** low-dimensional HDF5 for **Square and Can, PH and MH**, from the official
  Hugging Face repository (licence field recorded). No image datasets.
- **DP's Robomimic low-dim files** (expected: original and absolute-action versions; unverified),
  if DP still hosts them. Otherwise the absolute files are generated with DP's own conversion
  code at `5ba07ac`.
- **MimicGen:** code and the Square *source* demos only; the generated Square set is deferred to 3.1
  (§2 item 3).
- **Not downloaded:** DP's released checkpoints. 3.0a only records whether they are still
  listed (HTTP status, size).

### 3.3 Environments

Two environments on `/mnt/scratch`, both without rendering (`has_renderer=False`,
`has_offscreen_renderer=False`, `use_camera_obs=False`):
- **env-DP:** DP's pinned environment (its robosuite fork, MuJoCo, diffusers 0.11.1). Needed
  for the absolute conversion, for gate G0-CF's DP-lineage schedulers, and later for the DP
  baselines.
- **env-RM:** current robomimic + robosuite + MuJoCo bindings + MimicGen at compatible
  versions, for replay and subtask signals.

`pip freeze` of both goes into the manifest. **Fallback:** if env-DP cannot be built within
about one working day (its MuJoCo stack is the known risk), stop and ask the user. Options:
DP's pre-converted files plus a minimal environment with diffusers 0.11.1 only (enough for
GO 0), or a newer robosuite with a re-implemented absolute conversion validated by check RF3a.

### 3.4 Checks (manifest), each with a pass rule

| Id | Check | Pass |
|:--|:--|:--|
| D1 | Demo counts: PH 200 per task; MH 300 per task (6 operators × 50) with its operator and quality filter keys | exact counts; any difference is reported, and the MH rules adapt to the real keys before GO 0 |
| D2 | Episode lengths (mean ± SD) per set | report; Square against the paper's PH 151 ± 20, MH 269 ± 123 |
| D3 | Keys per demo: `states`, `actions` (7-D: Δ position, Δ axis-angle, gripper), low-dim obs keys, `model_file`, train/valid masks | all present |
| D4 | Action range: all \|a\| ≤ 1; gripper ∈ {−1, +1} | report any exceptions |
| D5 | Licences: Robomimic (MIT per HF), MimicGen data (CC-BY 4.0) and code (NVIDIA licence), DP, HDP, CP | each recorded with a link to the licence text |
| D6 | DP's released low-dim checkpoints: still listed? | record only |
| D7 | If DP's files and HF's files are both used: the same demos, compared on `states` and obs to 1e-6 (and on the 7-D `actions` where both files have them) | pass, or report which demos differ |
| D8 | SHA-256 of every downloaded file | recorded |

---

### 3.5 Storage and local copies

Scratch is not backed up and is purged (files untouched for about 30–60 days, or when the disk is
nearly full; user, 2026-12-05). Rule: **at the end of every step (3.0a, 3.0b, 3.0c), everything
needed to reproduce or report that step is pulled to the laptop** with a pull script, and the local
copies are checked against SHA-256 sums written on the cluster. The local destination is
`outputs/realdata/` in this repo (already ignored by git). The laptop has about 236 GB free.

| Kept locally | Why |
|:--|:--|
| The downloaded Robomimic low-dim files (Square and Can, PH and MH) and DP's absolute-action files, with their SHA-256 sums | the inputs; DP's own hosting could disappear. Expected well under 5 GB (sizes recorded in 3.0a); if the total of all local copies would exceed 30 GB, ask the user first |
| MimicGen's Square source demos | small; the subtask heuristics' reference |
| Tarballs of the pinned external repositories (DP, HDP, CP, MimicGen, robomimic, robosuite at their recorded commits or versions) | repositories can be deleted or rewritten; small |
| Environment lock files (`pip freeze`, `conda list --explicit`) for env-DP and env-RM, **and a `conda-pack` archive of each environment once it builds, plus the MuJoCo binaries it uses** | env-DP's old MuJoCo stack may not be rebuildable later (compiled extensions, yanked packages); the archive restores it as built |
| The `realdata/` git commit of every job, and the seeds and demo-index lists of every half-sample | to reproduce every interval and class exactly |
| The manifest, every audit and check output, the replay tokens and phase labels per demo, the chunk index, Σ̂ per phase and set (small matrices), the full-sample neighbour lists (not the per-half ones, which are re-created from the seeds), all GO 0 result JSON including every half-sample estimate, verdict outputs, gate outputs and job logs | everything the verdicts, figures and report are computed from |

Not kept locally: per-half neighbour lists and intermediate caches (re-created from the seeds). A purged scratch copy is
re-created from the local copy, never re-downloaded silently (a re-download must match the recorded
SHA-256). Later phases' large data (MimicGen generated sets, checkpoints) wait for the external drive.

## 4. Step 3.0b: replay audit

**Why:** GO 2 and GO 4 need phase tokens c_t read from the state, and GO 0 conditions on the
phase. MimicGen's subtask signals come from environment heuristics or manual annotation;
computing them on replayed Robomimic states is an inference, and the number of subtasks per
task is unverified. Robomimic's data were recorded with an older robosuite and MuJoCo stack,
so the simulator itself must be checked before anything else is read from it.

### 4.1 Tokens

- **Subtask-termination signals**, computed on every stored state with MimicGen's own
  heuristics at the pinned commit: Square from MimicGen's Square interface (expected: a
  nut-grasp signal, then task success); Can by applying the same primitives to robosuite's
  `PickPlaceCan` (grasp check on the can's geoms, then the can-in-bin success check). The Can
  version is our adaptation and is flagged as such. A subtask ends at the first 0→1 transition
  of its signal (MimicGen's rule).
- **Gripper-transition tokens:** the gripper command (action dimension 7) changing sign.
- **Phase label** c_t: the index of the current subtask (0 before the first termination, 1
  after it, …). A chunk's "plan" is its sequence of phase labels.
- **Steps after task success** (if a demo continues past it) are excluded from every chunk and
  every check below.

### 4.2 Checks

| Id | Check | Pass |
|:--|:--|:--|
| RF0 | One-step dynamics: reset to stored state s_t, apply a_t, compare with stored s_{t+1} (robot and object positions; quaternions compared up to sign), in env-RM and in env-DP | report the error distribution; flag "simulator mismatch" if the 95th percentile of object position error exceeds 1 mm |
| RF1 | Reset to each stored state (with the demo's `model_file`); regenerated low-dim obs equal the stored obs (quaternions up to sign) | max abs error ≤ 1e-5 on ≥ 99% of steps per set |
| RF2 | Open-loop replay of the stored actions from the initial state: final success and object-pose divergence over time | report only (open-loop contact drift can lower it without any data fault) |
| RF3a | Absolute conversion: at every stored state, DP's absolute target equals the controller goal recomputed independently from the stored delta action | max error ≤ 1e-6 (positions in m, rotations in rad) |
| RF3b | Open-loop replay of the absolute actions against RF2 | report only |
| T1 | PH: per demo, each subtask terminates exactly once, in order, and the task succeeds | ≥ 95% of PH demos per task |
| T2 | PH: the grasp termination falls within [−2, +10] steps of a gripper close command | ≥ 95% of PH demos per task |
| T3 | Subtasks per task; segment-length mean and SD; between-demo SD of each boundary time | report; the SD must be > 0 |
| T4 | Is the next switch uncertain given the state? For each PH step in the 8 steps before its boundary ([t_b − 8, t_b − 1]), take the 16 nearest other demos (one nearest state per demo, §5.2's features) and the share of them whose own boundary follows their matched state within 8 steps | report the share of steps whose rate lies in (0.1, 0.9). Under 10% flags that decision calibration (GO 2) may have little to measure |
| T5 | MH: T1–T3 per quality group; regrasp counts (≥ 2 close commands) | report only |
| H1 | HDP desk check (review item G6): read HDP's demo-collection scripts and the environment code they call, at `e7706b9`, for injected noise | classify "scripted, no noise" / "noise injected (where)" |

**If RF0 flags a mismatch**, RF2 and RF3b are read as simulator effects, and the user is told
before 3.1 relies on closed-loop evaluation in that environment. **If T1 or T2 fails** on a
task, phase tokens are not usable there as defined: GO 0 falls back to gripper-constant
segments as its phase proxy (§5.2), and the GO 2/GO 4 design goes back to the user with the
evidence (manual annotation of a subset, MimicGen's source demos only, or another task).

---

## 5. Step 3.0c: GO 0 spectral precheck

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-2-of-3.md
