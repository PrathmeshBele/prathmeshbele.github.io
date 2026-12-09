> Plain text version of "Phase 3 handoff: does the low-step loss of fine variability transfer to real data?", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_HANDOFF.html)

# Phase 3 handoff: does the low-step loss of fine variability transfer to real data?

**Status (2026-12-05):** the user approved Phase 3 as designed in
[`DATASET_E_PROBLEM_STATEMENT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md) §5
(`DEC-20261205-PHASE3`). Nothing for Phase 3 has been written or run yet. Work
continues in a fresh chat; this page is its starting point.

**Update (2026-12-05):** step 3.0-plan is drafted: [`PHASE3_0_PLAN.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-1-of-3.md)
(`PLAN-20261205-PHASE3-0`, now v7 after the user's answers to the open choices,
`DEC-20261205-PHASE3-0-CHOICES`; two Gemini debates at xhigh converged). It was approved on
2026-12-05 (`DEC-20261205-PHASE3-0-APPROVED`) and is binding; step 3.0a is in progress. The open choices of §6 below are answered in its §2.

## 1. Read first, in this order

1. `AGENTS.md`: the binding rules (scientific integrity, tests
   before training, logging, fair comparison). Also the memory files: cluster-only
   compute, Google Python style, no planning references in code, Gemini review.
2. [`DATASET_E_PROBLEM_STATEMENT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md) (v2): the
   problem, §5 (the approved Phase 3 design) and §6 (what must not be claimed).
3. `LIT_REVIEW_LOW_NFE_DISPERSION.md` (v4),
   sections "Phase-3 robotics design", "Second, non-robotics testbed" and
   "Risks that could end the thread". This is the full design; §5 is its summary.
4. [`DATASET_E_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md): what E
   found, in story form (§5 oracle phase, §6 learned phase, §8 sampler check).
5. `RESEARCH_LOG.md` entries `LIT-20261130-E-REVIEW`, `NOTE-20261203-E-FLOW`,
   `NOTE-20261203-E-NEON`, `REVIEW-20261202-E-EXTERNAL` and `DEC-20261205-PHASE3`.

## 2. What Phase 3 has to answer

Does a few-step diffusion or flow policy, trained on real robot demonstrations,
lose the fine within-mode variability (increments) that E showed a mean-only
reverse step loses, and does that loss cost anything downstream (decision
calibration, coverage, success)? Phase 3 is a measurement phase: no new method
is built unless GO 0–4 all fire.

## 3. Order of work

Phase 3.0 first. It needs no training, and its results decide whether the rest
is worth running (`NOTE-20261203-E-NEON`: run all of 3.0 before judging).

| Step | What | Output |
|---|---|---|
| 3.0-plan | Pre-registered Phase 3.0 plan: GO 0 estimator (residual covariance given o₀ and plan, k-NN or local regression, cross-validated bandwidth), parameterisations, each baseline's schedule and integrator, N ∈ {4, 5, 8, 10, 16}, pass band [0.8, 1.25]; replay-audit checks; second-domain audit criteria. **Gemini debate (xhigh), then user approval.** | `PLAN-…-PHASE3-0` |
| 3.0a | Cluster environment: robomimic, robosuite, MuJoCo (low-dimensional observations, no rendering); download Robomimic Square and Can, PH and MH. | env notes, data manifest |
| 3.0b | Replay audit: replay PH/MH demos, recover MimicGen-style subtask-termination and gripper-transition tokens, count subtasks per task, check object states and demo counts. | `AUDIT-…` |
| 3.0c | GO 0 spectral precheck: predicted mean-only retention on increments, per coordinate group (position, rotation, gripper), difference order, executed prefix and whole chunk, [−1, 1] and z-score units. | `EXP-…-GO0` |
| 3.0d | Second-domain feasibility audit (desk only): driving and 3D small molecules first; sports only if JointDiff's model code is out. Needs official code and weights at a commit, a research licence, discrete tokens tied to fine detail, a sampler that runs at several N. | `AUDIT-…` |
| 3.0-report | Phase 3.0 report for the advisor meeting, with the GO 0 verdict per arm. | doc + figures |
| 3.1+ | Only if 3.0 says go: baselines and GO 1–4 (§5), thresholds frozen after a finite-sample floor simulation. Needs its own plan and approval. | — |

Rough timeline (estimate, 2026-12-04): Phase 3.0 results in about 1–2 weeks;
a first trained-policy GO 1 slice about a week later; the full GO 1–4 verdict
about 6–8 weeks. Environment setup and cluster queues are the main risks.

## 4. Facts to verify before relying on them

All of these come from the literature notes, not from checks in this repo:

- Robomimic is MIT-licensed per its official Hugging Face repository; PH has
  200 demos per task; MH has six operators.
- MimicGen's subtask labels come from environment heuristics or manual
  annotation (`scripts/annotate_subtasks.py` in MimicGen); computing them on
  replayed robomimic states is an inference. Subtasks per task (probably about
  two for Square and Can) are unverified.
- Pinned commits: HDP `@e7706b9`, Diffusion Policy `@5ba07ac`, Consistency
  Policy `@eed0c46`.
- Whether Diffusion Policy's released Robomimic low-dimensional checkpoints are
  still downloadable (would shorten the first GO 1 slice).

## 5. Reuse from Dataset E

- `evaluation/closed_form_e.py` computes
  E-style closed-form retention. It hard-codes E's cosine VP schedule (ρ = 7,
  σ_min = 0.002, Euler last step for the Karras grids), so GO 0 needs a general
  version that takes each baseline's own schedule, scaling and integrator
  (for example `squaredcos_cap_v2` on a leading grid, VE Karras with σ_data,
  flow-matching Euler). Do not modify the E file; Datasets A–E stay frozen.
- Retention is scored on increments, tr(D S_N Dᵀ) / tr(D Σ̂ Dᵀ), never on the
  full-vector trace.

## 6. Open choices for the user (raise them in the plan, not before)

- Where Phase 3 code lives (a new top-level package in this repo, or a separate
  repo next to the external codebases).
- Cluster resources: GPU budget for 3.1+, and storage for Robomimic and
  MimicGen data.
- Whether problem statement v2's wording (§1) is formally confirmed; the
  approval of §5 is recorded as implying it.

## 7. Standing rules that matter most here

- Serious compute runs on the cluster only; the user submits jobs and pulls
  results. Local: reading, editing, quick unit tests and plotting from saved
  results, with `/Users/<user>/miniconda3/bin/python3`.
- Check `squeue` (ask the user) before pushing code that running jobs use.
- Code files never mention plans, logs, steps or dates.
- Every plan, verdict and root-cause claim gets a Gemini debate; code changes
  and reports get a Gemini review.
- Reports are plain-language stories with code links; old versions go to
  `docs/archive/`.
- Frame claims domain-generally; robotics is the supported testbed.

> End of the document.
