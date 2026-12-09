> Plain text version of "Dataset E → the next phase: problem statement (proposal for decision)", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_PROBLEM_STATEMENT_v1_robotics_20261129.html)

# Dataset E → the next phase: problem statement (proposal for decision)

**Status:** ADOPTED by the user on 2026-11-29 (`DEC-20261129-E-PROBLEM`); the systematic literature search is the first step. Written by Claude (chat 7959d06d) after a 4-round debate with Gemini (xhigh, conversation 0a8788a0-241e-4e39-b3af-52044a730950). The debate converged with no open disagreement; its record is in `GEMINI_DEBATE_LOG.md`.

**User requirement (2026-11-29):** the statement should generalise beyond robotics while still supporting robotics. It will be revised after the literature search, whose question Q9 maps the domains that share the structure, and the revision will be debated with Gemini. The wording below is the adopted robotics-first version.

**Evidence:**
- reports: [`DATASET_E_ORACLE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md), [`DATASET_E_LEARNED_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md);
- log entries: `EXP-20261129-E-LEARNED`, `-FOLLOWUP`, `-PERCALL`, `-DDIM`;
- literature: only the verified set in `LIT-20261128-E-VARIANCE` and `LIT-20261128-E-ORDER`; anything else is marked "to verify".

---

## 1. The problem statement

> In Dataset E, **mean-only diffusion samplers** that generate trajectories keep the data's step-to-step variability only with many fine steps near t = 0.
> - With the exact mean, stochastic sampling keeps at most about half of it at 16 calls on any tested grid, and E's own uniform-grid sampler keeps under a fifth.
> - A second-order deterministic sampler on a grid dense near t = 0 keeps 94–99% at about 31 calls, but at most about two thirds at about 16.
>
> Where decisions read the trajectory, the loss miscalibrates them (shown for E's stochastic sampler). Coordinate-wise variance fixes (diagonal heads or isotropic scalars) overshoot increment variability 9–339× while the calibration improves. Trained networks add their own error, largest at high noise and in block patterns.
>
> **The open problem is the low-NFE regime:**
> 1. **First, test on real hybrid trajectory data** whether a dispersion deficit appears and costs anything downstream (decision calibration, coverage, task success). Run published baselines at their defaults and at about 16 calls or fewer, with stochastic samplers, well-configured deterministic samplers, and increment or velocity parameterisations. Also check whether variance fixes degrade physical feasibility where stochastic low-NFE sampling is used.
> 2. **Only then, find a reverse step** that keeps calibrated decisions and valid trajectory dispersion with a learned, imperfect model at about 16 calls or fewer.

## 2. Why this problem, in plain words

- **What goes wrong.** A posterior-mean step averages away the tiny step-to-step randomness of motion. What comes out is too smooth and too typical, and the choices that read the motion are mis-set.
  - A trained network does the same wherever it is accurate (`EXP-20261129-E-LEARNED`).
  - With few calls, its own error takes over. That error is largest at high noise and in block patterns (`EXP-20261129-E-PERCALL`).
- **What does not fix it:**
  - **More training:** the network converges to the posterior mean.
  - **The standard variance fixes:** they add independent noise to every coordinate, which becomes huge noise on increments. Every trajectory then leaves the law's support, even though the calibration improves. A decision-only evaluation would call that a success.
- **What does fix it, and where the real question lies:**
  - In exact tests, the full posterior covariance fixes both problems, but only where the discrete modes are resolved. Closed-form checks say the missing structure is plan-dependent and local in time, but that is untested in samplers and for calibration.
  - A well-configured deterministic sampler fixes the smoothness at about 31 calls in the exact-Gaussian case (`EXP-20261129-E-DDIM`).
  - So the open question is the **low-NFE regime (about 16 calls or fewer)**, and whether real learned samplers pay a real cost.
- **Why it is hybrid at all.** At its core this is a continuous trajectory problem. The hybrid parts are its consequences (miscalibrated decisions, distorted plan frequencies) and the plan-dependence of the structure a fix would need.

## 3. Candidates considered and set aside

| Candidate | Why it is not the main thread |
|:--|:--|
| Few-call single-call network error | Removed by 4+ calls per block; may shrink with more block-pattern training (untested). It is kept inside the main thread as "learned, imperfect model" |
| Order × anticipation (drawing motion before the action it prepares for) | Gone by about 8 steps per block and avoidable by order; in learned models only 39–77% of the oracle's size at N = 2. Kept as an order ablation |
| Invented anticipation (leak) | Not found: under 1% of real anticipation (`EXP-20261129-E-FOLLOWUP`) |
| Law F against J | No measurable sampler difference in E's lean settings |

## 4. What a solution must do (properties, not a method)

1. Keep the increment variability and the support of held-out trajectories, not only per-coordinate marginals.
2. Keep decisions that read the trajectory calibrated.
3. Work with a learned, imperfect mean (residual variance targets include the mean's error).
4. Win at matched cost against simply running more steps or a better deterministic sampler. Count all calls and wall-clock time.
5. Use only learnable quantities: the exact plan-known covariance is an oracle, not a method.
6. Beat the trivial baselines first:
   - increment or velocity parameterisation (data-space; distinct from E's `ar2a`, which is a reverse covariance shape);
   - temporally correlated forward noise (Biloš et al. 2211.02590; Structured-Diffuser 2509.25685; both in LIT-ORDER);
   - a well-configured deterministic sampler.

## 5. Phase 3: does it transfer to real data? (before any method)

- **Data** (choice open; all "to verify"): demonstrations that pair discrete skills or plans with continuous robot and object trajectories, ideally with a simulator. Candidates:
  - the tasks of Hybrid Diffusion Planner (2509.21983, in LIT-ORDER);
  - multi-stage manipulation suites (e.g. CALVIN, Franka Kitchen; to verify).
- **Baselines** (official implementations where available; matched capacity and compute; at least 3 seeds):
  - a hybrid planner in its native stochastic mode;
  - the same weights with well-configured deterministic samplers (DDIM and a second-order ODE solver, several schedules);
  - a learned diagonal and a scalar variance variant (secondary);
  - increment or velocity parameterisations;
  - all at N ∈ {4, 8, 16, 32, default}, plus a converged N ≥ 100 reference.
- **Metrics** (no exact law on real data):
  - first- and second-difference variance ratios against held-out demonstrations, per skill and phase;
  - within-plan spread from repeated draws;
  - feasibility (velocity, acceleration and jerk limits, collisions);
  - plan coverage and grammar validity;
  - action calibration given trajectory prefixes;
  - task success;
  - NFE and wall-clock time.
  - To separate missing variability from mean error, sweep N and use feasibility metrics.
- **GO** (fixed before data):
  1. At about 16 calls or fewer, the baselines under-disperse (a difference-variance ratio of 0.5 or less against held-out data) or lose within-plan diversity.
  2. **This loss costs something downstream:** calibration, coverage or task success.
  3. **DDIM gate:** deterministic sampling, at the best tested schedule and solver, does not resolve the deficit or its cost across N ≤ 32 and at the default. It still shows the loss when conditioned on ground-truth plans.
  4. **Hybrid relevance:** residual covariance differs across skills or modes.
- **NO-GO:** any of
  - well-configured deterministic sampling or a velocity parameterisation removes the deficit at N ≤ 16–32 with no feasibility cost;
  - the smoothing is harmless or helpful on every downstream metric;
  - the metrics cannot separate dispersion from mean error.

## 6. What must not be claimed

- **Novelty.** A 58-call search is not a systematic one. A systematic literature search, and an inspection of the baseline's sampler code (DDPM or DDIM, variance clipping), come first.
- **E's magnitudes for real data.** They depend on E's tiny step noise (0.005, 0.02) and integrated positions.
- **Anything beyond E's configuration.** All E sampler results are for stochastic DDPM on a uniform grid. The closed-form check covers exact Gaussian means only: not learned means, not mixture posteriors, not variance fixes on dense grids.
- **Confirmation of E's stage-3 hypotheses.** All four failed as written. Single seeds outside J-core.

## 7. Decisions for the user

1. **Adopt this problem statement** for Phase 3, or choose another thread (§3).
2. **Approve a systematic literature search** as the first step.
3. **Choose the real dataset and baselines** (§5).

> End of the document.
