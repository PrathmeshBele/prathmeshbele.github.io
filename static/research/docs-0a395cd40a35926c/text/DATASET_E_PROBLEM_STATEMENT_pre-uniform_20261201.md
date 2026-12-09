> Plain text version of "The phase after Dataset E: problem statement (v2, generalised)", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_PROBLEM_STATEMENT_pre-uniform_20261201.html)

# The phase after Dataset E: problem statement (v2, generalised)

**Status:**
- **v2, 2026-11-30.** This version is generalised beyond robotics at the user's request ("generalizable, instead of being limited to robotics, while definitely being able to support robotics").
- It was revised after the systematic literature search (`LIT_REVIEW_LOW_NFE_DISPERSION.md`, v4) and agreed by Claude and Gemini with no open disagreement:
  - Claude: chat 7959d06d;
  - Gemini: 4 Carbon high, conversation 454aff2c-63c1-4dc9-b415-5d6f3249b387, rounds 1–2;
  - log entries: `GEMINI_DEBATE_LOG.md` and `LIT-20261130-E-REVIEW`.
- **It awaits the user's confirmation** (§7).
- The adopted robotics-first v1 (`DEC-20261129-E-PROBLEM`) is in [`archive/DATASET_E_PROBLEM_STATEMENT_v1_robotics_20261129.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT_v1_robotics_20261129.md).

**Evidence:**
- Dataset E: [`DATASET_E_ORACLE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md), [`DATASET_E_LEARNED_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md), and the log entries `EXP-20261129-E-LEARNED`, `-FOLLOWUP`, `-PERCALL` and `-DDIM`.
- Literature: the v4 review. Its "not found" verdicts are bounded by a budget-stopped search.

---

## 1. The problem statement

> **Setting.** Many generative tasks produce continuous data together with discrete tokens. Much of the meaningful continuous variability sits in **small, strongly correlated fine detail**: trajectory increments, interaction-scale relative positions, bond geometry. The discrete tokens either read that detail (a contact, possession or bond decided from it) or change its local covariance (a skill or phase switch). The generator is a diffusion or flow model run at few steps with an imperfect learned network.
>
> **What is known.**
> - A reverse step that uses only the posterior mean shrinks exactly these small-variance directions, unless many fine steps lie near t = 0.
> - Independent per-coordinate noise inflates fine differences by about 1/(1 − ρ).
> - No single-Gaussian reverse step can be exact for a mixture law, and at large steps it bridges unresolved modes.
> - Fixed structured reverse covariances already exist for sequences and robot trajectories.
>
> **What Dataset E adds.** All of these come from the exact-Gaussian, plan-resolved closed form, except the trained-network result in the third bullet.
> - No tested sampler keeps the step-to-step variability accurately at about 16 calls or fewer. Stochastic and first-order steps keep at most about two thirds, and E's own uniform-grid stochastic sampler keeps under a fifth.
> - Heun on a quadratic grid keeps about two thirds at 15 calls and 94–99% at 31. On steep Karras grids it overshoots, by 2.5–7.8× at 15 calls.
> - With trained networks at 1–2 calls per block, the network's own error replaces B0's missing noise: learned rows carry 0.4–1.5× the law's step innovation where B0 has 0.00–0.07, and one isolated t = 1 call on law contexts gives 2.0–3.8× the law's object step variance.
>
> **The problem, in three tiers.**
> 1. **Measure.** At about 16 calls or fewer, do learned hybrid generators lose within-mode fine variability against held-out data?
>    - This must be separated from mean error, from mode collapse, from difference parameterisations and from spectrum-aware ODE solvers.
> 2. **Consequence.** Does that loss miscalibrate the discrete decisions that read the detail, or cut coverage or success? Do coordinate-wise variance fixes trade calibration against feasibility?
> 3. **Method, only if 1 and 2 hold.** Find a reverse step that keeps both, with an imperfect network.
>    - It must work where modes are resolved, and be paired with early mode commitment or a mixture kernel where they are not.
>    - It must win at matched cost against more steps, better schedules and solvers, difference parameterisations and fixed structured covariances.
>
> **Testbeds.** Robotic manipulation is primary: skill, phase, contact and gripper decisions on trajectories. A second, non-robotics domain with the same ingredients tests generality.

## 2. Why this problem, in plain words

- **What goes wrong.** A posterior-mean step averages away the tiny, correlated detail. What comes out is too smooth and too typical, and the choices that read the detail are mis-set (shown in E for its stochastic sampler).
- **What is new and what is not.**
  - The mechanism is prior art (Heek et al.; Align Your Steps; Benita et al.; Merizzi et al. note reports back to DDIM).
  - What the search did not find:
    - a measurement of within-mode fine variability against held-out data as a function of step count;
    - a calibration check of discrete decisions that read generated continuous data;
    - a calibration-versus-feasibility dissociation for variance fixes.
  - These are "not found in this search", not proven absent.
- **Why it might matter in practice.**
  - Deployed continuous robot policies already run at 1–16 calls (π0 10 Euler, GR00T 4, Diffusion Policy's real-robot DDIM 8–16, Consistency Policy 1–3).
  - Their metrics (success, mode entropy, "lower jerk is better") cannot see the deficit.
  - Most published hybrid planners run 100–200 steps (HDP, Hybrid Flow Matching, SkillDiffuser, Generative Skill Chaining), so what happens when they are run faster is untested.
- **Why it might not.**
  - Several papers find fewer steps or less noise harmless or helpful (BESO, Dense-Jump, DAMPC).
  - Low-level controllers filter fine detail.
  - Delta-action spaces may lack E's tiny eigenvalues.
  - Learned-network error can push toward over-dispersion instead.
  - Phase 3 exists to find out.
- **Why it is hybrid at all.** At its core this is a continuous problem. The hybrid parts are its consequences (miscalibrated decisions, distorted plan frequencies) and the mode dependence of the structure a fix would need.

**Domain-general parts:**
- the shrinkage mechanism;
- the 1/(1 − ρ) difference inflation;
- the mixture-bridging limit;
- the blind spot of per-sample hybrid metrics;
- learned high-noise error and prior under-contraction pushing the other way.

**Robotics-specific parts:**
- deployed defaults;
- absolute against delta action spaces (Diffusion Policy uses absolute positions on Robomimic; Feng et al. favour chunk-wise deltas);
- chunking, temporal ensembling, `clip_sample` and low-level controllers;
- success-based and "lower jerk is better" evaluation;
- scripted demonstrations in some benchmarks.

## 3. Candidates considered and set aside (unchanged from v1)

| Candidate | Why it is not the main thread |
|:--|:--|
| Few-call single-call network error | Removed by 4+ calls per block; kept inside the main thread as "learned, imperfect model" |
| Order × anticipation | Gone by about 8 steps per block and avoidable by order; kept as an order ablation (HDP's `disc_first_sample` and related samplers) |
| Invented anticipation (leak) | Not found: under 1% of real anticipation (`EXP-20261129-E-FOLLOWUP`) |
| Law F against J | No measurable sampler difference in E's lean settings |

## 4. What a solution must do (properties, not a method)

1. Keep the fine variability (increments, or local geometry) and the support of held-out data, not only per-coordinate marginals.
2. Keep the discrete decisions that read the detail calibrated.
3. Work with a learned, imperfect mean. Residual variance targets include the mean's error.
4. Handle unresolved modes. A single Gaussian step bridges them, so pair it with mode commitment or a mixture kernel.
5. Win at matched cost against more steps and well-configured solvers, counting all network calls, JVPs and wall-clock time.
6. Use only learnable quantities. The exact plan-known covariance is an oracle, not a method.
7. Beat the published baselines first:
   - difference or velocity parameterisations;
   - spectrum-aware schedules;
   - noise corrections (aDDIM, churn);
   - temporally correlated forward noise;
   - published structured reverse covariances: fixed trajectory priors (Biloš et al.; Structured-Diffuser) and JVP or stationary-basis covariances (Lanczos; the Fourier-block covariance; K-DCT).

## 5. Phase 3: does it transfer to real data? (before any method)

The full design is in the v4 review, under "Phase-3 robotics design". In short:

- **GO 0, spectral precheck (no training).** Estimate each candidate dataset's residual covariance, conditioned on the initial scene and the plan, in the model's own normalised units and in each parameterisation (absolute against delta). Then compute E-style closed-form mean-only retention for each baseline's own schedule and integrator at N ∈ {4, 8, 16}. Retention is scored on increments (or on linearised bond-length and angle Jacobians, with rigid motions removed, for molecules), never on the full-vector trace.
  - If the predicted retention lies in [0.8, 1.25] at the deployed N, that arm is NO-GO before any training.
- **Robotics: one dataset for all GO criteria.**
  - The data are Robomimic Square and Can (PH; MH stratified by operator; MIT), in closed-loop MuJoCo.
  - The discrete tokens are time-indexed phase or subtask-termination tokens and gripper transitions. They come from MimicGen-style subtask signals, to be checked by a replay audit.
  - The controls are MimicGen's generated Square data (narrow) and HDP's tasks (order ablation only).
- **Second domain: chosen by a pre-registered feasibility audit.** Driving and 3D small molecules are checked first; sports only if JointDiff's model code is released.
  - A candidate needs official code and weights at a commit, a research licence, discrete tokens coupled to the fine detail (or evaluable against a rule on it), and a sampler that runs at several N.
  - It must also pass GO 0.
- **Baselines (lean):**
  - At N ∈ {4, 8, 16, 32, default, 100}, 3 seeds, raw and EMA weights, temporal ensembling off.
  - HDP, adapted to Robomimic, in absolute and delta spaces, with its joint and discrete-first samplers and plan-conditioned continuous sampling.
  - Diffusion Policy in position and delta spaces, with DDPM, and with DDIM on the shipped against start-matched dense grids.
  - The same-weights ODE gate: Heun at matched calls, DPM-Solver++ and an AYS-type schedule.
  - A flow-matching policy and Consistency Policy.
  - A coordinate-variance probe.
  - Structured covariances are deferred to the method phase.
- **Metrics:**
  - difference-variance ratios against PH data and against the same model at N = 100;
  - the CRPS or energy score split into accuracy and spread;
  - increment spread-skill and rank histograms (PH only);
  - two-sided spectra;
  - plan TV and mode entropy;
  - decision ECE, log score and reliability;
  - feasibility exceedance against human percentiles;
  - success, calls and wall-clock time.
- **GO**, read per sampler and parameterisation, never pooled. It needs all of GO 0–4 in robotics and GO 0–3 in the second domain, across 3 seeds:
  - **GO 0:** the precheck passes, as above.
  - **GO 1, within-mode deficit:** at ≤ 16 calls, plan-conditioned baselines show an increment ratio ≤ 0.5 (or spread-skill ≤ 0.7 with a U-shaped rank histogram and no dominant CRPS accuracy error), against both PH data and the same model at N = 100.
  - **GO 2, downstream cost:** the decision or coverage metrics worsen by more than 2× the matched floor, or success drops by at least 5 points.
  - **GO 3, solver and parameterisation gate:** neither the best solver nor a delta parameterisation removes the deficit and its cost, including with ground-truth plans.
  - **GO 4, dissociation and hybrid structure:** coordinate-wise fixes break feasibility, and covariances differ across phases.
  - Thresholds are frozen in the Phase-3 plan after a finite-sample floor simulation.
- **NO-GO** if any of these holds:
  - a delta parameterisation or a dense or spectrum-aware ODE removes the cost at ≤ 16 calls;
  - learned high-noise error dominates;
  - the smoothing is neutral or helpful on every downstream metric.

## 6. What must not be claimed

- **Novelty of the mechanism.** It is prior art. Any novelty claim (measurement in hybrid generators, the calibration consequence, a learned mode-dependent covariance for sequences) needs a fresh search first. The review's searches stopped on budget, with known gaps: Q4 in weather, MD and driving; Schrödinger bridges; Semantic Scholar snowballing; IEEE CDC/ACC; abstract-only hybrid papers.
- **E's magnitudes for real data.** They depend on E's tiny step noise and integrated positions.
- **Anything beyond E's configuration.** E's sampler results are for stochastic DDPM on a uniform grid. The closed-form check covers exact Gaussian means only.
- **That hybrid models are harmed at their deployed step counts.** They mostly run 100–200 steps.
- **Confirmation of E's stage-3 hypotheses.** All four failed as written, and runs are single-seed outside J-core.

## 7. Decisions for the user

1. **Confirm this generalised statement (v2)** in place of the adopted v1, or ask for changes.
2. **Approve Phase 3.0:**
   - the spectral precheck (GO 0);
   - the Robomimic replay audit (subtask signals, object states, demo counts);
   - the second-domain feasibility audit.
   These are cheap and come before any training.
3. **The real dataset and baselines** (decision 3 from v1) are now proposed in §5. Confirm them or change them.

> End of the document.
