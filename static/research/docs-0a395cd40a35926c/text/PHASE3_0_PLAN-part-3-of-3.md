> Plain text version of "Phase 3.0 plan: environment, replay audit, GO 0 spectral precheck, second-domain audit", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_0_PLAN.html)

### 5.7 Gates before any real-data GO 0 number is read

- **G0-CF (closed form against reference implementations).** For every arm and every N computed:
  drive the reference implementation with the exact posterior-mean denoiser of a zero-mean Gaussian
  whose 60 eigenvalues span 10⁻⁶ to 1, for 20,000 samples, and compare each direction's sample
  variance with the closed form (pass: within 4 standard errors). References: diffusers 0.11.1's
  `DDIMScheduler` and `DDPMScheduler` on their own grids (env-DP); for grids that 0.11.1 cannot run
  (its DDIM step hard-codes the previous timestep as t − T/N), a direct implementation of the same
  update with explicit (t, s) pairs, itself checked against 0.11.1 on the leading grid; a recent
  diffusers' DPM-Solver++ scheduler (recorded version); for Heun, an independent step-by-step
  integrator of the VP probability-flow ODE in y = x/α (a recent diffusers' `HeunDiscreteScheduler`
  assumes VE-type σ scaling, so it is used only through that change of variables, as a second check);
  for HDP-cont, HDP's own continuous sampling loop at `e7706b9` (with its pinned diffusers) at
  N = 100 and at {4, 8, 16} where it runs there, otherwise the fallback's 0.11.1 leading DDPM; CP's `CTM_Scheduler`; a reference flow Euler. Also: the general code with E's
  cosine schedule reproduces `evaluation/closed_form_e.py`'s three maps to 1e-12 (E's file is
  imported, never changed), and the DP schedule's σ₀, σ₉₈, σ₉₉ match the library's
  `alphas_cumprod`.
- **G0-EST (estimator recovery on synthetic demos with an exact truth).**
  - *Generator.* A linear-Gaussian controlled system with two phases. State s_t (end-effector-like
    position and velocity, 6-D) with **no plant noise**, s_{t+1} = A_p s_t + B_p a_t with B_p of full
    column rank; a static per-demo context c (object-like, 8-D, drawn once per demo); per-step
    observations o_t = (s_t, c); actions a_t = K_p s_t + g(c) + η_t, with η an AR(1) process and g a
    fixed smooth nonlinear function of the static context only. With DP's window (conditioning on
    the two observations at indices t − 1 and t, chunk a_{t−1}, …, a_{t+T_p−2}), the past action
    a_{t−1} and the noise state η_{t−1} are exact functions of the conditioning, so a_{t−1} has zero
    conditional variance and Cov(x | o, phase) is the phase's linear-Gaussian conditional
    covariance: exact and independent of o, while the conditional mean is nonlinear in o through
    g(c). The truth is computed with exactly this alignment (3.0a confirms DP's alignment; if it
    differs, the generator follows DP's). Phase switches occur at times drawn independently of η,
    so selecting single-phase chunks does not distort the truth. A unit test checks the analytic
    truth against 20,000 simulated futures per query for 50 queries.
  - *Size:* like Square PH (200 demos of about 150 steps, horizon 16, chunks as in §5.2), with DP's
    min–max normaliser fitted on the synthetic data, exactly as on real data.
  - *Three cases with known answers*, set from the analytic truth:
    - **clear positive** (abs-like integrated positions; true E_N about 0.25 at every verdict N):
      every deployed arm's true verdict is GO;
    - **boundary positive** (true E_16 about 0.65 under DP-DDIM-lead): tests the pipeline near the
      0.8 line, where badly calibrated bounds would show;
    - **negative** (step-incr coordinates, actions white and independent of the state, so the
      conditional law equals the marginal and E_N = 1 exactly): every deployed arm's true verdict is
      NO-GO.
  - *Rotation and heteroscedastic case:* SO(3) end-effector rotations driven by the same linear
    system in the tangent space, rot6d and axis-angle parameterisations, anchor transport, and a
    noise scale that depends on c. Its truth is the retention of the pooled phase covariance
    E_o[Cov(x | o, phase)], computed by Monte Carlo (20,000 simulated futures for each of 200
    queries); the gap between that and the mean of per-query retentions is reported (it measures
    the homoscedastic approximation).
  - *Pass, all of:*
    (i) the increment-trace recovery tr(L Σ̂ Lᵀ) / tr(L Σ Lᵀ) lies in [0.92, 1.08] for first and
    second differences on the executed prefix (the verdict span; the whole chunk is reported);
    (ii) R̂_N and Ê_N within max(0.05, 0.15 × truth) of the truth in every verdict-type cell of every
    case;
    (iii) the true class (§5.6) in at least 95% of all cells, and the true arm verdict for every
    deployed arm in the clear positive (GO) and the negative (NO-GO) cases, so the pipeline is shown
    to say both yes and no; the boundary case's verdicts are reported;
    (iv) a unit test on independent draws recovers Σ to 1% with the k/(k+1) and the √(1 + Σ w²)
    corrections (this catches a missing or inverted k/(k+1) at any k);
    (v) **coverage:** on 10 independent replicate data sets of the boundary case, the simultaneous
    95% bounds of §5.5 cover the whole vector of true values (each upper bound above its true R_N and
    E_N) in at least 8 of 10, and each pointwise lower bound covers its true E_N in at least 85% of
    cell-replicates. (With true coverage 0.95, fewer than 8 of 10 has probability about 1%.)
  - The rotation maps (rot6d, axis-angle, transport) also have their own unit tests against direct
    matrix computations.
- **If a gate fails**, the code is fixed and the gate re-run before GO 0 touches real data. A
  failure that cannot be fixed goes to the user.

### 5.8 Predictions (Claude, written 2026-12-05, before any data)

"Primary cell" = position, first differences, executed prefix, pooled phases, PH. Point estimates
unless a class is named.

| Id | Prediction | Confidence |
|:--|:--|:--|
| P-ENV-1 | All three pinned commits clone, and env-DP builds on the cluster | 60% |
| P-ENV-2 | DP's default Robomimic low-dim configs at `5ba07ac` use native-delta actions, with separate absolute-action configs | 60% |
| P-DATA-1 | PH 200 and MH 300 (6 × 50, with quality filter keys) for Square and Can | 90% |
| P-DATA-2 | Square PH and MH means and SDs within 10% of 151 ± 20 and 269 ± 123 | 80% |
| P-REP-0 | RF0 raises no simulator-mismatch flag in env-RM | 65% |
| P-REP-1 | RF1 passes on every set | 85% |
| P-REP-2 | RF2: open-loop action replay succeeds in ≥ 80% of PH demos per task | 55% |
| P-REP-3 | RF3a passes | 85% |
| P-TOK-1 | Square and Can each have exactly two subtasks, and T1 passes on PH for both | 75% |
| P-TOK-2 | T2 passes on PH for both tasks | 70% |
| P-TOK-3 | MH has a higher regrasp rate than PH on both tasks | 80% |
| P-TOK-4 | T4: at least 10% of the steps have a rate in (0.1, 0.9), on both tasks | 60% |
| P-G0-0 | G0-CF passes for every arm; G0-EST passes | 90%; 70% |
| P-G0-1 | Floor: DP-DDIM-lead's R_100 < 0.8 in the primary cell, abs, DP's normaliser, both tasks | 70% |
| P-G0-2 | DP-DDIM-lead, abs, DP's normaliser: the primary cell is UNDER at all of N = 8, 10, 16, both tasks | 80% |
| P-G0-3 | FM-Euler-u, abs, DP's normaliser: GO on both tasks | 75% |
| P-G0-4 | native-delta keeps more than abs (R_16 of DP-DDIM-lead, DP's normaliser, primary cell) on both tasks, and is still GO | 60% |
| P-G0-5 | z-scores give a higher R_16 than DP's normaliser for DP-DDIM-lead in each of the four parameterisations, primary cell | 75% |
| P-G0-6 | step-incr with z-scores, DP-DDIM-lead: primary cell R_16 ≥ 0.8 on at least one task (Risk 1 near) | 50% |
| P-G0-7 | No solver/schedule early warning fires on either task (abs and native-delta, DP's normaliser) | 65% |
| P-G0-8 | CP-teacher is OVER at some N in 8–16 in abs, DP's normaliser, primary cell, on at least one task | 40% |
| P-G0-9 | Square has a lower R_16 than Can (DP-DDIM-lead, abs, DP's normaliser, primary cell) | 55% |
| P-G0-10 | Report-only, same cell as P-G0-9 but per set: each MH quality group above PH on its task (the MimicGen part moves to 3.1 with the generated data) | 60% |
| P-G0-11 | At least one Tier A arm is GO on each task | 85% |
| P-D2-1 | At least one explicit-bond molecular model passes audit criteria 1–5 | 65% |
| P-D2-2 | No driving candidate passes all of criteria 1–5 with a native discrete token coupled to fine kinematics | 55% |
| P-D2-3 | JointDiff's model code is still unreleased | 70% |

Predictions are scored in the EXP and AUDIT entries. A failed prediction changes no rule.

### 5.9 Code (no planning references in it)

- A general closed-form module: process coefficients α(t), σ(t) (VP discrete, VP continuous,
  linear flow, VE), the start variance, a grid, and one of the step types in §5.1, tracked per
  eigen-direction (vectorised: one `eigh` per Σ̂, then ‖L u_i‖² precomputed once per eigenbasis
  and reused across arms and N). The estimator, the synthetic generator for G0-EST, and torch-free
  verdict scripts that read stored JSON. PyTorch float64; NumPy only for file writing. Google
  style. Unit tests run locally before any push and as the first step of every job.
- Gemini reviews the code (review mode) before the first job. The user submits every job and pulls
  results.

---

## 6. Step 3.0d: second-domain feasibility audit (desk only)

**Criteria.** A candidate passes the audit only with all of 1–5 in primary sources (6 is computed
later):
1. Official code **and** weights at a recorded commit or release.
2. A data licence that permits research use.
3. Discrete tokens coupled to fine continuous detail: jointly generated tokens that read it or
   change its local covariance (for example explicit bond orders against interatomic geometry;
   validity, traffic-light or mode tokens against kinematics), **or** discrete events evaluable by
   a geometric or kinematic rule on the generated continuous state.
4. A sampler that runs at several N (a step count exposed in code, not only in the paper).
5. **Within-structure variability is estimable for the data the weights cover:** repeated or
   near-repeated draws of the continuous detail for the same discrete structure. Molecules: several
   conformers per molecular graph (for example GEOM); a model released only for QM9 (one conformer
   per molecule) fails. Driving: enough scenes per behaviour mode for a conditional covariance.
6. GO 0 passes (only after a domain-specific addendum to this plan, below).

Also recorded: inference cost per sample at the default N; data size.

**Candidates, in order:**
- **3D small molecules:** explicit-bond flow or diffusion models (FlowMol, SemlaFlow, MiDi,
  EQGAT-diff and any others found); EDM-style models that infer bonds after generation are recorded
  as weaker on criterion 3.
- **Driving:** diffusion or flow models with official code and weights on WOMD (WOSAC), nuPlan or
  NAVSIM, starting from the review's leads (SceneDiffuser and SceneDiffuser++, DiffusionDrive, VBD)
  and extended by search. Check the review's unverified recollection that DiffusionDrive is a NAVSIM
  planner, not a WOSAC sim agent.
- **Sports:** only if JointDiff's model code has been released (one check of the official
  repository).

**Procedure and evidence standard:**
- Every claim is tagged with its primary source: a repository file at a commit, a `LICENSE` file, a
  model card or weights URL, a data licence page. Anything else is "not verified".
- Search budget: about 30 web queries plus repository reads. Stop early once one candidate per
  domain passes criteria 1–5. Searches and their counts are logged, so "not found" is bounded.
- Output: a table of candidates against criteria 1–5 with links; a recommendation of at most one
  primary and one backup domain, or "none feasible".
- Gemini reviews the audit (review mode).

**GO 0 for the second domain** follows the same principles: condition on the discrete structure
(for molecules, the molecular graph); score fine-detail functionals (bond lengths and angles through
linearised Jacobians, rigid motions removed), never the full coordinate trace; reproduce the model's
own schedule and step; the same excess rule and classes (§5.4–5.6). Its estimator details depend on
the chosen domain, so they come as a short addendum after 3.0d, which the user approves before it
runs.

---

## 7. Step 3.0-report

- A story-style report (`docs/PHASE3_0_REPORT.md`) for the advisor meeting, with code links: what
  was checked, the replay audit, the GO 0 verdict per arm with its window, E_N, F_N and the floor,
  the spectra, the early warnings, the second-domain table, scored predictions, and what 3.0 cannot
  claim (§1).
- Fairness in the report: GO, NO-GO and UNCLEAR are counted separately; raw R_N stands next to
  every E_N; the approved plain rule's reading stands next to every verdict, with each disagreement
  named; a NO-GO outcome is reported as a finding with the same prominence as a GO.
- Figures from saved results only (retention and excess ratio against N per arm, spectra,
  phase-token timelines), each with its data file.
- The GO 0 verdicts go through a Gemini debate (xhigh) before the report states them; the report
  itself gets a Gemini review.

---

## 8. Compute, storage, timeline (estimates)

| Item | Estimate |
|:--|:--|
| Environment builds and downloads (3.0a) | about 2 CPU-hours of jobs; under 30 GB scratch |
| Local copies (§3.5) | expected under 15 GB on the laptop (data under 5 GB; environment archives a few GB each), pulled and checksum-verified after every step |
| Replay audit (3.0b) | under 1 CPU-hour (about 1,000 demos × 150–700 steps, no rendering; RF0 in two environments) |
| G0-CF and G0-EST | about 5 CPU-hours (four synthetic cases, 10 coverage replicates with 500 halves each, Monte Carlo truth for the rotation case) |
| GO 0 (3.0c) | about 10–20 CPU-hours, run as array jobs (a few hours of wall clock): 500 half-sample refits per data set (each half about 15,000 chunks; neighbours depend only on o, so they are shared across parameterisations and normalisations), chunked float32 distances and ridge solves, batched float64 `eigh`. Runtime is measured on G0-EST first |
| GPU | none planned. Pre-authorised fallback, at most 2 GPU-hours on one card, for the neighbour search and ridge solves if the CPU runs would exceed about 25 CPU-hours; it changes no result |
| Calendar | about 1–2 weeks to the report (environment build and queues are the main risks), consistent with the handoff estimate |

---

## 9. What happens after 3.0 (decision rules)

| Outcome | Next |
|:--|:--|
| A Tier A arm is GO or UNCLEAR on Square and/or Can, tokens usable | write the 3.1 plan (baselines, GO 1–4, finite-sample floor simulation, GPU budget) for user approval; GO 1 is measured on those arms at their windows; its references account for the floor (F_N against R_N) and separate generic from fine-detail loss |
| Only Tier B arms fire on a task | 3.1 there is limited to a labelled counterfactual speed-up study of HDP (and DP-DDPM if distinct) |
| As above, tokens not usable | GO 1 and GO 3 can proceed; the GO 2/GO 4 redesign goes to the user first |
| Every Tier A arm is NO-GO on both tasks | a finding in its own right, reported with the same prominence as a GO: the mechanism is not predicted to matter on Robomimic; no training for the dispersion thread there; the report goes to the advisor meeting with the alternatives in `NOTE-20261203-E-NEON` |
| An early warning fires | stated in the report; the named competitor becomes primary in 3.1; the user may decide not to fund 3.1 |
| No second domain passes 3.0d | robotics only, recorded as a limit of any later claim |

---

## 10. Logging and reviews

- Entries: `AUDIT-…-P3-ENV`, `AUDIT-…-P3-REPLAY`, `EXP-…-P3-GO0` (with the scored predictions),
  `AUDIT-…-P3-DOMAIN2`, `DOC-…-P3-0-REPORT`, plus `IMPL-…` entries for code.
- Gemini: this plan (debate, xhigh); code (review); GO 0 verdicts (debate, xhigh); the second-domain
  audit and the report (review). Exchanges in `GEMINI_DEBATE_LOG.md`.
- Verdicts come only from the verdict scripts. Failed and inconclusive results stay in the log.

---

## Appendix A. Why the reading rules look the way they do (closed-form illustration)

Scalar Gaussian algebra (Claude, local, 2026-12-05; no data; gate G0-CF's code will reproduce it).
Retention of one direction with standard deviation √λ in model units, exact posterior mean, start
N(0, 1):

| √λ | 0.010 | 0.032 | 0.100 | 0.316 | 1.000 |
|:--|--:|--:|--:|--:|--:|
| **DP schedule, DDIM, leading grid,** N = 4 | 0.14 | 0.32 | 0.22 | 0.41 | 0.63 |
| N = 8 | 0.13 | 0.34 | 0.37 | 0.65 | 0.78 |
| N = 16 | 0.13 | 0.39 | 0.57 | 0.80 | 0.88 |
| N = 100 | 0.13 | 0.55 | 0.86 | 0.96 | 0.98 |
| **DP schedule, DDPM, all 100 steps** | 0.13 | 0.48 | 0.76 | 0.90 | 0.96 |
| **Flow, Euler, uniform grid,** N = 4 | 0.00 | 0.01 | 0.08 | 0.36 | 0.52 |
| N = 16 | 0.02 | 0.17 | 0.56 | 0.79 | 0.85 |
| N = 100 | 0.43 | 0.77 | 0.91 | 0.96 | 0.98 |

Consequences for the rules:
1. **At 4–8 calls every first-order arm is below 0.8 even at λ = 1** (the last column). A bare
   "below 0.8 at some N ≤ 16" therefore fires for any data, including an isotropic N(0, I). Nor is
   the prior's scale the right yardstick: DP's [−1, 1] normaliser leaves even white noise at a
   marginal variance of about 0.06–0.12 (range-normalised over about 30,000 steps), and flow Euler at
   N = 4 keeps 0.36 of v = 0.1 against 0.52 of v = 1, so a prior-scale reference would call white
   noise "excess loss". The excess ratio E_N therefore divides by the retention of unstructured
   motion at the data's own marginal scale: white noise gives E_N = 1 exactly, and only conditional
   detail that is small relative to the data's own scale gives E_N < 1.
2. **The DP lineage has a floor.** At √λ = 0.01 retention is about 0.13 at every N, including all
   100 DDPM steps: the last step returns the posterior mean at σ₀ = 0.0251 and keeps about
   λ / (λ + σ₀²). Comparing N ≤ 16 with N = 100 of the same model cannot see this part; comparing
   with the data can. Hence F_N and R_100 are reported separately.
3. **Retention is not monotone in λ at few steps** on the leading grid (√λ = 0.032 keeps more than
   0.1 at N = 4), so no bias direction is assumed (§5.2), and P-G0-5 is stated only at N = 16, where
   the table is monotone.
4. **Some first-order arms cannot reach the band at all.** Over every λ, flow Euler keeps at most
   0.724 at N = 8, 0.773 at N = 10 and 0.851 at N = 16 (the maximum sits at λ ≈ 1). So the GO 3
   early warnings use "no excess loss" (class NO-EXCESS), not BAND alone (§5.6).
5. **The capped schedule's top step is extreme:** β₉₉ is capped at 0.999, so σ₉₉ = 2029 against
   σ₉₈ = 64.2. Karras-type grids therefore start from σ₉₈ (DP-Heun, §5.3).

> End of the document.
