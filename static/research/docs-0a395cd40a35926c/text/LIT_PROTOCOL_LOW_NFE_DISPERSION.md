> Plain text version of "Systematic literature search: low-NFE dispersion in hybrid trajectory diffusion (protocol)", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/LIT_PROTOCOL_LOW_NFE_DISPERSION.html)

# Systematic literature search: low-NFE dispersion in hybrid trajectory diffusion (protocol)

**Status:** protocol, written 2026-11-29 before any search (LIT-PROTOCOL-20261129). Serves the adopted problem statement [`DATASET_E_PROBLEM_STATEMENT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md) (DEC-20261129-E-PROBLEM).

**Already verified, not repeated:** `LIT-20261128-E-VARIANCE` and `LIT-20261128-E-ORDER` (RESEARCH_LOG.md).
- They cover: Improved DDPM, Analytic-DPM, SN/NPR-DPM, OCM; Vecchia/Schäfer; DDGAN, GMS, GMFlow; HDP, Diffusion Forcing, Decision Diffuser, Discrete Forcing, MiDi, Interleaved Gibbs Diffusion, CANDI, K-DCT, Biloš et al., Structured-Diffuser, PaCoDi.
- They are reused, and re-read only where a new question needs a detail they did not check.

## 1. Questions

| # | Question | Why it matters (problem statement section) |
|:--|:--|:--|
| Q1 | Which samplers, step counts and schedules do diffusion and flow policies and planners for robot or trajectory data use, at their defaults and in low-NFE variants (≤ 16 calls)? | the baselines and the DDIM gate (§5) |
| Q2 | Does any work report under-dispersion, over-smoothing, loss of within-mode diversity or mode collapse of generated trajectories at low NFE, or a downstream cost from it (success, calibration, coverage)? | does the failure already have a name and evidence? (§1, §6) |
| Q3 | Few-step methods for trajectory or action generation (consistency, distillation, shortcut, rectified or flow matching, one-step policies): do they measure diversity or dispersion, and how? | competitors in the low-NFE regime (§1 ii) |
| Q4 | Reverse-step covariance beyond diagonal or scalar: structured, low-rank, temporally correlated or learned-full covariance, Gaussian-mixture or non-Gaussian kernels, especially for sequences or few steps | prior art for a Phase-4 method; novelty limits (§6) |
| Q5 | Parameterisation and noise structure for trajectories: delta, velocity or increment actions; temporally correlated forward noise; smoothness priors; action chunking. Do they change dispersion at low NFE? | trivial baselines (§4.6) |
| Q6 | Hybrid discrete–continuous generation of plans or skills with trajectories (diffusion or flow): how is discrete–continuous consistency evaluated, and is a calibration-versus-feasibility dissociation reported? | the hybrid consequences (§2) |
| Q7 | Benchmarks pairing discrete skills or plans with continuous robot and object trajectories, with simulators and public data (e.g. HDP's tasks, CALVIN, Franka Kitchen, LIBERO, RLBench, TAMP suites): availability, licence, size, metrics | the Phase-3 dataset choice (§5) |
| Q8 | Metrics for trajectory dispersion, diversity and feasibility without an exact law (difference variances, jerk, spectral power, MMD or Wasserstein on velocities, coverage) | Phase-3 metrics (§5) |

## 2. Sources and search

- **Sources:** arXiv (abstract and HTML pages), Semantic Scholar, OpenReview (ICLR, NeurIPS), the proceedings pages of ICML, CoRL, RSS, ICRA, IROS and RA-L, project pages and official code repositories (for sampler defaults, Q1, Q7). Google Scholar only to find versions.
- **Years:** 2020 to 2026 (DDPM onwards), plus older classics only where a question needs them (e.g. Vecchia).
- **Search strings,** run per question and adapted per source:
  - **Q1:** "diffusion policy" sampler steps; "DDIM" robot policy; "flow matching policy" inference steps; "diffusion planner" denoising steps.
  - **Q2:** diffusion policy "mode collapse" OR "over-smoothing" OR "diversity" "few steps"; "under-dispersion" diffusion trajectories; "low-temperature" diffusion policy.
  - **Q3:** "consistency policy"; "one-step diffusion policy"; "shortcut model" robot; "rectified flow" policy; distillation diffusion policy diversity.
  - **Q4:** diffusion "reverse covariance" structured OR "low-rank" OR "full covariance"; "Gaussian mixture" diffusion sampler few steps; "optimal covariance" diffusion; "learned variance" diffusion sequences.
  - **Q5:** diffusion policy "delta actions" OR "velocity"; "temporally correlated noise" diffusion trajectories; "action chunking" diffusion smoothness.
  - **Q6:** "hybrid" diffusion "discrete" "continuous" planning skills; "skill" diffusion "task and motion planning"; mixed discrete continuous diffusion robotics.
  - **Q7:** CALVIN, Franka Kitchen, LIBERO, RLBench, TAMP benchmark with skill labels and simulator.
  - **Q8:** trajectory generation diversity metric; "jerk" diffusion policy evaluation; MMD velocity distribution motion generation.
- **Snowballing:** one level of references and citations from each included core paper.

## 3. Inclusion and exclusion

- **Include:** peer-reviewed papers or preprints with a method or measurement relevant to a question; official code or docs for sampler defaults.
- **Exclude:** blog posts and secondary summaries as evidence (allowed only as pointers to a primary source); image-only work, unless it is about reverse covariance or few-step kernels (Q4).
- **Core and peripheral:** a paper is *core* if it answers a question directly; *peripheral* if it is adjacent. Peripheral papers are listed in a table but not read in full.

## 4. Extraction and verification

- **Fields per core paper:** ID (arXiv or DOI), venue (or "preprint"), the question(s) it answers, data or task, sampler or step count, what is measured, the claim relevant to us, and a supporting quote with its section or equation.
- **Verification rule** (as in the LIT entries):
  - every claim used in a conclusion must be checked against the primary source's text (abstract, HTML or PDF), with the quoted passage recorded;
  - venues seen only in snippets are marked "venue unverified";
  - anything not read is marked "not verified" and cannot support a conclusion.
- **"Not found"** is reported as "not found in this search (N queries, sources)", never as absence.

## 5. Outputs

- `docs/LIT_REVIEW_LOW_NFE_DISPERSION.md`:
  - per-question findings, with the verified claims and quotes;
  - an extraction table;
  - what this means for the problem statement (does it stand, has it been addressed, which baselines and benchmarks);
  - the explicit gaps, with the search effort behind each "not found".
- A RESEARCH_LOG entry (LIT-20261129-…) summarising it.
- **Review:** the review gets a Gemini critique (coverage and over-claiming) and a spot-check of quotes against sources before it informs any decision.

## 6. Stop rule

- The search for a question stops when two consecutive search rounds (new strings or sources) add no new core paper, or after about 40 queries per question.
- Anything still open is listed as a gap.

## 7. Amendment v2 (before any search): Gemini protocol review

The review is gemini-review, high, conversation 4c6154e4-43cd-4d58-8777-7d0ffe3c973e. All 10 findings were accepted; this section overrides §1–§6 where they differ.

- **A1, scope beyond robotics.**
  - The non-trajectory exception now covers Q1, Q2, Q3 and Q8, for any work on low-NFE dispersion or diversity loss, ODE/SDE stiffness near t = 0, solver stability, or dispersion and calibration metrics.
  - **Required communities,** each searched and screened before any "not found":
    - robotics;
    - RL and control (L4DC, CDC);
    - human motion generation (CVPR, ICCV, ECCV, SIGGRAPH/TOG);
    - autonomous driving and motion forecasting;
    - weather, climate and time series (JAMES, GMD, QJRMS, TMLR);
    - molecular dynamics (JCTC);
    - diffusion solvers and theory.
- **A2, symptom vocabulary.** Q2 adds: spread-skill, ensemble spread, under-dispersive, variance collapse, loss of stochasticity, mode averaging, high-frequency or power spectrum, blurriness, jitter or chattering (the overshoot side), and recall or diversity of DDIM, consistency and distilled models at few steps.
- **A3, solver vocabulary.** Q1 adds: DPM-Solver(++), DEIS, UniPC, gDDIM, EDM / Heun / stochastic churn, exponential integrators, stiff diffusion ODEs, zero terminal SNR, clip_sample / variance clipping, DDIM η.
- **A4, covariance vocabulary.** Q4 replaces "reverse covariance" with: posterior, denoising or transition covariance; full or non-diagonal; Cholesky; precision matrix; Kronecker; low-rank; score Jacobian, Hessian or second-order Tweedie; autoregressive, Kalman or state-space kernels; normalizing-flow or Schrödinger-bridge reverse kernels. It chases OCM's (2406.10808) citation of Zhang et al. (2024b), "full analytic covariance".
- **A5, basis-space trajectories.** Q5 adds diffusion in B-spline, DCT, Fourier, wavelet, DMP, ProMP or movement-primitive bases (a diagonal covariance there is a structured temporal covariance in trajectory space).
- **A6, low-NFE policy families.** Q3 adds: flow-matching policies (π0/RDT-style, Flow Policy, AdaFlow, ActionFlow, Streaming Flow Policy), ManiCM, OneDP, Consistency Trajectory Models, MeanFlow, score-distillation policies, warm-started or streaming few-step methods (Streaming Diffusion Policy, Real-Time Action Chunking, Bidirectional Decoding) and latent or tokenised action models (all names to verify). Sub-questions:
  - (i) Do they keep multi-modal and within-mode dispersion and action calibration?
  - (ii) Which NFE and control rate do they reach?
- **A7, benchmarks.** Q7 adds Robomimic (mh vs ph), Push-T and Block-Push, MimicGen, ManiSkill, FurnitureBench, RoboCasa / ALOHA and SimplerEnv, with driving (nuScenes, Waymo, Argoverse 2) and human motion (HumanML3D, BABEL) as fallbacks.
  - **Mandatory fields per benchmark:** object-state trajectories recorded; discrete skill, subgoal, gripper or contact labels; demonstration source (teleoperation or scripted) and within-plan variability; action space and control rate; simulator and licence.
- **A8, re-extraction.** The previously verified core papers get the Q1–Q8 fields: HDP 2509.21983 (tasks, sampler, NFE, metrics), Structured-Diffuser, Biloš et al., PaCoDi, OCM, Bao et al. 2206.07309, DDGAN, GMS, GMFlow. Zhang et al. (2024b) must be verified from the primary text.
- **A9, mechanisms.** New extraction fields: prediction type ($x_0, \varepsilon, v$ or flow velocity), loss weighting (min-SNR, EDM), execution horizon ($T_{\text{exec}}$ against $T_p$) and temporal ensembling. Q5/Q6 add temporal ensembling, receding horizon, chunk consistency and mode switching.
- **A10, metrics.** Q8 adds: variogram score, energy score, CRPS; spread-skill ratio, PIT or rank histograms; power spectral density; PRDC, Vendi score, APD, minADE_k / minFDE_k; jerk.
- **A11, ablations and snowballing.** Add queries aimed at step-count ablations (denoising steps, NFE, ablation or trade-off, in diffusion policy, planner or motion diffusion papers).
  - **Backward and forward snowballing** (Semantic Scholar) from these seed hubs: Diffusion Policy, Diffuser, Consistency Policy, HDP, Analytic-DPM, Bao et al. 2206.07309, OCM, Zhang et al. 2024b, Karras EDM.
  - **The stop rule** for Q2, Q4 and Q8 cannot fire before every required community has been searched.
- **A12, audit and code.**
  - Years 2020–2026, except Q4, Q5 and Q8, which include foundational earlier work (Gaussian processes, Vecchia, Kalman, ProMPs, DMPs, B-splines, proper scoring rules).
  - **Code fields for Q1, Q3 and Q7 baselines:** repo URL, commit or tag, scheduler class, default NFE, prediction type, variance type, clip_sample, η, and differences between paper and code.
  - **A PRISMA-style query log** (query, source, date, hits, screened, disposition) in the review.

## 8. Amendment v3 (user, 2026-11-29): generality beyond robotics

The user asked that the problem statement generalise beyond robotics while still supporting robotics. Added:

- **Q9, which other domains share the problem's structure, and what are their models, benchmarks and baselines?** The structure is:
  - (a) continuous tokens whose meaningful variability lives in small, correlated increments or fine detail (trajectories, time series, geometric coordinates);
  - (b) discrete tokens that are generated jointly and read the continuous ones, or are read by them;
  - (c) diffusion or flow generation at few steps.

  **Candidate domains** (to verify; find others): human motion with action labels; driving (manoeuvres with trajectories); molecules and proteins (atom or residue types with coordinates); vector graphics, CAD and sketches (command types with coordinates); layouts; time series with regimes or events; music (note events with timing and dynamics); mixed tabular data.

  For each: whether the three ingredients are present, the hybrid diffusion/flow models used and their samplers and step counts, any reported dispersion or consistency problem, and public benchmarks with official baselines.
- **The synthesis must also say** which parts of the problem statement are domain-general, which are robotics-specific, and which second, non-robotics domain would best test generality in Phase 3 next to the robotics testbed.

## 9. Amendment v4 (user, 2026-11-29): backups, coverage check, re-verification, Gemini consensus

1. **Backups.** When a research strand finishes, its notes file is copied read-only to `research_notes/<title>/_snapshots/<strand>__<timestamp>.md`, and its returned summary is saved next to it. No later step edits the snapshots.
2. **Coverage check.** After the synthesis is written, every core paper and finding in the notes is listed and matched against the synthesis, as a table: item, strand, in the synthesis (yes/no), reason if excluded. Dropped items are restored or excluded with a reason.
3. **Re-verification.** Every claim that a conclusion of the synthesis rests on, and every item restored by the coverage check, is re-checked against its primary source by a fresh verifier: the quote is re-found and the venue and ID confirmed. Failures are corrected or removed.
4. **Gemini consensus.** The synthesis and the revised, generalised problem statement go through Gemini debate rounds (xhigh) until agreement, or until 4 rounds are used. Only then is the result reported to the user, with any remaining disagreement and both positions.

> End of the document.
