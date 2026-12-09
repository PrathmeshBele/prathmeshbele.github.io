> Plain text version of "Prompt: implement the Dataset D infrastructure (Phase 0, local steps)", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_IMPLEMENTATION_PROMPT.html)

# Prompt: implement the Dataset D infrastructure (Phase 0, local steps)

You are a coding agent starting fresh on an existing research repository. Your job is to build the infrastructure for Dataset D: exact oracles, metrics, floors, samplers and the interface-sensitivity analysis. All of it must be tested, run locally, and stop at the point where cluster time is needed. The plan, its rules and its predictions already exist. Implement them faithfully. Do not redesign them.

## 1. Context in five sentences

The repository is an auditable benchmark for diagnosing failures of hybrid discrete–continuous diffusion models. Datasets A, B and C are finished and archived. Dataset D is a 2D pick-and-place benchmark: blocks of continuous motion alternate with binary grasp/place decisions, and every probability is known exactly. Its generator, splits, audit and figures are done. Nothing else is: no oracle, sampler, metric or model code exists yet. You implement steps 0–3 and 5 of the execution plan in `docs/DATASET_D_SPEC.md` §11, plus a local smoke run of the gate, the cluster scripts for the remaining Phase 0 steps, and a draft of the oracle predictions for the user to review.

## 2. Read first, in this order

Root: `ToyExpt/hybrid_diffusion_research/`. All paths are relative to it.

1. `AGENTS.md`: mandatory rules (scientific integrity, PyTorch-first, immutability of A–C, required tests, deliverables).
2. `docs/DATASET_D_SPEC.md`: §9 (binding rules DD1–DD12), §9.7 (amendments), §10 (the exact generator law), **§11 (the execution plan; your scope is steps 0–3 and 5)**.
3. `docs/DATASET_D_PLAN.md`, all of it, especially:
   - §2.3: the two channels;
   - §3.1: the training regimes your samplers must stay within;
   - §4: samplers and NFE;
   - §5: oracles, readout, ladder, gate checks;
   - §6: metric groups L, G and I, with definitions;
   - §7.2: experiment designs, context arms A0–A9, E2d remasking;
   - §8.2: the context-level derivation.
4. `docs/DATASET_D_DATA_REPORT.md`: what the data look like.
5. `RESEARCH_LOG.md`: every entry whose ID contains `-D-` (search for it). Note the log format.
6. Code you build on:
   - `datasets/dataset_d.py`: `sample`, `trajectory_moments`, `decision_z`, `decision_log_likelihood`, `gaussian_log_density`, `joint_log_density`, `decision_posterior`, `marginal_decision_probs`, `sequence_index`, `load_split`;
   - `configs/dataset_d_config.py`;
   - `processes/continuous_noise.py`: α = cos(πt/2), σ = sin(πt/2), ancestral `reverse_step` with the q-posterior variance;
   - `processes/discrete_noise.py`;
   - `tests/test_dataset_d.py`.
7. Patterns from Dataset C to copy (read, do not modify):
   - `samplers/graph_samplers.py` and `samplers/graph_bank_oracle.py`: sampler and oracle interfaces;
   - `evaluation/graph_metrics.py`: floors;
   - `processes/time_mixture_c.py`: regime declaration;
   - `scripts/run_dataset_c_oracle_sweep.py`;
   - `scripts/soc_push_dataset_c.sh`, `scripts/soc_pull_dataset_c.sh`, `scripts/submit_c_eval.sh`;
   - `docs/NUS_SOC_CLUSTER_GUIDE.md`.
8. Optional navigation aid: `graphify-out/GRAPH_REPORT.md`.

## 3. Ground rules

- **Archived work is immutable.** Do not modify, refactor or delete any Dataset A, B or C file: code, data, tests, figures, outputs or reports. Shared core modules (`processes/`, `models/ema.py`, `models/checkpoint.py`) may only be *extended*, backward-compatibly, with new tests. The full test suite must keep passing.
- **Do not change the D generator law, `data/dataset_D/v2/` splits for existing settings, or the plan's predictions and thresholds.** You may add new setting folders. If you believe the plan is wrong or ambiguous, stop and write the issue and a proposed amendment in your report. Never silently deviate. If a choice is not specified, pick the simplest option that satisfies the plan and record it in the log entry.
- **Scientific integrity** (AGENTS.md):
  - never fabricate numbers;
  - never hardcode results in evaluation code;
  - every reported number comes from committed code and a stored result file (DD11);
  - tuning touches only the holdout split (DD10);
  - failed or surprising results are logged, not dropped.
- **No cluster jobs and no model training.** The user submits cluster jobs, because SSH needs their password. You prepare the scripts. Do not write model or training code (plan step 8) unless the user asks.
- **Tests before results.** If a test fails, fix the implementation before interpreting anything.

## 4. Environment

- **Python:** `~/miniconda3/envs/gnn_course_project/bin/python` (it has torch and numpy 2). `conda run` is broken by a plugin error, so call the interpreter directly.
- **Tests:** `~/miniconda3/envs/gnn_course_project/bin/python -m pytest -q`. Baseline on 2026-11-22: **198 passed** in about 2 minutes. Re-run it first and report the count.
- **Scripts run as modules from the repo root** (`python -m scripts.<name>`), so no `sys.path` edits.
- **Local hardware is CPU/MPS.** Run long local jobs as one process with 2 CPU threads at `nice 10`. On MPS, call `torch.mps.empty_cache()` between large batches; oracle runs leak memory otherwise.
- **The repository is not under git.** Keep a list of every file you create or change.

## 5. Code standards

- **Google Python Style Guide** (copy at `<workspace>/PyStyle.html`):
  - 80-column lines and 4-space indent;
  - Google docstrings with Args, Returns and Raises;
  - `import module`, not `from module import Name` (typing and collections.abc excepted); one import per line;
  - no `assert` for validation outside tests;
  - `main()` plus a `__main__` guard;
  - no semicolons and no backslash continuations.
  Check with pyink (`--pyink-indentation 4 --line-length 80`), pylint and ruff in a scratch virtual environment; they are not installed in the conda env. No docstrings needed on pytest test functions.
- **PyTorch-first.** All math is in `torch.Tensor`. NumPy only for `np.savez_compressed` and plotting.
- **Document conventions.** State the tensor shape, dtype, noise-time convention (t ∈ [0, 1], t = 0 clean, t = 1 uninformative) and RNG handling in every public function. Use explicit `torch.Generator` seeds, with separate streams for data, evaluation and sampling.
- **Precision.** Oracle linear algebra in float64. Covariances Σ_d are ill-conditioned because positions integrate noise: use Cholesky with a documented jitter, and test that the jitter does not move results beyond tolerance. Score probit tails with log Φ(±Z) from float64 Z, never from float32 P.
- **Units.** The model works in per-axis standardised units (mean and SD in each setting's `metadata.json`). The decision rule and the law are in data units. Every oracle and metric function must state which units it takes, and the samplers must convert at one place only. Test the round trip.

## 6. Your tasks (spec §11 steps 0–3 and 5, plus preparation)

Each task lists its acceptance criteria. Proposed file names come from plan §10. Keep them unless you have a reason; if you change one, record why.

**Step 0: housekeeping.**
- Add the settings `tau0.05`, `tau0.1` and `tau0.5` to `SETTINGS` in `scripts/generate_dataset_d_splits.py`. Prepare, but do not generate, `sigf0.025` (σ_f = 0.025). Changing σ_f may need a config field; add it only if it does not change the default law, and test that the default tag and data stay bitwise identical.
- Generate the small splits (val, test) for the new τ settings. Re-run `scripts/audit_dataset_d_generator.py` for them.
- *Accept:* audit JSON per new setting; full suite passes; existing v2 splits unchanged (compare checksums before and after).

**Step 1: exact oracles.** File `samplers/oracle_samplers_d.py`, implementing plan §5:
- **Per-token noise posterior.** For each decision sequence $d$ consistent with the unmasked decisions: the Gaussian prior $\mathcal{N}(\mu_d, \Sigma_d)$ times a Gaussian observation in which each block (and each decision token) has its own noise level. This gives the posterior $\mathcal{N}(m_d, S_d)$ and the evidence $Z_d$. Blocks at $t = 1$ carry no information.
- **Probit tilt** $\prod_h \Phi(\pm(a_h \cdot x_0 - c_h)/\tau)$. Its normaliser is a low-dimensional normal probability: closed form or 2D quadrature for $H \le 2$, Monte Carlo with a reported error for $H = 4$ and $8$.
- **Mean oracle:** mixture weights $w_d$, tilted means (plan §5.1 formula), and per-token marginal probabilities for masked decisions.
- **Sampling oracle:** draw $d \propto w_d$, then $x_0$ by rejection from $\mathcal{N}(m_d, S_d)$ with acceptance probability $\prod \Phi$. Report acceptance rates. If acceptance becomes impractically low in some regime, stop and report it rather than switching to an approximation.
- **Closed-form noisy-context readout:** $P(D_h = 1 \mid \text{noisy past}) = \Phi((m_s - c)/\sqrt{\tau^2 + v_s})$ without earlier decision factors, and as a ratio of normal probabilities with them (plan §5.2).
- **Ladder rungs B0, B1, B2, B2c, B2c-f, B3,** exactly as defined in plan §5.3, including the discrete-update rule of each rung.
- *Accept:* the four exactness tests of plan §5.5 pass as unit tests:
  1. under $\operatorname{do}(d)$, B1 reproduces $\mathcal{N}(\mu_d, \Sigma_d)$ at every $N$, including $N = 1$;
  2. under $\operatorname{do}(d)$, B0 matches the closed-form covariance recursion of the mean step. Scalar reference: a unit Gaussian under this schedule keeps 0.250 / 0.436 / 0.774 / 0.872 / 0.931 of its variance at $N = 2 / 4 / 16 / 32 / 64$, and 1.000 when the covariance term is added;
  3. the readout matches Monte Carlo over the posterior;
  4. the per-token posterior equals the single-t posterior when all levels are equal.
  Also required: tests of shapes, dtypes, seed reproducibility and posterior normalisation, and that the sampling oracle's decision frequencies match `marginal_decision_probs`.

**Step 2: metrics and floors.** File `evaluation/trajectory_metrics_d.py`, implementing plan §6:
- group L (L1–L3), group G (G1–G7), group I (I1–I3), horizon drift by event index, and an NFE/wall-clock record;
- G1 is the decision calibration given the generated past *before* the block, with equal-count bins;
- G3 reports the mean and the two tails against the reference quantiles;
- the floor computation: 200 independent 5,000-row draws per setting at matched n, storing q95 and q99 per metric.
- *Accept:* tests show each metric separates reference samples from:
  - mean-collapsed motion (G3 too typical);
  - branch-blended motion (G4, G3 out-of-support);
  - shuffled decisions (L1, L2);
  - over-dispersed motion (I1 > 1);
  - under-dispersed motion (I1 < 1).
  Floors run end to end locally on a reduced draw count (for example 20 × 1,000) to prove the code. The full floors go to the cluster script.

**Step 3: samplers.** File `samplers/sequence_samplers_d.py`, implementing plan §4 and §7.2:
- joint parallel; block-AR (decision step in **one call**); causal pyramid; decisions-first cascade;
- context arms A0–A9 (A5 needs a separately trained model; leave the hook only);
- the mixed-source sampler (history blocks from one denoiser, downstream steps from another);
- final projection at t_proj; E2d decision remasking (ReMDM-style, probability as a parameter);
- an NFE counter on every denoiser call.
- The denoiser interface must accept the oracles now and a network later, given per-token noise times. Every query a sampler makes must fall in a regime of plan §3.1: write a test that checks this.
- *Accept:* smoke tests with both oracles at small N for every sampler; NFE counts equal plan §4 (block-AR = (H + 1)N + H).

**Gate smoke run (local, reduced).** Run the sampling oracle through every sampler at N ∈ {1, 4, 16} with 1 evaluation seed and about 1,000 rows. Compare against reduced floors.
- *Accept:* no gross failure. This is a code check only, **not** the gate. The real gate G0-D (spec §11 step 4) runs on the cluster.

**Step 5: interface sensitivity (E0-S).** File `scripts/dataset_d_interface_sensitivity.py`, implementing plan §7.2, E0-S:
- exact gains of the next decision's probit argument and of the next block's conditional mean path with respect to small errors in the last position, the last two positions and the whole block, under the full law;
- DR_s and DR_v of the mean oracle at N = 4, 8, 16 and 32;
- the rule levels v_ctx* = (1 − DR_s) v̄_s converted to t_ctx, per τ setting.
- Outputs go to `outputs/dataset_d/e0s/` (JSON plus a short text table).
- *Accept:* the motion-equation gains reproduce plan §2.3 (about 2.2δ unladen and 2.3δ laden for a final-position error, about 1.0δ for a shared error) before feedback is added. Report whether the rule levels fit inside [0.005, 0.2]. If they do not, say so; do not change the plan.

**Cluster preparation (do not submit).**
- `scripts/soc_push_dataset_d.sh` and `scripts/soc_pull_dataset_d.sh`, modelled on C's. Those use an explicit file list: include every new file.
- `scripts/submit_d_e0.sh`: a Slurm array for (a) large reference and holdout splits for every setting (`--large`), (b) full floors, (c) gate G0-D: all samplers × N ∈ {1, 2, 4, 8, 16, 32, 64} × 3 evaluation seeds, with the pass rule of plan §5.5, (d) E1a, E2a and E3a with the grids of plan §7.2.
- Estimate each task's runtime from local timings and give a total in GPU- or CPU-hours.
- Warn the user that pushing changed code while a pending job still uses old launch commands breaks that job.

**Draft pre-registration (do not finalise).** Draft a log entry `PLAN-<date>-D-ORACLE` marked **DRAFT, awaiting user review**. Fill in predictions P-a to P-d (plan §8.2) and the E1a, E2a, E3a and H1 predictions, with numbers taken from your E0-S outputs. It must exist before any oracle experiment is run (DD9).

## 7. Stopping point and report

Stop after the tasks above. Do not run anything on the cluster and do not start model code. Then:

1. Append a research log entry `IMPL-<date>-D-INFRA`: what was built, the choices made where the plan was silent, test counts, local timings, the E0-S table, issues found, and proposed plan amendments if any.
2. Update the D status line in `AGENTS.md`, keeping its style.
3. Report to the user with the AGENTS.md deliverables:
   - (a) implementation summary;
   - (b) exact commands to reproduce;
   - (c) tests run and results (the full-suite count);
   - (d) limitations and known issues;
   - (e) every file created or changed;
   - (f) compute used locally and the estimated cluster budget for `submit_d_e0.sh`.
   End with the exact push / submit / pull commands for the user to run, and the decisions you need from them. At minimum: approve the E0-D budget, and review the draft `PLAN-…-D-ORACLE` entry.

Write documents in plain, simple language. Never present a smoke run, a reduced floor or a draft prediction as a result.

> End of the document.
