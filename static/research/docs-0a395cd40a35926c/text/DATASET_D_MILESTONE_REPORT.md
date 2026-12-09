> Plain text version of "Dataset D Milestone Report: Alternating Trajectories and Binary Decisions", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_MILESTONE_REPORT.html)

# Dataset D Milestone Report: Alternating Trajectories and Binary Decisions

**Status: CLOSED 2026-11-23 after the oracle phase** (research log `WRAPUP-20261123-D`). No model was trained. D is closed because its formulation does not match the research question the user intended. The intended question needs chosen actions from a vocabulary of more than two, whose motion anticipates future actions. D has binary outcomes generated strictly forward in time. The intended question moves to a new dataset (draft spec [`DATASET_E_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md)). D's data, code, results and log entries stay as they are and are archived.

Every number below comes from committed code and a stored result file:
- `outputs/dataset_d/e0/gate_gate_H2_L16_tau0.25_kf1_rc0.5_R1_task.json` (gate);
- `outputs/dataset_d/e0/oracle_verdicts.json`, written by `python -m scripts.dataset_d_oracle_verdicts` from the stored E1a, E2a and E3a records, floors and E0-S closed form.

Full verdicts are in `EXP-20261123-D-ORACLE` and the literature in `LIT-20261123-D-GAP`.

## 1. What D is

Each row is a 2D gripper trajectory of H + 1 motion blocks of 16 steps. A binary decision (success or failure) follows every block except the last. The core setting has H = 2.
- **Motion** in a block is a damped spring toward the block's target, with Gaussian force noise.
- **The decision** is drawn from the end of the block: P(success) = Φ((progress along the approach axis − threshold) / τ).
- **The decision changes the next block** through its target (deposit after a successful grasp, retry after a failure), its mass (1.6 when holding) and a recoil kick after a failure.

Given the decisions, the trajectory is exactly Gaussian. The joint law is that Gaussian times one probit factor per decision, so every oracle is exact. Settings: τ ∈ {0.05, 0.1, 0.25, 0.5}, H ∈ {2, 4, 8}, a null setting with no feedback, and H = 4 at τ = 0.05. Data, splits and audit: [`DATASET_D_DATA_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_DATA_REPORT.md).

## 2. What was done

| Step | Result |
|:--|:--|
| Oracles | Per-token Gaussian posterior with exact probit tilt (closed form for up to 2 free decisions, RQMC beyond); ladder rungs B0 (posterior mean), B1, B2, B2c, B2c-f, B3 (exact sampler); four exactness tests |
| Samplers | joint, block-AR, causal pyramid, decisions-first; context arms A0–A9 |
| Metrics | per-row consistency (L), whole-dataset fidelity (G), interface diagnostics (I); floors from 200 × 5,000-row law draws per setting |
| Gate G0-D | **Pass.** B3 through every sampler × N ∈ {1 … 64} × 3 seeds. 3.0% of 1,512 per-seed tests above q95 (limit 10%); largest 3-seed deviation 1.08 × q95, below the calibrated c = 1.30 (200 null trials; calibrated false-fail rate 0.05) |
| Oracle experiments | E1a ladder (3 settings × 504 cells), E2a matched-NFE order map (5 settings), E3a context arms (5 settings, 168–870 cells each). All grids complete; about 21 cluster CPU-hours |

Here N is the number of denoising steps, H the number of decisions.

## 3. Results

1. **The mean-only step makes motion too concentrated, and this dominates at H = 2.**
   - B0's variance ratio of the decision statistic matches the closed form in all 12 two-decision cells (core 0.384 / 0.567 / 0.724 / 0.823 at N = 4 / 8 / 16 / 32, predicted 0.384 / 0.567 / 0.718 / 0.834).
   - At N = 4–16, 92–98% of B0 rows are above the law's 99.9% log-density quantile; the law has 0.1% there. The mean log-density is 204–213 against 167.3.
   - Exact branch weights do not fix this: B2 behaves like B0. Adding within-branch covariance does: B2c matches B3 at τ ≥ 0.25.
2. **Branch blending was not the main failure (H1 fails).**
   - B0 has *fewer* out-of-support rows than the law (0–0.0002 against 0.001).
   - Excess out-of-support appears only at N ≤ 2 in joint and causal (core joint N = 2: 0.0046; τ = 0.05 joint N = 1: 0.52), and in the deliberately wrong rungs B1 and B2c-f at N ≤ 4.
   - Binary outcomes produce two futures too similar, and resolved too early, for blending to show at realistic N.
3. **Under-dispersed motion miscalibrates the decisions that read it, as derived.**
   - Decision calibration error given the earlier past, above the floor mean, at N = 4: 0.047 at τ = 0.05 (predicted 0.063) and 0.040 at τ = 0.1 (predicted 0.055).
   - The order τ = 0.05 > 0.1 > 0.25 holds at N = 4, 8 and 16.
4. **Context noise trades consistency for calibration.**
   - In block-AR with B0 history, reporting the generated block as noisy (A1, rule level A7, re-noising A2) lowers the calibration error (core N = 4: 0.033 → 0.023 / 0.024 / 0.020) and raises the per-row consistency error (0.014 → 0.041 / 0.032 / 0.040).
   - With exact history, no level helps, and every level ≥ 0.05 raises the per-row error at τ ≤ 0.1.
   - At N = 4 the best A1 level was the top of the grid (0.2), so the optimum lies above it.
5. **Causal decisions barely react to the context level** (core B0 N = 4: 0.0620 → 0.0612 over levels 0 → 0.2, against 0.0329 → 0.0234 for block-AR).
   - In the pyramid, a decision runs on the next block's schedule and sees that block partly denoised. The context derivation covers block-AR only.
   - This explanation is unconfirmed: the check designed for it (E3c) was not run.
6. **At matched NFE, joint gives the lowest calibration error** at every budget ≤ 32 in all settings.
   - Decisions-first with fewer steps than decisions breaks the sequence distribution (H = 4, N = 2: sequence TV 0.18 against q95 0.027).

**Pre-registered predictions** (`PLAN-20261122-D-ORACLE`):
- held: P-b's variance law, P-c's size and order, P-d's placement for core, the E1a over-concentration, B2c ≈ B3 at τ ≥ 0.25, the per-event readout, decisions-first factorisation, no H = 8 drift;
- failed: H1, A9, B2c-f beyond N = 4, the τ ordering of blending, and the E2a claim that block-AR or decisions-first wins at high NFE;
- held partly: P-a (block-AR yes, causal no) and the level-matching part of P-b (only where the effect is resolvable, N ≤ 8).

## 4. What we infer

- **Where D's evidence holds.** For a hybrid model in which discrete tokens read continuous context, the continuous variance error is the primary failure. It reaches the discrete tokens as miscalibration with a predictable size. Context noise repairs population calibration only at the cost of per-row consistency. Only a covariance-correct step gets both, at least in this setting. This matches A–C: the mean step is the dominant few-step error.
- **What D could not test.** Coupling between discrete choices and continuous motion. Its tokens are outcomes of motion (motion → decision), with two similar futures and no anticipation. The motion never depends on a future token in the generating process, so a left-to-right sampler is exact and blending has little room.
- **Literature** (`LIT-20261123-D-GAP`, source-checked, provisional):
  - context-noise levels are chosen by hand in every work checked (Cascaded Diffusion, Imagen, GameNGen, Diffusion Forcing, History-Guided Video Diffusion);
  - hybrid models choose the relative discrete/continuous schedule by hand and report inconsistency (MiDi, Multiflow, JointDiff, Hybrid Diffusion Planner);
  - no work found maps step count × relative schedule, or separates continuous under-dispersion from cross-modal blending.
  - D's results bear on the first gap. The new dataset is designed for the second.

## 5. Carried forward to the new dataset

- **Infrastructure to generalise:** Gaussian posterior and tilt oracles, the oracle ladder, the four exactness tests, floors at matched n, the null-calibrated gate, matched-NFE accounting, the cluster scripts and the verdict script pattern.
- **Process:** predictions logged before data; one-sided readouts for each failure mode (too concentrated vs out of support), so one cannot mask the other as in H1; a resolvability clause on every level-matching prediction; context grids that reach at least 0.3.
- **Hypotheses to retest where they can be decisive:**
  - variance → miscalibration (now also with action amounts);
  - blending as a function of N and of the relative schedule γ of discrete vs continuous tokens;
  - whether the samplers that cannot see future actions (block-AR in time order) blend even with exact per-step oracles.

## 6. Not done

- No learned model (E0-D onward).
- The draft `PLAN-20261123-D-TRACKS` (E3c, E3d, E4a, E4b) was withdrawn before any code or run.
- Contingent settings (σ_f = 0.025) and the H = 8 floors at 1,000 rows were not generated.

> End of the document.
