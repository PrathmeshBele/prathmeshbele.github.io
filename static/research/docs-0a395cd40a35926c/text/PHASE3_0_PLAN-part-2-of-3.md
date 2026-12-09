> Plain text version of "Phase 3.0 plan: environment, replay audit, GO 0 spectral precheck, second-domain audit", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_0_PLAN.html)

### 5.1 What is computed

For each arm, the precheck asks how much of the data's within-mode increment variance an exact
posterior-mean sampler keeps.

1. **Target law.** A policy samples an action chunk x (the predicted horizon, T_p steps ×
   action dimensions) given its conditioning o (the last T_o observations). Within a phase the
   law is approximated as Gaussian, x | o, phase ≈ N(m(o, phase), Σ_phase): one covariance per
   phase (checked in §5.5).
2. **Model units.** Σ is expressed in each parameterisation's normalised units, since retention
   depends on λ relative to the noise levels. Normalisers are fitted per action dimension and
   shared across horizon steps (DP's convention), each parameterisation on its own coordinates:
   - **DP's normaliser:** for abs, as coded at `5ba07ac` (expected: positions range-normalised
     to [−1, 1], rot6d and gripper identity); for native-delta, as coded there (expected: range
     normalisation of all 7 dimensions); for chunk-delta and step-incr, range normalisation to
     [−1, 1] of every coordinate (our choice, following DP's delta-action convention).
   - **z-score:** per-dimension mean 0, standard deviation 1.
3. **Closed form.** Under an exact posterior mean every step is linear in the current state, so
   along each eigen-direction of Σ = U diag(λ) Uᵀ the output is tracked exactly: stochastic
   steps (DDPM) by the variance recursion v ← c₁² v + c₂; deterministic one-step methods (DDIM,
   Euler, Heun) by an amplitude recursion M ← c M, giving v = M²; the two-step multistep solver
   (DPM-Solver++(2M)) by a two-term amplitude recursion (M_i, M_{i−1}) → M_{i+1}. Each arm also
   fixes the start: N(0, I) for VP and flow, N(0, σ_max² I) for VE. Output covariance
   S_N = U diag(g_N(λ)) Uᵀ.
4. **Scoring on increments.** R_N = tr(L S_N Lᵀ) / tr(L Σ Lᵀ), with L the map from the model's
   chunk to differences of the executed trajectory (§5.4). Never the full-vector trace.

**Parameterisations** (what the model generates):

| Name | Coordinates | Role |
|:--|:--|:--|
| **abs** | absolute end-effector targets: position 3, rot6d 6, gripper 1 (DP's conversion) | deployed action space (verdict) |
| **native-delta** | Robomimic's own 7-D actions: Δ position, Δ axis-angle relative to the achieved pose, gripper (DP's "velocity" setting) | deployed action space (verdict) |
| **chunk-delta** | positions relative to the achieved end-effector pose from the last observation; rotations as the axis-angle of R_anchorᵀ R_k (Feng et al.'s chunk-wise deltas, still integrated) | GO 3 competitor (gate) |
| **step-incr** | consecutive differences of the absolute targets, the first relative to the achieved pose; rotations as the axis-angle of R_{k−1}ᵀ R_k | GO 3 competitor (gate) |

For positions, abs and chunk-delta have the same *true* conditional covariance (the anchor is a
function of o), so in the true law they differ only through the normaliser's scale. Rotations
differ more (rot6d against axis-angle; a nonlinear map), and the *estimates* differ too, which
is why §5.2 transports neighbours to the query's anchor.

Native-delta's actions are relative to the achieved pose, not to the previous command, so its
map to the executed trajectory assumes good tracking: executed position increment ≈ s ⊙ a_pos,
with s the controller's output scale read from the dataset's environment arguments. The
gripper is constant inside single-phase chunks, so its coordinates have zero within-phase
variance and are left out of Σ; under the Gaussian model this changes no other direction.

### 5.2 Estimating Σ: residual covariance given o and the phase

**Chunks.** Every start index of every demo whose full horizon lies inside the episode (before
success). Padded chunks (DP's sampler repeats edge actions) are excluded, because padding
creates artificial zero increments. Horizon, T_o and the executed prefix come from DP's
Robomimic low-dim config at `5ba07ac` (expected T_p = 16, T_o = 2, T_a = 8). The same
horizon is used for HDP's arm; if 3.1 gives HDP a different horizon on Robomimic, GO 0 is
recomputed for it then.

**Strata (the "phase").** Only **single-phase chunks** (constant phase label over the horizon)
enter, with one Σ per phase. Chunks that cross a boundary carry switch-time variance; they are
reported separately and never enter a verdict. Phases with fewer than 50 single-phase chunks,
or with chunks from fewer than 50 distinct demos, in a set are report-only. If the replay audit fails (§4.2), "single-phase" means
gripper-constant.

**Conditional mean by nearest neighbours across demos.**
- Features: the policy's conditioning (the T_o stacked low-dim observations, as in DP's
  config), z-scored per feature over the data set; Euclidean distance.
- **One neighbour per demo:** for a query chunk, each other demo contributes its nearest
  same-phase chunk, and the k nearest of these are used. Demos are the independent units, so
  neighbours are independent and the small-sample correction holds. Neighbours never come from
  the query's own demo, so the cross-validation below is leave-one-demo-out by construction.
- **Transport to the query's anchor** (abs, chunk-delta, step-incr): before differencing, each
  neighbour's absolute-target chunk is moved to the query's achieved pose (positions shifted by the
  anchor difference; rotations left-multiplied by R_anchor,query R_anchor,neighbourᵀ). This removes
  the first-order mismatch between a query and neighbours at slightly different end-effector poses,
  which otherwise inflates the abs residuals but not the chunk-delta ones. These three
  parameterisations are then computed from the transported chunk (transport leaves chunk-delta and
  step-incr unchanged and changes only abs).
- **native-delta is not transported:** its residuals use the raw 7-D HDF5 actions, which are already
  relative to each step's achieved pose. 3.0a records the controller's frame for these deltas (world
  or end-effector); if it is the end-effector frame, neighbour deltas are rotated into the query's
  end-effector frame before differencing.
- k is chosen per (task, data set, parameterisation, normalisation), pooled over phases, from
  k ∈ {2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64}, minimising the mean squared error of predicting
  the chunk (model units, whole chunk).
- Residual r = x − mean of the k transported neighbours, and Σ̂ = Cov(r) · k / (k + 1), the
  correction for the noise of a k-sample mean.

**Second estimator (robustness): locally linear regression** on the nearest demos (one neighbour
per demo, transported as above), with its own cross-validated pair: k ∈ {16, 24, 32, 48, 64, 96,
128} and ridge penalty ∈ {0.01, 0.1, 1, 10, 100} (features z-scored).
The intercept is unpenalised and features and targets are centred on the neighbourhood, so the
prediction weights w_ij sum to 1; one scalar ridge penalty is shared across all output
coordinates, so the weights are shared too. Each residual is divided by √(1 + Σ_j w_ij²), which
makes it an unbiased draw of Σ when neighbours are independent.

**No bias direction is assumed.** Mean misfit inflates Σ̂; finite samples spread its eigenvalues
(small ones biased down, large ones up). Retention is not monotone in λ at few steps on DP's
leading grid (Appendix A), so neither bias has a known sign on R. Both are handled by gate
G0-EST at matched sample size, by the estimator sensitivity set, and by the finite-sample bias
check in §5.5.

### 5.3 Samplers, grids and call counts

N counts **network calls (NFE)**. Two kinds of arm:
- **Deployed arms** get a verdict, read only at their **verdict call counts**: the deployed counts
  for samplers that are deployed at ≤ 16 calls (DP's real-robot DDIM, flow VLAs), and the 3.1
  baseline grid's few-call counts {4, 8, 16} for samplers shipped at 100 steps (DP's simulation
  DDPM, HDP). For the latter the question is what happens when they are run fast, which the review
  marks as untested; their N = 100 reading is the floor R_100, never a verdict N.
- **Gate arms** (better solvers and schedules, and the delta parameterisations) get no verdict.
  They are reported at every N and used for the GO 3 early warning (§5.6).

Every arm is computed at N ∈ {4, 5, 8, 10, 16, 32, 100} (where the arm allows it).

| Arm | Kind (verdict N) | Process | Grid | Step |
|:--|:--|:--|:--|:--|
| DP-DDIM-lead | deployed (8, 10, 16): DP's real-robot configs and paper | DP's VP: T = 100, `squaredcos_cap_v2` (β capped at 0.999), ε-prediction | diffusers 0.11.1 leading spacing (starts at t = 75–90 for N = 4–16, from N(0, I)), final x̂₀ at t = 0 | DDIM, η = 0 |
| DP-DDPM | run fast (4, 8, 16); shipped at 100 in simulation, which gives its floor R_100 | same | as diffusers 0.11.1 codes it for N < 100 | ancestral, `fixed_small`, exactly as 0.11.1 computes the variance when steps are skipped |
| HDP-cont | run fast (4, 8, 16); shipped at 100, which gives its floor R_100 | HDP's continuous config at `e7706b9` (per the notes: diffusers `DDPMScheduler`, T = 100, `squaredcos_cap_v2`, `fixed_small`, ε, `clip_sample`, with a configurable `num_inference_steps_cont`) | as HDP's pinned diffusers version sets it for `num_inference_steps_cont` = N. **Fallback**, fixed now: if that version cannot stride below 100 steps, HDP-cont at {4, 8, 16} uses diffusers 0.11.1's leading DDPM on HDP's own `alphas_cumprod` | ancestral, as coded (or as the fallback). If HDP's schedule and diffusers version equal DP's, HDP-cont equals DP-DDPM numerically, and the report says so |
| FM-Euler-u | deployed (4, 10): GR00T's 4 and π0's 10 | linear flow path x_t = (1 − t) x₀ + t ε | uniform | Euler |
| DP-DDIM-sm | gate | DP's VP | N distinct integer timesteps evenly from 99 to 0 | DDIM, η = 0 |
| DP-DDIM-quad | gate | DP's VP | t_k = round(99 (1 − k/N)²), duplicates moved up to the next free integer, last point 0 | DDIM, η = 0 |
| DP-Heun | gate | DP's VP as the probability-flow ODE in y = x/α against σ = √((1 − ᾱ)/ᾱ) | t = 99, then Karras ρ = 7 from σ₉₈ = 64.2 to σ₀ = 0.025 on integer timesteps (duplicates removed), ending at t = 0 | DDIM for 99 → 98; Heun between consecutive Karras points down to t = 0; then one final call returning the posterior mean x̂₀ at t = 0 (as DDIM's last step does). Calls counted as the step-by-step reference integrator makes them; the number of Karras points is the largest whose call count is ≤ N |
| DP-DPM++ | gate | DP's VP | the reference implementation's default spacing, recorded | DPM-Solver++(2M), with its final-step behaviour as coded (recorded) |
| DP-tuned | gate | DP's VP | the best of Karras ρ ∈ {1, 2, 3, 5, 7, 10} on integer timesteps 99 → 0, chosen per N to minimise the worst \|log E_N\| over all verdict cells, using a random half of the demos (the whole pipeline, residuals included, fitted inside that half), and scored on the other half | DDIM and DPM-Solver++ |
| FM-Euler-q | gate | linear flow path | quadratic, dense near t = 0 | Euler |
| CP-teacher | gate | VE (EDM), σ ∈ [0.02, 80], ρ = 7, σ_data = 0.5, start N(0, 80² I) (CP's `ctmp_square.yaml`; to verify) | Karras, final step to σ = 0 as `CTM_Scheduler` codes it | Heun as coded; calls counted as executed, the largest step count with calls ≤ N |

**Not in GO 0:** Consistency Policy's student (distilled), the autoregressive baseline (not a
diffusion sampler), the coordinate-variance probe.

**Rules for every arm:**
- The closed form reproduces **the step arithmetic of the pinned code**: spacing, start
  mismatch, integer timesteps, skipped-step variances, the final step. Gate G0-CF checks it.
- `clip_sample` is ignored in the closed form; its effect is measured once by Monte Carlo with
  clipping on a Gaussian with the real Σ̂ (report only).
- DP-lineage grids stay on the trained integer timesteps.
- The flow arms use DP's horizon and both normalisations (the flow policy for 3.1 is not chosen
  yet; GO 0 covers the sampler family).

### 5.4 What is reported per cell

A cell is (task, data set, parameterisation, normalisation, arm, N, coordinate group,
difference order, span, phase or pooled).

**The map L** = (difference operator) · (un-normalisation W⁻¹), so every group is scored in
physical units and R does not depend on the model-unit scaling:

| Parameterisation | First differences of the executed trajectory | Second differences |
|:--|:--|:--|
| abs, chunk-delta | D₁ W⁻¹ | D₂ W⁻¹ |
| step-incr | W⁻¹ (its coordinates already are the increments) | D₁ W⁻¹ |
| native-delta | diag(s) W⁻¹ (tracking approximation, §5.1) | D₁ diag(s) W⁻¹ |

D₁ and D₂ act along the horizon (consecutive predicted steps only; the step from the achieved pose
to the first target is not included). For a span with horizon indices K (the executed prefix
K = {1, …, 8} with DP's alignment, where index 0 is the model's re-prediction of the previous
action), first differences are a_k − a_{k−1} for k ∈ K (8 terms; step-incr's own coordinates at
k ∈ K are exactly these), and second differences are a_k − 2a_{k−1} + a_{k−2} for k ∈ K with k ≥ 2
(7 terms; equal to step-incr's D₁ at k ∈ K, k ≥ 2). The whole-chunk span uses K = {1, …, T_p − 1}.
- **Groups:** **position** (metres, comparable across parameterisations); **rotation** (each
  parameterisation's own coordinates: rot6d for abs, axis-angle otherwise; not comparable across
  parameterisations); gripper is excluded (§5.1).
- **Spans:** the executed prefix (DP's executed indices) and the whole chunk.
- **Pooling over phases:** R_pooled = Σ_p n_p tr(L S_N,p Lᵀ) / Σ_p n_p tr(L Σ_p Lᵀ), with n_p the
  phase's chunk count (a ratio of weighted sums). Because a coarse phase can dominate this sum and
  hide a precise one, each phase also has its own verdict cells (§5.6).

**Quantities:**
- **R_N**, the retention above.
- **E_N = R_N / R_N^marg, the excess ratio** (the verdict quantity). R_N^marg is the same arm's
  retention, at the same N and on the same cell, of a reference process with **no structure at the
  data's own scale**: temporally white, unconditioned, with each coordinate d at its marginal
  variance v_d in model units (over all steps and phases of the data set), Σ_marg = diag(v) ⊗ I_{T_p}.
  It is scored with the cell's own map L, exactly like R_N: R_N^marg = tr(L S_N^marg Lᵀ) /
  tr(L Σ_marg Lᵀ) = Σ_d ℓ_d² g_N(v_d) / Σ_d ℓ_d² v_d, where ℓ_d is coordinate d's physical-unit weight
  in L (the un-normalisation (W⁻¹)_dd, times s_d for native-delta); the same formula holds for first
  and second differences. So white noise gives E_N = 1 exactly, whatever the normaliser and however
  unequal the coordinates' ranges. E_N < 1 means the data's
  conditional increments lose more than unstructured motion at the data's own scale would: the
  fine-detail mechanism, separated from the generic few-step shrink and from the normaliser's
  overall scale. Under z-scores v_d = 1, so R_N^marg = g_N(1). (A fixed prior-scale reference,
  λ_ref = 1, would let DP's [−1, 1] normaliser alone produce "excess": white noise range-normalised
  over about 30,000 steps has v_d ≈ 0.06–0.12, and flow Euler at N = 4 keeps 0.36 of v = 0.1
  against 0.52 of v = 1. Appendix A.)
- **R_100 and the few-step factor F_N = R_N / R_100.** F_N is what GO 1's reference "the same
  model at N = 100" can see; R_N is what the "PH data" reference sees. For the DP lineage, R_100
  is also the schedule's floor (there is no N > 100).
- **The conditional spectrum:** eigenvalues of Σ̂ and of L Σ̂ Lᵀ, per phase.

### 5.5 Uncertainty and robustness

Demos are the independent units. All uncertainty comes from **half-sampling**: the whole pipeline
(normaliser fixed from the full data; marginal variances, neighbours, k, Σ̂) is refitted on random
halves of the demos, drawn without replacement, so no demo is ever duplicated and the one-neighbour-
per-demo rule and its k/(k+1) correction hold exactly. For a half of m = n/2 demos drawn without
replacement, the spread of the half-sample estimates around their mean estimates the full-sample
variance directly (the finite-population factor 1 − m/n = 1/2 cancels the halved sample size).

- **Halves:** 250 random complementary pairs (500 halves) per data set; seeds and demo-index lists
  stored. Within a half, neighbours come only from that half, and every k grid is capped at
  ⌊0.8 (n_avail − 1)⌋, with n_avail the number of distinct demos available for that phase in that
  sample. The locally linear variant keeps its full-sample (k, ridge), capped the same way.
- **Scale:** intervals are built on log R_N and log E_N (ratios are positive and skewed near 0 and 1).
  For cell-and-N j, se_j is the standard deviation of the half-sample log estimates, and
  z_{j,h} = (log θ̂_{j,h} − mean_h log θ̂_{j,h}) / se_j, centred on the half-sample mean so that the
  half-sample's own extra misfit bias does not leak into the spread.
- **Evidence for "excess loss" (UNDER): simultaneous one-sided bounds.** An arm is GO if *some* cell
  shows excess, so the false-GO rate must be controlled jointly over all of the arm's verdict cells
  and verdict N, for R_N and E_N together. Let c₉₅ be the 95% quantile over halves of the maximum of
  |z_{j,h}| over all pairs (cell-and-N j, quantity ∈ {R_N, E_N}); the upper bound of each is
  θ̂_j · exp(c₉₅ se_j).
- **Evidence for "no excess loss" (NO-EXCESS): pointwise one-sided bounds.** An arm is NO-GO only if
  *every* cell shows no excess. By the intersection–union principle, requiring each cell's own
  one-sided 95% lower bound, Ê_j · exp(−1.645 se_j), to be ≥ 0.8 already holds the false-NO-GO rate at
  5%; simultaneous bounds here would make NO-GO harder than GO. So both errors are held at 5%, each
  with the construction its claim needs.
- **Sensitivity set:** k_CV/2 (at least 2), k_CV, 2 k_CV (capped), and the locally linear estimator,
  each on the same halves. A class must hold under every member.
- **Stability guard** (finite-sample drift that the spread of the halves does not show): for each
  cell, with the half-sample centre Ẽ_j = exp(mean_h log Ê_{j,h}), the cell is UNCLEAR unless both
  (i) |Ẽ_j − Ê_j| ≤ 0.08, and (ii) the class computed from the centre with the same bounds equals the
  full-sample class. Both parts act on E_N, so the guard is the same for every N and for UNDER and
  NO-EXCESS alike: a large drift fails it on either side of 0.8, and so does a small drift across the
  line. No bias-corrected value is computed.
- **Coverage is checked, not assumed:** gate G0-EST measures the simultaneous coverage of this
  construction on replicate synthetic data sets (§5.7).
- **Report-only cells** (second differences, whole chunk, terciles, MH groups) get the same pointwise
  half-sample intervals, labelled as pointwise.
- **Homoscedasticity:** Σ̂ per tercile of progress within the phase (a chunk is assigned by its start
  step); R_N per tercile is reported. Disagreeing classes are flagged; verdicts use whole phases and
  the pooled phases, never terciles.
- **`clip_sample`:** a Monte Carlo run with clipping, on a Gaussian with each verdict cell's Σ̂, gives
  the clipped R_N. If clipping moves any verdict cell's R_N by more than 0.05 or changes its class, the
  cell is UNCLEAR.
- **MH** is analysed per quality group (100 demos each, neighbours within the group). Per-operator
  results (50 demos) are counts only.
- **Numerics:** neighbour distances and ridge solves in chunked float32 (bounded memory per query
  batch); Σ̂ accumulation, eigendecompositions and the closed-form recursions in float64.

### 5.6 Classification and verdicts (fixed now)

**Cell class** at one N (all bounds from §5.5; every member of the sensitivity set must give the same
class, and the stability guard must pass):
- **UNDER** (excess loss): the simultaneous upper bounds of both E_N and R_N are < 0.8. (R_N is
  required too, so an arm that overshoots on the reference cannot reach UNDER with R_N in the band.)
- **NO-EXCESS** (no excess loss): the pointwise lower bound of E_N is ≥ 0.8. A descriptive sub-label
  from R_N's pointwise two-sided 95% interval, which never changes a verdict: **BAND** (inside
  [0.8, 1.25]), **GLOBAL** (below 0.8: only the generic shrink), **EDGE** (straddles 0.8),
  **OVERSHOOT** (lower bound > 1.25), **HIGH-EDGE** (straddles 1.25). **SEVERE** is added to GLOBAL
  when R_N's upper bound is ≤ 0.5: a large loss that is not specific to fine detail.
- **UNCLEAR:** anything else, including a sensitivity-set disagreement, a failed stability guard or a
  `clip_sample` flag.

UNDER requires Ê_N below 0.8 by a margin and NO-EXCESS requires it above 0.8 by a margin, so the two
cannot both hold.

**Verdict cells** (multiplicity kept small on purpose): position and rotation, first differences,
executed prefix, for the pooled phases and for each phase with at least 50 single-phase chunks drawn
from at least 50 distinct demos, at each of the arm's verdict N. With two phases that is six cells per
N. Everything else (second differences, whole chunk, terciles) is reported but does not enter a verdict.

**Arm verdict**, per (task, PH data set, parameterisation ∈ {abs, native-delta}, deployed arm), read
under DP's normaliser, never pooled across them:
- **GO** if at some verdict N some verdict cell is UNDER. Its **GO 0 window** is the set of verdict N
  where a verdict cell is UNDER.
- **NO-GO** if at every verdict N every verdict cell is NO-EXCESS. Labelled NO-GO (overshoot) if any
  cell is OVERSHOOT, and NO-GO (severe generic loss) if any cell is SEVERE; otherwise NO-GO (clean).
- **UNCLEAR** otherwise.

**Two tiers of deployed arm**, reported separately and never merged:
- **Tier A, deployed few-step samplers:** DP-DDIM-lead at {8, 10, 16} and FM-Euler-u at {4, 10}.
  These carry the main question and the negative finding of §2 (h).
- **Tier B, 100-step samplers run fast** (a counterfactual speed-up): HDP-cont at {4, 8, 16}, and
  DP-DDPM at {4, 8, 16} only if it differs numerically from HDP-cont (otherwise one arm, named
  HDP-cont = DP-DDPM). The problem statement's §6 forbids claiming harm at deployed step counts for
  these; a Tier B GO is reported as "would lose fine detail if run fast", never as harm to the
  deployed sampler.

**Normalisation:** every verdict is read under DP's normaliser, one per arm, fixed now: the 3.1 flow
policy will use DP's data pipeline and normaliser, so that only the sampler family differs between
DP-DDIM-lead and FM-Euler-u (the controlled common-backbone comparison). The z-score reading of every
Tier A and Tier B arm is reported beside it and flagged where its class differs; it feeds the early
warnings, never a verdict.

**Secondary reading, reported beside every verdict:** the approved plain rule. Using the primary
estimator's full-sample point estimate R̂_N at the same verdict N: R̂_N in [0.8, 1.25] at every verdict
N → NO-GO, otherwise GO (for Tier B also at N = 100, separately). Every arm where it disagrees with the
verdict above is named in the report with the reason (the excess rule, an UNCLEAR, or an overshoot).

**What goes forward to 3.1:**
- GO 1 is measured on arms that are GO or UNCLEAR, at their GO 0 window (UNCLEAR: at all its verdict
  N), with UNCLEAR flagged. UNCLEAR arms face exactly the same GO 1–4 thresholds as GO arms, and come
  after GO arms if the 3.1 budget forces a choice.
- If a task has a Tier A arm that is GO or UNCLEAR, 3.1 runs there as planned. If only Tier B arms
  fire, 3.1 on that task is limited to a labelled counterfactual speed-up study of HDP (and DP-DDPM if
  distinct). If neither fires, the task is dropped.
- Arms whose only reason to be measured would be a SEVERE label do not go forward on that basis; the
  label is reported, and the 3.1 plan must say how GO 1 separates generic loss from fine-detail loss.

**GO 3 early warnings** (no verdict; stated in the report and binding on the 3.1 plan, which must then
include the named arm as a primary competitor). "No excess loss" means NO-EXCESS by the pointwise rule
above in every verdict cell. Each warning is read at the verdict N of the deployed arm it is compared
with (for DP-DDIM-lead {8, 10, 16}; for FM-Euler-u {4, 10}).
- **Normaliser:** abs or native-delta under z-scores shows no excess loss at every verdict N of a
  deployed arm that is GO under DP's normaliser with the same sampler.
- **Risk 1, parameterisation:** a chunk-delta or step-incr arm, in either normalisation (each
  reported), with the same standard sampler, shows no excess loss at every verdict N of a deployed
  abs or native-delta arm that is GO.
- **Solver/schedule:** a gate arm (DP-DDIM-sm, -quad, DP-Heun, DP-DPM++, DP-tuned, FM-Euler-q) in a
  deployed action space shows no excess loss at some N ≤ 16 calls while a deployed arm in the same
  action space is GO.

None of the warnings ends the thread: GO 3 also requires the competitor to keep success and
feasibility with learned weights (and DP found position control better).

**Report-only sets:** MH quality groups, boundary-crossing chunks, CP-teacher.

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-3-of-3.md
