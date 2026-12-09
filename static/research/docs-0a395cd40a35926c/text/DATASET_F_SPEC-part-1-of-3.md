> Plain text version of "Dataset F Specification: committed chunked generation with misaligned switches and two-ahead anticipation", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_F_SPEC.html)

# Dataset F Specification: committed chunked generation with misaligned switches and two-ahead anticipation

**Status (9 Dec 2026): v2.3.**
- **Approved** by the user on 9 Dec (v2.2) with three changes, applied here (§19):
  - report-only decision metrics with their floors (§9);
  - one review of the v2.1 changes before any code;
  - the meaning of a SHRINK verdict, fixed before any run (§11).

  The user also settled the three open points (§16).
- **Review:** Gemini debate round 1 gave 14 findings, all accepted. The one review before code was done by an independent Claude reviewer, because Gemini's quota was exhausted. It gave 10 findings, all accepted, in v2.3 (§19). The binding rule and P-F0–P-F11 are unchanged.
- **Not yet run:** no code exists and nothing has run. F is the Blueprint 1 gate (`DEC-20261209-STEERING` item 3; statement in [`BLUEPRINT1_STATEMENT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/BLUEPRINT1_STATEMENT.md)). The user approved F in principle on 9 Dec, up to the oracle-level gate before the advisor meeting. Learned arms are specified here (§13) but do not start.

**User decisions this spec follows (9 Dec):**
- three knobs only, each with its control:
  - variable-length segments misaligned with chunks (control: E's aligned segments);
  - anticipation two decisions ahead (control: E's one-ahead);
  - committed receding-horizon execution (control: open-loop whole-row generation, E's whole-row samplers, where nothing is committed before the row is complete; confirmed by the user, §16);
- late-arriving information is deferred;
- the predicted oracle numbers and the kill rule are frozen before any run;
- hard stop at noon on 14 Dec: report whatever is verified, labelled preliminary; if the grid is incomplete, report the spec and the predicted numbers only;
- learned arms (1–4 calls per block) are in the spec with a GPU estimate, and training does not start.

**Conventions.** Segments and actions are numbered 1–4, as in E's spec. Time steps and chunks are numbered from 0. "Calls" are denoiser calls per row.

---

## 1. Question

> When a sampler must commit its output chunk by chunk, and the motion in a chunk prepares for decisions that are not yet fixed, does a step that re-opens both the uncommitted motion and the uncommitted decisions (cross-modal revision) beat the cheap fixes at matched calls and matched commit latency? The cheap fixes are deciding one block ahead (block_dec), deciding the whole plan first (plan_seq) and receding-horizon replanning.

Kill rule (the user's): if block_dec, plan_seq or receding-horizon replanning matches revision within the floor in every structural variant, Blueprint 1 shrinks to a barrier-plus-ordering paper. The operational form is in §11.

**What the desk analysis already says** (statement §4):
- **Deciding first makes one Gaussian step exact.** With an exact posterior oracle every order is exact if each call draws exactly (B3). With one Gaussian per call (B1), an order that decides, before committing a chunk, every discrete variable the chunk depends on makes that chunk a single Gaussian, so B1 is exact there. A Gaussian revision step can at best match such an order.
- **A restart without new information is a time grid.** In stochastic DDPM, a reverse step from t = 1 to s draws x_s = α_s x̂₀ + σ_s ε (checked in `processes/continuous_noise.py`: at t = 1 the x_t coefficient is 0, the x̂₀ coefficient is α_s and the variance is σ_s²). So re-noising a clean prediction to t_r and denoising again is, in effect, a choice of time grid, unless new information (a decision) arrives between the two passes. Information of that kind costs a commit delay. The cheap fixes therefore get a tuned grid (§8), and every arm reports its commit delay.

So F's oracle level can show revision winning only where something cannot be decided first. In F that is the segment timing, which is latent, not a token. F is designed so this case exists and is measured, not assumed away.

## 2. What F keeps from E, and what it changes

**Kept (imported, never modified):**
- E's **open law** (`law = "open"`, λ = 1): actions are uniform over the allowed actions (4 free actions; PLACE is forced while holding); amounts do not read the motion.
  - With no choice tilt, the law is an exact Gaussian mixture. B2c is then an exact posterior sampler, and no RQMC or rejection is needed.
- The grammar (142 plans for H = 4), the dynamics, the targets, the amounts and every calibrated value (`data/dataset_E/v1/calibration.json` through `build_config("open-loop", calibration)`).
- E's oracle machinery (`DatasetEOracle`, `group_law`, `row_posterior`, `posterior_draws`), its sampler primitives (`SequenceSamplerE`) and its metric conventions.

**Why the open law, not F-core or J-core.** A state-dependent choice needs a probit tilt per mixture component. With up to 1,136 components (§5), RQMC GHK would make every call about 5–10× slower (E: J-core against open-loop cells at the same sampler and N). E's barrier under the open law was as large as under J-core at N = 1 (exact B1 in block_seg: 69% against 70% of rows out of support) and the largest of the settings at N = 2 and 4 (46% and 12%). The anticipation coupling, which is what the gate tests, is fully present. What is lost is the dispersion-to-decision link of `FINDING-20261209-E-BRIDGE`, which needs state-dependent choices (§15).

**Changed:** the three knobs (§4), a fixed time grid of 82 steps, and a chunked, committed execution protocol (§7).

## 3. One row

| Field | Shape | Content |
|:--|:--|:--|
| S | float [4] | object start q₀, goal g (as E) |
| A | int [4] | actions over {REACH, PUSH, PULL, GRASP, PLACE} (as E) |
| U | float [4, 2] | amounts (as E's open law) |
| X | float [82, 5] | gripper position, opening, object position per step, on a fixed time grid |
| D (latent) | int [3] | act lengths of segments 1–3; stored for scoring, never a token |

- Continuous numbers: 4 + 8 + 410 = **422**.
- Continuous tokens: 1 scene token, 4 amount tokens, 82 step tokens, **87** in all. There are 4 action tokens.
- Packed order: S | U₁ … U₄ | X₀ … X₈₁.

**Time line.** C₀ (approach) occupies steps 0–7. Segment h starts at step s_h, with s₁ = 8 and s_{h+1} = s_h + 4 + a_h + 6. Each segment has:
- align: 4 steps;
- act: a_h steps;
- transition: 6 steps.

Segment 4 has a_4 = 6, so its act ends at step s₄ + 10 = 48 + a₁ + a₂ + a₃. Its final transition (to neutral) then runs to step 81:
- control (all a_h = 6): the act ends at step 66, and the final transition has 16 steps;
- with K1: the act ends at step 60, 64, 68 or 72, and the final transition has 22, 18, 14 or 10 steps.

E's 6-step final transition would have ended the row at step 72 in the control. F extends it so every row has the same 82 steps.

**Chunk grid** (fixed, the same in every setting): chunks [0, 18), [18, 34), [34, 50), [50, 66), [66, 82).
- With aligned segments (a_h = 6) the transitions start at steps 18, 34, 50 and 66, exactly on the chunk boundaries. Chunks 0–3 are E's decision-aligned blocks (block_dec). E's last block also held segment 4's final transition (steps 66–71); in F that transition is extended by 10 steps and forms chunk 4.
- Chunk c contains the transition that anticipates A_{c+1} (C₀ for c = 0), then the align and act of segment c + 1 (for c ≤ 3).
- U_h is generated and committed with chunk h − 1, the chunk where segment h nominally starts. S is generated and committed with chunk 0.

## 4. The three knobs and their controls

### K1: variable-length segments, misaligned with chunks
- **Variable:** a_h ∈ {4, 8} for h = 1, 2, 3, each with probability ½, independent of the plan and of everything else. The act lengths are latent: they are not tokens, and a sampler sees them only through the motion. This is how timing appears in demonstrations and in symbolic-plan models such as the Hybrid Diffusion Planner.
- **Control:** a_h = 6 (E).
- **Effect:** the transition of segment j starts at its nominal step plus a drift d_j = Σ_{i ≤ j} (a_i − 6) ∈ {−2j, …, +2j}.
  - When d_j < 0, the transition anticipating A_{j+1} starts |d_j| steps before its chunk boundary, inside a chunk that block_dec generates before deciding A_{j+1}. This happens in ½, ¼ and ½ of rows for j = 1, 2, 3.
  - Every chunk that can contain a switch is also a mixture over timing, given the past.

### K2: anticipation two decisions ahead
- **Variable:** the position target of the transition before A_{h+1} (C₀ for h = 0, then the transitions of segments 1–2) gains an offset that depends on the action after that, A_{h+2}:

  p* = prepose(A_{h+1}, u_{h+1}, q_e) + κ · o(A_{h+2}),

  with o(REACH) = (0, 1), o(PUSH) = (−1, 0), o(PULL) = (1, 0), o(GRASP) = (0, 0) and o(PLACE) = (0, 0). The opening target is unchanged. There is no offset when A_{h+2} does not exist (the transition before A₄).
  - The offsets are deliberately asymmetric. With four symmetric offsets, a Gaussian blend over A_{h+2} would sit at the centre, equidistant from every mode. The next decision would then stay uniform, and plan frequencies would not move. With o(GRASP) = 0 the blend's mean, κ·(0, 0.25), sits nearest GRASP's mode. A blend then pulls the next decision towards GRASP, as E's geometry did.
  - Reading: the approach side depends on what comes after the next action.
  - The target stays linear given the plan, so the law stays a Gaussian per component.
  - When A_{h+1} = GRASP, A_{h+2} = PLACE is forced, so the offset adds no branching there.
  - While holding (A_{h+1} = PLACE), the object moves with the gripper. The offset then shifts the gripper and the object together, so it is invisible in the relative pose (p − q, w) but present in the absolute positions.
- **κ by closed form, before any other run.** For a candidate κ and a free A_{h+2}, take the chunk that contains the transition before A_{h+1} (all its coordinates, including U_{h+1} and absolute positions). Given the clean past before that chunk and A_{h+1}, the components that differ only in A_{h+2} share one covariance and differ in mean. Their closest-pair Mahalanobis distance is exact from the affine maps, with no sampling.
  - κ is the smallest value on {0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20} at which the median of that distance, over transitions, contexts and A_{h+1} values, is at least **7.5** (with a relative tolerance of 10⁻⁶).
    - It is computed **in F-two** (a_h = 6, float64) and used unchanged in F-both.
    - The number 7.5 comes from E's weakest one-ahead pre-pose pair, REACH–PUSH. That value is E's end-state (p − q, w) separation under the law's marginal spread, a different metric. On F's whole-chunk conditional metric, E's one-ahead pairs are several times farther apart (desk: about 47 for REACH–PUSH from the position gap alone). Job 1 reports E's pairs on F's metric. F's two-ahead modes are therefore **closer together than E's one-ahead modes** (§15).
  - **Cap:** κ ≤ 0.20, so an offset pre-pose stays clearly apart from every other action's nominal pre-pose in (p, w). At κ = 0.3, PUSH + κ·o(PULL) would equal GRASP's pre-pose in position. At 0.20 it is 0.1 away in position and 0.6 away in opening (about 6 opening SDs). E switches contact by step index only, so no offset can start a contact.
  - **Closed form of the distance:** p is observed, so the velocity is too. A target shift κ·Δo moves each transition step's conditional mean by k·κ·|Δo| (k = spring_gain), with conditional SD σ_f / m. The distance over n transition steps is √n · k · m · κ |Δo| / σ_f:
    - 60.0κ for a free 6-step transition;
    - 69.3κ for C₀ (8 steps);
    - 96.0κ while holding (m = 1.6).

    Later steps carry no information about A_{h+2}: their targets do not depend on it, given the observed state. The median is the free 6-step value, so **κ\* = 0.125** (D = 7.50). The desk estimate of 42κ in v2.1 was wrong (it was the 3-step value).
  - "7.5 not reached at 0.20" would mean a code error (0.20 gives 12 SD): the setup job stops.
- **Control:** κ = 0 (E's one-ahead).

### K3: committed receding-horizon execution
- **Variable (the protocol of every main arm, §7):** chunks are executed in order. An executed chunk is frozen (noise time 0) and is never re-noised. The sampler replans at every chunk, given the executed history.
- **Control:** open-loop generation, meaning E's whole-row samplers (joint, plan_seq), where nothing is committed before the row is complete.

### Settings

| Setting | K1 act lengths | K2 κ | Mixture components | Role |
|:--|:--|:--|:--|:--|
| F-ctrl | 6 | 0 | 142 | control: E's open-loop law plus a longer final transition |
| F-dur | {4, 8} | 0 | 142 × 8 = 1,136 | K1 alone |
| F-two | 6 | κ* | 142 | K2 alone |
| F-both | {4, 8} | κ* | 1,136 | K1 and K2 |

Every setting is run under the committed protocol (K3 on) and, for the open-loop control arms, without it. The **structural variants** of the kill rule are F-ctrl, F-dur, F-two and F-both under committed execution. F-ctrl committed is K3 alone, where block_dec is expected to stay exact.

## 5. The exact law

For plan a and act lengths d:

  p(S, A = a, D = d, U, X) = π(a) · π(d) · N((S, U, X); μ_{a,d}, Σ_{a,d}),

where:
- π(a) = 4^−(number of free decisions in a), from the open law. 108 plans have probability 1/256, 33 have 1/64, and one has 1/16;
- π(d) = 2⁻³ when K1 is on (one component otherwise);
- (S, U, X) given (a, d) is an affine map of 422 standard normal draws, as in E (scene, amounts, then 5 per step), so Σ_{a,d} is non-singular.

Consequences:
- **Generation** is exact ancestral sampling: draw a, d and the noise, then simulate. There is no rejection.
- **Scoring a row (x, a)**, with d latent, needs only the 8 components of the row's own plan (1 without K1).
- **Component count:** 142 (F-ctrl, F-two) or **1,136** (F-dur, F-both). The component table holds a mean and a factor per component. Each [P, D, D] float64 array is 0.20 GB at 142 components and **1.62 GB** at 1,136.
- **Identity with E:** in F-ctrl, every component restricted to E's 372 coordinates (S, U and steps 0–71) equals E's open-loop `PlanLaws` exactly after reordering the coordinates. This holds because the dynamics are causal, the noise order is E's, and segment 4's transition is only extended. It is a test (§12).

## 6. Oracles

- **Component table** in E's `PlanLaws` format: `plans` holds each component's actions (each plan repeated once per act-length combination), mean and factor come from F's affine maps, there are no constraints, and `log_const` = log π(a) + log π(d).
  - E's `consistent()`, action marginals, pruning and B2/B2c draws then work unchanged: the act lengths are summed out like any other latent.
  - When several components give a chunk the same law (for example, components that differ only in an action the chunk does not depend on), they are merged before counting or projecting (§10).
- **`DatasetFOracle`** subclasses `DatasetEOracle` with:
  - F's token layout (87 continuous tokens);
  - a vectorised B1: the mixture's within-component and between-component moments are formed as one matrix product over components, and the draw is restricted to the coordinates the sampler steps. This gives the same distribution as E's per-plan loop (tested), at a fraction of the cost.
- **Rungs:**
  - **B0:** posterior mean; the learned-mean analogue.
  - **B1:** one moment-matched Gaussian; the best any Gaussian head can do; the **primary** kernel.
  - **B2c:** here an exact posterior draw (no tilt). It is the exact reference and the gate. It also stands in for "decide the timing first": it draws the full component, act lengths included, before the motion.
  - B3 is not needed.
- **Per-call cost** (estimate; timed in the first job).
  - Measured in E's open-loop setting (142 plans, D = 372): B0 ≈ 1.3 ms, B2c ≈ 2.5 ms and B1 ≈ 75 ms per call per row (E's per-plan loop, chunk calls), ≈ 160 ms on whole-row calls.
  - Expected for F with 142 components: B0 ≈ 1.5 ms, B2c ≈ 3 ms, B1 (vectorised) ≈ 3–10 ms.
  - Expected for F with 1,136 components: B0 ≈ 10–15 ms, B2c ≈ 20–30 ms, B1 ≈ 15–25 ms on chunk calls and 40–80 ms on whole-row calls.
- **Memory:** about 10–14 GB peak at 1,136 components (component arrays, one cached noise pattern, a 256-row chunk). Jobs request 48 GB, as E's did.

## 7. Arms

**Committed protocol.** Executed chunks are frozen. A decided action is committed when decided, except where an arm says it can re-open one.
- "Lookahead" counts the decisions fixed beyond the chunk's own action (A_{c+1} for chunk c).
- "Delay" is how long a generated chunk stays revisable before it is executed.

**Grid:** t_i = (1 − i/N)^ρ, i = 0…N, with ρ ∈ {0.5, 1, 2} tuned per arm (§8). A re-denoising pass from t_r uses t_i = t_r (1 − i/M)^ρ. "Re-noising" a clean value x to t_r draws α_{t_r} x + σ_{t_r} ε (model units).

**Grammar-masked unmasking** (E's grammar-masked rule, used by every joint step in F): when several masked actions unmask in the same step, they are drawn left to right. A value that breaks the grammar given the actions already revealed gets probability 0, and the rest is renormalised. So no F arm produces grammar violations.

**Receding window** (RH and its corrections): at chunk c the window is chunks c and c + 1 (chunk 4 alone at c = 4).
- Its *window actions* are the uncommitted actions among A_{c+1} and A_{c+2}: A₄ alone at c = 3, none at c = 4.
- At the window's start, the window's motion and amounts are at t = 1 and its actions are masked. Later chunks are unobserved, and later actions stay masked (the oracle marginalises them).
- After the window's passes, chunk c's motion, U_{c+1} and A_{c+1} are committed, and chunk c + 1, U_{c+2} and A_{c+2} are discarded.

| Arm | Family | Per chunk c | Lookahead | Delay | Calls per row |
|:--|:--|:--|:--|:--|:--|
| **block_dec** | kill set | decide A_{c+1} (1 call; c ≤ 3), then chunk c over N steps, commit | 0 | none | 5N + 4 |
| **plan_seq-C** | kill set | A₁ … A₄ first (4 calls, motion unobserved), then each chunk over N steps, commit | all | none | 5N + 4 |
| **RH** (receding-horizon replanning) | kill set | receding window; N joint steps (window actions unmask with survival 1 − t, grammar-masked); commit as above | window | none | 5N |
| block_dec2 | diagnostic | as block_dec, but A_{c+2} is also decided before chunk c (A₁ and A₂ before chunk 0) | 1 | none | 5N + 4 |
| ReRoll-dec | correction, continuous only | block_dec order; for c ≤ 2, chunk c stays uncommitted while A_{c+2} is decided from the clean chunk; then chunk c (with U_{c+1}) is re-noised to t_r and re-denoised over M steps given the actions, and committed. Chunks 3–4 as block_dec | 0 | one decision | 5N + 4 + 3M |
| **revision-dec** | correction, cross-modal | block_dec order; for c ≤ 2, chunk c is re-noised to t_r, then A_{c+2} is decided in one call from the *noised* chunk c and the past, then chunk c is re-denoised over M steps given A_{c+2}; chunk c and A_{c+2} are then committed. Chunks 3–4 as block_dec | 0 | one decision | 5N + 4 + 3M |
| ReRoll-RH | correction, continuous only | RH's N steps; then the window's motion and amounts are re-noised to t_r and re-denoised over M steps with the window actions fixed; commit | window | none | 5(N + M) |
| **revision-RH** | correction, cross-modal | RH's N steps; then (1) re-noise the window's motion and amounts to t_r; (2) re-mask the window actions and re-decide them in order, one call each, given the noised window, the past and the actions re-decided before; (3) re-denoise the window's motion over M steps given them; commit | window | none | 5(N + M) + 7 |
| HFM-RH | correction, discrete only | RH, plus: each revealed window action keeps the probability it was drawn with. After every joint step but the last, revealed window actions drawn with probability below θ are re-masked; the motion is not rewound. This is Hybrid Flow Matching's remasking of the least-confident visible tokens, simplified | window | none | 5N |
| B2c-* | exact reference | B2c through block_dec, plan_seq-C and RH | — | — | as the arm |
| joint-OL | K3 control | E's joint (γ = 1), whole row, grammar-masked, nothing committed | — | whole row | N |
| plan_seq-OL | K3 control | E's plan_seq, whole row | — | whole row | 4 + N |

Notes:
- revision-dec replaces block_dec's decision of A_{c+2} (made from the clean chunk) by one made from the noised chunk, so it costs the same as ReRoll-dec. The two differ only in what the decision sees: ReRoll-dec decides from a possibly blended clean chunk and then makes the chunk agree; revision-dec decides from a noised chunk, which carries less of the blend.
- revision-RH's 7 extra calls are the window actions summed over windows (2 + 2 + 2 + 1 + 0).
- **Revision** in the kill rule means the better of revision-dec and revision-RH in each cell, by point L (§11). revision-RH has no configuration at the low budget.
- ReRoll and HFM are the single-modality ablations of revision.
- All arms use the absorbing action kernel, as in E.

## 8. Matched budgets and tuning

A correction may use at most one call more than the matched kill-set arm (low: ≤ 15; high: ≤ 25).

| Budget | block_dec, block_dec2, plan_seq-C | RH, HFM-RH | ReRoll-dec, revision-dec (N, M): calls | ReRoll-RH (N, M): calls | revision-RH (N, M): calls | joint-OL | plan_seq-OL |
|:--|:--|:--|:--|:--|:--|:--|:--|
| 9 (barrier cells) | N = 1 | — | — | — | — | — | — |
| **low** | N = 2: 14 | N = 3: 15 | (1, 2): 15 | (2, 1): 15 | none (minimum 17) | N = 14 | N = 10 |
| **high** | N = 4: 24 | N = 5: 25 | (1, 5): 24, (2, 3): 23 or (3, 1): 22 | (3, 2), (2, 3) or (4, 1): 25 | (2, 1) or (1, 2): 22 | N = 24 | N = 20 |

**Tuning pilot** (before the main grid):
- F-both, B1, 1,000 rows per configuration, on its own seed stream, scored by L (§9).
- **Stage A:** the kill set and block_dec2 each choose ρ ∈ {0.5, 1, 2} at the low budget (12 configurations). The value is reused at the high budget.
- **Stage B:** each correction uses its base's ρ (block_dec's for the dec corrections, RH's for the RH corrections). Then:
  - ReRoll-dec, revision-dec and ReRoll-RH choose t_r ∈ {0.25, 0.5, 0.75} at the low budget (9 configurations);
  - revision-RH chooses t_r at the high budget with (2, 1) (3);
  - each correction chooses its high-budget (N, M) pair from the table, with its t_r (11);
  - HFM-RH chooses θ ∈ {0.5, 0.9} at the low budget (2).
- That is 37 configurations. Ties go to the simpler value (ρ = 1, smaller t_r, larger N).
- **As implemented (fixed before the pilot):**
  - **Ties:** a candidate is tied with the best when its L is within d_null of L at 1,000 rows (F-both floors).
  - **Tie order:** ρ goes 1, then 2, then 0.5; θ goes 0.5, then 0.9.
  - **One round for stage B:** stage B runs the full cross of t_r × (N, M) pairs (44 configurations). The selection is the same as two sequential sub-rounds: t_r at the low budget (revision-RH: at (2, 1)), then the high pair with that t_r.
  - **Complete stages only:** each stage must be complete (12 and 44 records) before choosing. The grid reads the frozen choices file.
- The chosen values are logged before the main grid and used unchanged in every setting and for B0.
- **Fairness:** each arm tunes one or two scalars on the same rows. The cheap fixes' grid exponent is their counterpart of the corrections' restart level, because a restart without new information is largely a grid choice (§1). The final evaluation uses fresh seeds, so tuning noise cannot flatter the reported numbers.

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-2-of-3.md
