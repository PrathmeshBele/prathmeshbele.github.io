> Plain text version of "Dataset E Specification: Action Plans with Amounts and Anticipatory Motion", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_SPEC.html)

### 5.4 Calibration targets (fix the *(cal)* values before any split is written)

> **Calibrated values actually used (added 2026-12-02, after a code-against-document audit).** Several values below and in §3–§4 are marked *(cal)* or written provisionally. The generated law uses the calibrated values stored in `data/dataset_E/v1/calibration.json` and read by `build_config()`. They differ from the provisional text in four places: $\sigma_w$ (`open_noise`) = **0.08** (text: 0.01); $\tau_0$ (`choice_temp`) = **0.15**, with sharp and soft 0.045 and 0.30 (text: 0.5); the PULL intercept in $b_{\text{PULL}}$ = **−0.45** (text: −0.6); the open-loop state-free distance is $\mathcal{N}(0.706, 0.405^2)$. The calibrated $\beta$ values are $\beta_{\text{weak}}$ 0.01, $\beta_{\text{core}}$ 0.0562 and $\beta_{\text{strong}}$ 0.5623. The reports (milestone, data, oracle, learned) quote the calibrated values. The provisional defaults in `configs/dataset_e_config.py` apply only when no calibration record is passed. The "7.8% against 7.55%" of J-strong negative distances: 7.8% is the validation split, 7.55% the reference split.

| # | Target | Applies to |
|:--|:--|:--|
| T1 | Every action makes up $\ge 8\%$ of tokens; the audit reports how many of the 142 plans have frequency $\ge 10^{-4}$ | F-core, J-core |
| T2 | 40–60% of not-holding choices have max factor probability $< 0.9$ | F-core, J-core |
| T3 | The closest pair of next-action end states $(p - q, w)$ at step 16 is 4–8 Mahalanobis SD apart under the law's own spread (distinct modes, but not trivially separated) | $\lambda = 1$ settings |
| T4 | Align covers $\ge 95\%$ of the distance in 4 steps with overshoot $\le 5\%$; act $\ge 90\%$ in 6 steps; transition $\ge 90\%$ in 6 steps; $C_0 \ge 95\%$ in 8 steps; at $m = 1.0$ and $1.6$ | all (deterministic recursion) |
| T5 | Rejection acceptance reported; **cost guard, not a gate** (user decision 2026-11-23: extra compute is acceptable). If it falls below 1%, generation runs batched on a GPU (§5.2) | J settings |
| T6 | Push and pull distances negative in $< 2\%$ of PUSH and PULL actions | every state-dependent setting; reported, not required, for open-loop and independent (their state-free distances match F-core's mean and SD, which gives about 4% negatives; user decision 2026-11-23) and for J-strong (strong coupling chooses PUSH/PULL where the arm is prepared even when the goal offset has the other sign; 7.8% negatives at $\beta_s$; user decision 2026-11-24) |
| T7 | Flip share (accepted not-holding decisions whose argmax changes when the proximity term is removed, same $e$): **30–50% in J-core**, with T1 still holding (T2 reported, not required: under J the stored factor reads the prepared arm and is not the law's conditional; user decision 2026-11-23); 10–20% in J-weak; 60–80% in J-strong (T1, T2 and T6 reported, not required: the arm is meant to dominate there) | J-core, J-weak, J-strong |

**Calibration procedure** (cluster, calibration stream only, before any split):
1. $k, \gamma_d, \kappa_w$ from the deterministic recursion $\to$ T4 (no randomness).
2. $\sigma_f, \sigma_w, \sigma_q$ from the closed-form covariance given each plan $\to$ T3.
3. Scene, amount and base-utility coefficients and $\tau_0$ under F, by forward sampling $\to$ T1, T2, T6.
4. $s_p, s_w$, then $\beta_0, \beta_w, \beta_s$ under J $\to$ T7 (one $\beta$ per flip-share band), then recheck T1 and T2 for J-core, T6 for J-weak and J-core (second stream), and report T5 for every J setting.
- Each step searches a small grid declared in `configs/dataset_e_config.py` before the run. Among the grid points that meet every target, the one closest to the v1 values is chosen. The grid, every target's value at every point and the choice are written to a result file and logged. If no grid point meets every target, Phase 1 stops and reports; it does not loosen a target on its own.

## 6. Exact oracles (generalising D's machinery)

- **Per plan:** the Gaussian posterior of the noised continuous tokens given the noised observation (per-token VP cosine noise; absorbing masks for actions), with probit tilt.
  - The tilt constraints are linear in (continuous, e): 3 per not-holding decision, at most 12 per row. Under J, the constraints of decision h involve the transition of segment h − 1.
  - Within a decision the constraint noises are correlated: $\operatorname{Cov}(e_k - e_j, e_k - e_{j'}) = \tau^2 (1 + [j = j'])$. D's oracle assumes independent noise per constraint (`D (A S_d A^T + tau^2 I) D` in `oracle_samplers_d.py`), so E needs its own tilt module that imports D's Gaussian algebra but not its tilt.
  - A decision whose inputs are all clean factorises into the 1-D integral of §3.5. Otherwise: RQMC GHK with the relative MC error reported per cell. A single free decision already has 3 constraints, so the closed form for ≤ 2 constraints rarely applies.
  - Stein identities give the tilted mean and covariance.
- **Mixture over plans:** the 142 plans are weighted by evidence, pruned at 40 nats as in D, and plans inconsistent with revealed actions are dropped.
- **After a grammar violation** (a revealed action sequence no plan matches), the oracle stops that row; see §8.
- **Rungs:**

  | Rung | Step uses |
  |:--|:--|
  | B0 | posterior mean, then an ancestral q-posterior step (what an MSE network learns) |
  | B1 | one moment-matched Gaussian |
  | B2 | a plan drawn by its weight, then its mean |
  | B2c | B2 plus the within-plan covariance |
  | B2c-f | B2c with actions and motion decoupled (not built) |
  | B3 | exact sampler |

  **B1 family (built in Phase 4; `samplers/oracle_samplers_e.py`).** B1 is B0's mean plus a Gaussian draw from a covariance applied to the coordinates with t > 0. The q-posterior step then uses that draw.

  | Variant | Covariance of the draw | Status |
  |:--|:--|:--|
  | B1 | the mixture's exact covariance: the best any Gaussian head can do | drawn; stage 1 |
  | B1-diag | its diagonal: the exact-mean optimum of Improved DDPM's v, SN-DPM and NPR-DPM | drawn; stage 1 |
  | B1-iso | one mean variance per row and noise-time group (not Analytic-DPM) | drawn; stage 1 |
  | B1-adpm | Analytic-DPM generalised to per-token noise times: one data-averaged scalar per noise-time group and call pattern (512 val rows), clipped at σ²/α² | drawn; stage 1 |
  | B1-lr<r> | low rank r plus a diagonal | drawn (4.0a timing) and closed form |
  | B1-act | diagonal in the dominant plan's untilted prior basis | drawn (4.0b pre-run timing) and closed form |
  | inc, law, blk, prec, plan, ar<b>[a] | motion-aware and autoregressive (Vecchia) shapes | closed form only |

- **Exactness tests:** D's four, plus:
  - the 5-way probit quadrature against Monte Carlo;
  - plan enumeration against the grammar;
  - ancestral F against the exact plan probabilities and against rejection-from-π;
  - B3 reproducing the law in every sampler, **in every setting**.
- **Cost:** the oracle evaluates up to 142 plans per row, against D's 4–16, with GHK in most rows. D's B3 rejection already stalled on about 1 row in 5,000 (`FIX-20261123-D-B3-PAIR`). Phase 2 times one cell before any grid is sized.

## 7. Samplers (same code for oracles and learned models)

| Sampler | Order | NFE | Sees $A_{h+1}$ when generating $C_h$'s transition? |
|:--|:--|:--|:--|
| joint ($\gamma$) | all tokens over $N$ steps; a masked action is revealed by time $t$ with probability $(1 - t)^\gamma$, $\gamma \in \{0.5, 1, 2, 4\}$ | $N$ | depends on $\gamma$ |
| decoupled-time path (as in the Hybrid Diffusion Planner) | a path through $(t_{\text{cont}}, t_{\text{act}})$ | $N$ | depends on the path (generalises $\gamma$) |
| plan-first | actions over $N$ steps, then amounts and motion over $N$ steps | $2N$ | yes |
| block-AR, segment-aligned | $(S, C_0)$ over $N$ steps; then for each $h$: $A_h$ (one call), then $(U_h, C_h)$ over $N$ steps | $(H + 1) N + H$ | **no** |
| block-AR, decision-aligned | $S$ over $N$ steps; then for each $h$: $A_h$ (one call), then $(U_h$, transition of segment $h - 1$ or $C_0$, act of segment $h)$ over $N$ steps; the last block also takes $C_H$'s transition | $(H + 1) N + H$ | **yes**; this is law F's generating order |
| causal pyramid | segments lag by an offset; actions follow their segment | $N + H \cdot \text{offset}$ | partly |
| partial cascade | $N_1$ joint steps to $t_c$, commit the actions (one call), $N_2$ continuous steps | $N_1 + 1 + N_2$ | after commitment |

- **Plan-first against co-evolving** is the user's main comparison: plan-first fixes the whole plan before any motion; joint ($\gamma$), the decoupled path and the partial cascade let plan and motion evolve together; block-AR fixes one action at a time.
- **What happens at a mean step (B0) in segment-aligned block-AR.** $C_h$'s transition is drawn from $p(C_h \mid \text{past}, A_h)$, a mixture over the next action. At the first, noisiest steps the posterior mean lies between the pre-poses; as the noise falls, the noisy transition tokens themselves identify the mode and the B0 step converges to the mixture, as D's B0 did (variance ratio $0.384 \to 0.823$ from $N = 4$ to $32$). So blending is expected at small $N$ and fades with $N$; the $N$ where it fades is set by the pre-pose separation at each noise level (§11). v1's "more steps cannot help" was wrong (review finding 2).
- **Decision-aligned block-AR.** Under F, each block's conditional given its past and $A_h$ is exactly Gaussian (the future factors sum to 1), so B0 has only the Gaussian variance error. Under J the future factors tilt it, so no order is exact for B0. The contrast between the two block-AR orders, and between F and J, isolates the anticipation effect (review finding 3).

## 8. Metrics (against exact quantities, with floors at matched $n$)

All pose quantities are relative to the object: $(p - q, w)$ at the step in question.

- **Plan:**
  - **choice calibration:** per-decision reliability of $A_h$ (one-vs-rest, 4 free actions, 10 equal-count bins) against its reference probability given the earlier state up to the decision point (step 10). Under F the reference is the stored factor evaluated at the *generated* $s_h$. Under J it is the law's conditional given the past through step 10, which marginalises the transition (from the oracle). Analogues of D's L1 and G1;
  - plan-sequence TV over the 142 plans;
  - **grammar violations:** a reported metric, not a requirement. A row whose revealed actions break the grammar is stopped; it counts as out-of-support in every density metric and is excluded, with its count reported, from metrics that need a valid plan. A grammar-masked variant (logits of grammar-inconsistent actions set to $-\infty$ given the actions already revealed) is reported separately.
- **Anticipation and blending (one-sided):**
  - **next-action consistency:** the share of rows where the generated $A_{h+1}$ differs from $\arg\max_k p_{\text{law}}(A_{h+1} = k \mid \text{all tokens before } A_{h+1})$, and the cross-entropy $\mathbb{E}_{\text{gen}}[-\log p_{\text{law}}(A_{h+1} \mid \text{all tokens before it})]$; both reported as excess over the law's own value;
  - **ambiguity share:** rows where $\max_k p_{\text{law}}(A_{h+1} = k \mid \text{all tokens before it}) < 0.9$, excess over the law;
  - **excess out-of-support:** exact log-density of the transition block given its past below the reference's 0.1% quantile, beyond its floor.
- **Variance (one-sided):** excess too-typical rows; dispersion ratios of (Δ, Υ) and of r given the earlier state; dispersion of amounts.
- **Consistency:**
  - amount against motion (act-phase object displacement against d; final object position against its conditional expectation given ℓ);
  - contact (the object moves only in contact or while holding).
- **Cost:** NFE and wall-clock time.
- **Gate:** B3 through every sampler, in every setting, within floors, with a pass rule calibrated on null trials as in D.

## 9. The learned model, and how it will work

Rewritten 2026-11-28 to match the stage-3 code (`IMPL-20261128-E-PROFILE`) and arms (`DEC-20261128-E-SCOPE`, `DEC-20261128-E-STAGE3`). The final sizes, pattern shares, steps and budget are fixed in the stage-3 plan after the GPU profile.

- **Tokens** (81 per row; `models/sequence_transformer_e.py`):
  - 77 continuous tokens in the packed layout: the scene (4 numbers), 8 approach steps (5 each), then per segment the amount (2) and 16 steps (5);
  - 4 action tokens (5 values plus MASK).
  - Continuous tokens use per-token VP cosine noise; actions are absorbing-masked.
- **Network:**
  - a bidirectional Transformer with learned positions and one input map per token kind;
  - per-token AdaLN-Zero time conditioning (an action token is conditioned on its mask);
  - sizes s / m / l = W 192, depth 6 / W 256, depth 8 / W 384, depth 8. The m size is about 9–10 M parameters; the profile confirms the count and picks the size.
- **Outputs:**
  - **mean head** E[x₀ | row] in standardised units, preconditioned as x₀ = α x_t + σ F (a clean token is returned exactly; F's target is the v-prediction target);
  - **action logits;**
  - **optional diagonal variance head:** log v = log σ² + s, reading the trunk through a stop-gradient.
- **Training** (`processes/token_patterns_e.py`, `losses/sequence_loss_e.py`):
  - one network per setting (J-core, F-core, J-no-anticipation), used by every sampler;
  - **noise patterns:** joint (shared t; actions masked with probability 1 − (1 − t)^γ, γ ∈ {0.5, 1, 2, 4}), independent per-token (Diffusion Forcing), plan-first action and motion calls, and block_seg/block_dec stages built from the samplers' own block stages, so training covers exactly the samplers' calls;
  - provisional shares 0.35 / 0.20 / 0.20 / 0.125 / 0.125. The causal pyramid and partial cascade have no sampler and are not drawn;
  - **loss:** MSE on the noisy coordinates with 1/σ² weight (any positive weight has the B0 mean as its optimum), plus cross-entropy on the masked actions, plus, with the head, the Gaussian NLL of the detached residual;
  - fused AdamW, EMA with warm-up; raw and EMA weights are both evaluated (C's lesson).
- **Arms, all from one network per setting** (the head does not change the mean model):
  1. **mean:** the network's mean (what B0 computes);
  2. **adpm:** Analytic-DPM's scalar per noise-time group and call pattern, from the network's squared residuals on held-out rows (`samplers/learned_denoiser_e.network_adpm_table`), clipped at $\sigma^2/\alpha^2$;
  3. **diag:** the stop-gradient diagonal residual-variance head (an NPR-DPM-style target; labelled by its target, not as a reproduction).
- **Sampling** (`samplers/learned_denoiser_e.py`): the network is called through the same `SequenceSamplerE` as the oracles. The diag and adpm arms add their Gaussian draw to $x_0$ exactly as the oracle's B1 rungs do. Samplers: joint, plan_seq, block_dec, and block_seg at $N \in \{1, 2, 4, 8\}$ (the order $\times$ anticipation probe).

**What the oracle predicts the network will do** (oracle-phase report §4):
- the mean arm misses most of the motion noise (B0 keeps $\le 0.45$ of the law's step-innovation variance at $\le 84$ calls);
- the diag and adpm arms restore decision calibration but over-disperse motion steps as their exact-mean optima do (B1-diag / B1-adpm: $8.9\text{–}339\times$, every row out of support);
- block_seg fails at small $N$ (B1: oos_row 0.52–0.70 at $N = 1$ in F-core, J-core and open-loop; clean in J-no-anticipation).

**Not built:** a covariance head with a plan-dependent or autoregressive basis. That would be a method needing a novelty search and baselines (`DEC-20261128-E-SCOPE`); the closed-form shapes of §6 stay diagnostics. Also not built: context-noise arms and the partial-cascade schedule.

## 10. Predictions (directions now; numbers from §11, logged in `RESEARCH_LOG.md` before any data)

### Oracle phase

**Superseded by `PLAN-20261126-E-ORACLE` (2026-11-26).** Verdicts (`EXP-20261126-E-ORACLE`): X and P-E6 hold; P-E1, P-E3 (c only), P-E4 (order), P-E5 (a only) and P-E7 fail as written. The stage-1 predictions P-4B-1 to P-4B-6 and D-adpm (`PLAN-20261128-E-STEP4B`) all hold (`EXP-20261128-E-STEP4B`). The text below is the original v2 direction, kept for the record.

- **P-E1 (anticipation forces blending at small $N$).** In segment-aligned block-AR at $\lambda = 1$, B0's excess next-action inconsistency is above $2 \times \text{floor}$ at $N \le N^*$ and decays with $N$, where $N^*$ comes from the §11 separation analysis. At $\lambda = 0$ it is at floor. B3 is at floor everywhere. Its size tracks the transition's information about the next action beyond the decision features, $I(C_h[11:16]; A_{h+1} \mid \text{past}, A_h, u_h, C_h[1:10])$ (v1 used $I(C_h; A_{h+1} \mid \text{past})$, which is non-zero at $\lambda = 0$ because $C_h$ contains the decision features; review finding 3).
- **P-E2 (schedule map).** In joint B0, excess inconsistency and excess out-of-support rise with $\gamma$ over $\gamma \in [1, 4]$ at fixed $N$, and fall with $N$ at fixed $\gamma$. $\gamma = 0.5$ is reported separately (early unmasking brings back the parallel-unmasking error). Plan-first shows no excess inconsistency at $N \ge H$.
- **P-E3 (variance $\to$ miscalibration).** In decision-aligned block-AR, and in every sampler at $\lambda = 0$, the choice calibration error under B0 history follows the 5-way generalisation of D's formula (written down with 2D features in the log before any data) and grows as $\tau$ falls. In open-loop it vanishes. In segment-aligned samplers at $\lambda = 1$ the blending-induced part is reported separately (review finding 5).
- **P-E4 (matched NFE).** On the choice-calibration and next-action-consistency excesses of rung B0, no single sampler is lowest at every budget in $\{4, 8, 16, 32, 64\}$. The partial cascade's $(N_1, t_c)$ is tuned once on holdout at NFE 16 and frozen; it is then within 2 MC-SE of the lowest at every budget.
- **P-E5 (ladder).** B2 removes blending but not under-dispersion; B2c removes both. This separates the two failure modes, which D could not do.
- **P-E6 (forward vs joint law).** Under F, decision-aligned block-AR B0 has no excess next-action inconsistency at any $N$ (its blocks are Gaussian given the past). Under J it has excess at $N \le N^*_J$. Plan-first B0 behaves alike under both laws on inconsistency. So whether "decide, then move" beats "co-evolve" depends on the law's causal structure.

### Learned phase (primary hypotheses, Holm-corrected; restated 2026-11-28)

The numbers, cells, rows and tests are fixed in the stage-3 plan before any learned data. The hypotheses below are the restated directions (`DEC-20261128-E-SCOPE`; the v2 text is in `DOC-20261123-E-SPEC-V2`).

**Binding rules are in the log, not here:** `PLAN-20261128-E-LEARNED`, `DEC-20261128-E-LEARNED-CHOICES`, `FIX-20261128-E-STEP-RULE` and `AMEND-20261128-E-LEARNED-EVAL` (2026-11-28). That amendment records, with reasons, where the binding rules depart from the text below:
- H-E1 uses absolute rules (innov_step < 0.5 × the law's, typ_row ≥ 0.5), not a band around B0;
- H-E2 reads the plan-TV contrast between block_seg and block_dec at matched n, not oos and ambiguity;
- the sentence "Learned plan_seq and block_dec show no next-action inconsistency excess" is dropped, because it contradicts P-E6;
- D(1) is exploratory;
- fixed floor rules replace Holm;
- every hypothesis must hold in all three J-core seeds.

- **H-E1 (restated: the mean model inherits B0's missing motion noise).** In the cells where B0 keeps less than 0.5 of the law's step-innovation variance, the learned mean arm's innov_step is within a band around B0's value fixed in the plan, and far below the law's 1. Its too-typical rate is at least B0's minus a margin.
  - v2's "±0.1 in dispersion ratio" is withdrawn: B0's ratio is 0.015–0.45, so an absolute band is meaningless.
- **H-E2 (kept, adapted).** Learned block_seg shows the order $\times$ anticipation failure at the $N$ where the oracle does (oos_row and ambiguity excess above floor at $N \le 2$ in F-core and J-core; at floor in J-no-anticipation). Learned plan_seq and block_dec show no next-action inconsistency excess.
- **H-E4 (kept).** In J-no-anticipation ($\lambda = 0$), the learned model invents no dependence of $C_h$ on $A_{h+1}$ (leak test).
- **H-E3 (dropped).** The lean settings have no $\tau$ variation and no context-noise arms, and block_dec's calibration error is zero by construction for exact oracles.
- **Existing-fix arms (new, from stage 1).** The diag and adpm arms over-disperse motion steps by at least 3× and put most rows out of support where their oracle optima do, while their decision calibration excess is at most half of the mean arm's in plan_seq N = 4.

Every readout is one-sided per failure direction, and every level-matching claim is tested only where the predicted effect exceeds 2 × floor (lessons from D).

## 11. Closed-form analysis before predictions (E0-S analogue)

- **Pre-pose separation at each noise level:** the Mahalanobis distance between next-action modes of the noised transition block, per sampler path. This sets $N^*$ for P-E1 and P-E6 before any oracle run.
- **Anticipation information:** $I(C_h[11:16]; A_{h+1} \mid \text{past}, A_h, u_h, C_h[1:10])$ and its value at each noise level $t$ along each sampler's path, by Monte Carlo with exact mixture densities and a reported MC error. Under F at $\lambda = 0$ it is exactly 0.
- **Dispersion ratios** of $(\Delta, \Upsilon)$ and $r$ under B0 at each $N$, from Gaussian algebra per plan, as in D.
- **Predicted calibration error** per $\tau$ and $N$ (5-way formula).
- **Under J:** the strength of the future-factor tilt on each block (how far the block's conditional is from Gaussian).

## 12. Phases (each needs approval; all compute on the cluster, none on the laptop)

| Phase | Content | Compute (estimate) |
|:--|:--|:--|
| 0 | approve this spec | — |
| 1 | generator (both laws), calibration to §5.4, splits for every setting, audit, figures, data report | ~2–8 CPU-h, or under 1 GPU-h if J's acceptance is low (at 1% acceptance, ~4 × 10⁷ linear-simulation proposals for 415,000 rows per J setting; J-weak may be near 1/142) |
| 2 | oracles, exactness tests, metrics, floors, samplers, gate | timing measured first; likely 10–50× D per cell |
| 3 | E0-S analogue, then predictions logged with numbers, then oracle experiments | sized from Phase-2 timing |
| 4 | learned models after the oracle results. Re-scoped 2026-11-28: stage 1 oracle grid (done), stage 2 report (done), stage 3 learned phase | to approve after the J-core GPU profile (submitted 2026-11-28) |

## 13. Limits

- Linear-Gaussian motion given the plan, with probit choices, keeps every oracle exact. It limits generality: no contact-rich or non-Gaussian dynamics (contact and holding switch by step index, not by geometry), and no high-dimensional observations.
- Law F is a forward process: the action is chosen before the motion that anticipates it, and the anticipation exists in token order. Law J is a joint law with no forward simulator. E can compare them because one knob (β) separates them.
- Law J's coupling is one specific mechanism (the proximity of the prepared arm). Other joint mechanisms, such as a non-uniform plan prior, are not covered.
- E cannot show that results transfer to real robot data. It can show which sampler and denoiser properties are necessary even in a case where everything is known.

## 14. Changes from v1 (review `REV-20261123-E-SPEC`)

| v1 | v2 | Review finding |
|:--|:--|:--|
| One "joint law" sampled by rejection, target acceptance $\ge 1\%$ | Two laws: F ($\beta = 0$, exact ancestral, acceptance 1; rejection only as a test) and J ($\beta > 0$, proximity term, exact rejection, target $\ge 1\%$) | 1 (acceptance is exactly $1/142$ under v1) |
| "More steps cannot help" (§7); P-E1 "does not fade with $N$" | Blending expected at small $N$ and fades; P-E1 at $N \le N^*$ from §11 | 2 |
| $I(C_h; A_{h+1} \mid \text{past})$ | $I(C_h[11:16]; A_{h+1} \mid \text{past}, A_h, u_h, C_h[1:10])$; decision-aligned block-AR added | 3 |
| Align 3 steps, $k = 0.15, \gamma_d = 0.40$ | Align 4 steps, act 6 steps, $k$ and $\gamma_d$ from T4 (reference: double pole 0.3), $k$ scales with mass | 4, 9 |
| P-E3 "vanishes in no-feedback"; "earlier state" ambiguous | Reference defined at the decision point; tested where blending is absent | 5 |
| Grammar violations "must be 0" | Reported metric with a stop rule and a grammar-masked variant | 6 |
| Closed form $\le 2$ constraints, GHK otherwise, also for stored values | Stored values by 1-D quadrature; correlated within-decision noise; new tilt module | 7 |
| Pre-pose mismatch and between-modes share, frame unstated | Object-relative $(p - q, w)$; law-posterior consistency, cross-entropy and ambiguity share | 8 |
| P-E4 without metric or tuning rule; P-E2 over all $\gamma$ | Metric, rung and tuning rule named; $\gamma \in [1, 4]$ | 10 |
| "0.3–0.6" separation; neutral = REACH pre-pose | 0.3–1.25; neutral $(0, 0.9)$ distinct; T3 as 4–8 Mahalanobis SD | 8c, 11 |
| null / no-feedback with state-dependent amounts | independent / open-loop with state-free amounts; T6 per setting | 12 |
| T2 "(0.1, 0.9)"; sharp and soft fixed | $\max < 0.9$; sharp and soft relative to $\tau_0$ | 13 |
| $U_1/U_2$ columns; "closed"; update order; holding steps; $q^s, q^e$ | $u_{h,1}, u_{h,2}$; $w_{\text{grip}}$; explicit step order; holding by step; defined indices | 14 |
| float32 probabilities; "C and D showed" | float64 log factors; C only (W5) | 15 |
| — | Lean settings: F-core only on the F side (9 settings); GRASP keeps its pre-shape 1.2 during align and closes only in act | user and implementation, 2026-11-23 |
| — | User decisions after the v2 draft: T7 at 30–50% for J-core; J-weak (10–20%) and J-strong (60–80%) added as the extremes of a coupling sweep; T5 made a cost guard; GPU generation allowed | user, 2026-11-23 |

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-3-of-3.md
