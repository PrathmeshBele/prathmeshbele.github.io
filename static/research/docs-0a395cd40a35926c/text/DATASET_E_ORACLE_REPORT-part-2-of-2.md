> Plain text version of "Dataset E Oracle-Phase Report: Action Plans with Amounts and Anticipatory Motion", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_ORACLE_REPORT.html)

## 7. Limits and open items

- **Sampler configuration (added 2026-11-29, `EXP-20261129-E-DDIM`).** Every sampler result here uses stochastic DDPM steps on a uniform time grid. That is the worst case of the configurations later checked in closed form (exact Gaussian mean, plan resolved): it keeps 0.17–0.18 of the motion noise at N = 16.
  - On a grid dense near t = 0, a second-order deterministic sampler (Heun) keeps 0.94–0.99 at 31 network calls.
  - At about 16 calls no tested configuration keeps more than about two thirds, and stochastic DDPM at most 0.48.
  - So the missing-motion-noise finding is specific to the low-NFE regime and to this sampler configuration. It does not hold for well-configured deterministic samplers at about 30 calls in that idealised case.
- **Oracle-exact, not learned.** Every result is for exact oracles. Whether a trained network shows them is stage 3's question.
- **One family of tasks.** Positions integrate steps, choices are probit in a few features, and there are four lean settings with H = 4. The size of the over-dispersion depends on the integrator.
- **The block_dec closed-form gap is resolved** (`EXP-20261128-E-UNTILTED`): it came from the closed form's target, not the sampler.
- **Pre-registration flaws on record:**
  - P-E5a's typ null was misscaled away from the law's value;
  - P-E1's two-mode surrogate scored the wrong quantity;
  - P-E7's per-plan algebra assumed a resolved plan.
- **Not done:** J-weak, J-strong, J-sharp, J-soft and the long horizon (data exist for the first four); the causal pyramid and partial cascade samplers; B2c-f.

## 8. The learned phase (stage 3): done

The learned phase was trained and evaluated on 2026-11-28/29. Its story, results and limits are in [`DATASET_E_LEARNED_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md), and its log entries are `EXP-20261129-E-LEARNED` and `EXP-20261129-E-FOLLOWUP`.
- **In short:** all four pre-registered hypotheses fail as written.
  - The trained mean model reproduces B0's missing motion noise wherever it is accurate. With 1–2 calls per block, its own error takes over.
  - The order × anticipation contrast appears, but at 39–77% of B0's size at N = 2.
  - A direct test finds no leak at λ = 0.
  - The coordinate-space variance fixes over-disperse motion 9–327×.
- **The design limit stated here held:** no arm learned the correct covariance, so the bridging of exact B1 was not testable with a network.

## 9. Masking against uniform action noise (oracle part, added 2026-12-01)

**Why.** Every result above hides a corrupted action behind a MASK token. The other common choice replaces it by a random action ("uniform" noise). The user plans to use either one later, so the full oracle grid was repeated with uniform noise. The plain-language story, with the learned part, is in the [milestone report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) §9; this section keeps the oracle tables.

**Where the numbers come from:**
- uniform cells: `outputs/dataset_e/oracle_uniform/<S>/<cell>.json`;
- row-bootstrap uncertainty of both kernels: `<cell>_boot.json` next to each cell;
- comparisons and verdicts: `outputs/dataset_e/uniform_full/verdicts.json`, from `python -m scripts.dataset_e_uniform_full_verdicts`.

The log entries are `PLAN-20261130-E-UNIFORM-FULL` (predictions), `AMEND-20261201-E-UNIFORM-NA` and `EXP-20261201-E-UNIFORM-FULL-ORACLE` / `EXP-20261201-E-UNIFORM-FULL`. A first 16-cell test came a day earlier (`EXP-20261130-E-UNIFORM`).

### 9.1 The two kinds of noise

At noise time $t$ an action is corrupted with probability $p = 1 - (1-t)^\gamma$ under both:

$$q_{\text{mask}}(a_t \mid a_0) = (1-p)\,\mathbf 1[a_t = a_0] + p\,\mathbf 1[a_t = \text{MASK}], \qquad q_{\text{unif}}(a_t \mid a_0) = (1-p)\,\mathbf 1[a_t = a_0] + \frac{p}{5}.$$

- **Under masking,** the oracle knows which actions are corrupted, and a revealed action stays fixed.
- **Under uniform noise,** every action looks real. The oracle weighs each plan by the likelihood of the observed actions, a factor $(1-p) + p/5$ for each match and $p/5$ for each mismatch (`uniform_token_log_lik`). Every action can still change at every step (`uniform_reverse_probs`).

**Same law by construction [D].** plan_seq, block_seg and block_dec take each action from fully noised to decided in one step. A fully noised uniform action carries no information, and the decided action is drawn from the same probabilities, so these three samplers have the same law under both kernels. They are the comparison's empirical null. joint and plan_first reveal actions over several steps and can differ.

### 9.2 Grid, gate and comparison rule

- **Grid:** all 67 cells per setting of `run_dataset_e_oracle.grid`, 268 in all, with the same rows, seeds and groups as the masking grid.
- **Gate XU2 [V]:** B3 under uniform noise through joint with $\gamma = 2$, N = 4, 25,000 rows. It passed in all four settings. For example, J-core whole-row log-density 1004.57 against 1004.59 (z = −0.13).
- **Rule [V]** (`dataset_e_kernel_compare.py`):
  - $d$ = uniform − masking per cell and key metric;
  - the SE is $\sqrt{\text{SEb}_u^2 + \text{SEb}_m^2}$ from a row bootstrap (B = 200, seeded per cell), with rates floored at $1/n$;
  - **similar** if the 90% CI lies inside ±Δ; **different** if the 95% CI excludes 0 and $|d| > Δ$, with the direction from which kernel is closer to the law's value; otherwise **indeterminate**;
  - margins Δ: viol 0.02; oos_row, typ_row and plan_tv 0.05; cal_mean 0.03; logscore_mean 0.10 nats; innov_step max(0.25 × law, 0.20 × max(|u|, |m|)).

### 9.3 Results

![Where the kernels agree](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig83_kernel_summary.png)

**Figure 83. Share of comparisons per verdict class, by group** (top: oracle; bottom: learned, see the [learned report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md) §11).

| Group (B0 unless stated) | Comparisons | Similar | Indeterminate | Masking closer | Uniform closer |
|:--|--:|--:|--:|--:|--:|
| plan_seq, block_seg, block_dec (same law) | 1,118 | 1,107 | 11 | 0 | 0 |
| joint_g1 B2 and B2c | 168 | 166 | 2 | 0 | 0 |
| joint N ≥ 14, plan_first N ≥ 22 | 252 | 242 | 10 | 0 | 0 |
| joint N ≤ 9, plan_first N ≤ 12 | 336 | 206 | 37 | 56 | 37 |

All 93 differences are at N ≤ 12, in joint_g1 (45), joint_g2 (17) and plan_first (31). Each cell below shows uniform / masking; (u) = "different", uniform closer to the law; (m) = "different", masking closer; ? = indeterminate; no mark = similar.

**joint_g1, share of rows with a grammar violation (viol):**

| N | F-core | J-core | J-no-anticipation | open-loop |
|--:|--|--|--|--|
| 1 | 0.716 / 0.726 ? | 0.628 / 0.611 ? | 0.737 / 0.730 ? | 0.731 / 0.731 |
| 2 | 0.031 / 0.235 (u) | 0.054 / 0.198 (u) | 0.044 / 0.245 (u) | 0.151 / 0.269 (u) |
| 4 | 0.000 / 0.072 (u) | 0.000 / 0.069 (u) | 0.000 / 0.086 (u) | 0.001 / 0.091 (u) |
| 8 | 0.000 / 0.028 (u) | 0.000 / 0.024 (u) | 0.000 / 0.026 (u) | 0.000 / 0.032 (u) |
| 24 | 0.000 / 0.008 | 0.000 / 0.007 | 0.000 / 0.005 | 0.000 / 0.008 |

**joint_g1, plan TV:**

| N | F-core | J-core | J-no-anticipation | open-loop |
|--:|--|--|--|--|
| 1 | 0.268 / 0.291 | 0.422 / 0.421 | 0.256 / 0.259 | 0.318 / 0.324 |
| 2 | 0.614 / 0.356 (m) | 0.814 / 0.504 (m) | 0.550 / 0.291 (m) | 0.788 / 0.444 (m) |
| 4 | 0.396 / 0.279 (m) | 0.415 / 0.307 (m) | 0.321 / 0.216 (m) | 0.344 / 0.277 (m) |
| 8 | 0.228 / 0.194 ? | 0.249 / 0.204 ? | 0.178 / 0.160 | 0.222 / 0.201 |
| 24 | 0.127 / 0.118 | 0.121 / 0.128 | 0.089 / 0.074 | 0.177 / 0.153 ? |

![joint trade-off](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig84_kernel_joint.png)

**Figure 84. joint_g1 under both kernels:** viol (top) and plan TV minus the law-row floor mean at the cell's row count (bottom); lines are oracle B0, diamonds the learned mean (EMA).

- **The joint trade-off [V, P].** At N = 2–8, uniform removes most grammar violations, but its plan frequencies are further from the law at N = 2–4.
  - joint_g2 shows the same pattern: plan TV at N = 2 is 0.56–0.81 against 0.40–0.68.
  - At N = 2 the motion noise is also further from 1 under uniform (J-core 4.40 against 1.36). As with joint B0 at small N (§3.2), this is not law-like noise: the plan is not settled when the motion is drawn.
  - A likely reason for the drop in violations, not tested separately: masking can reveal several actions in the same step, each from its marginal, and never revises them; under uniform noise every action stays open until the last step.

**plan_first, viol:**

| N | F-core | J-core | J-no-anticipation | open-loop |
|--:|--|--|--|--|
| 2 | 0.462 / 0.402 (m) | 0.454 / 0.345 (m) | 0.482 / 0.406 (m) | 0.533 / 0.446 (m) |
| 4 | 0.249 / 0.198 (m) | 0.272 / 0.182 (m) | 0.238 / 0.195 (m) | 0.295 / 0.214 (m) |
| 7 | 0.127 / 0.120 ? | 0.130 / 0.107 ? | 0.096 / 0.126 (u) | 0.216 / 0.135 (m) |
| 12 | 0.071 / 0.066 ? | 0.086 / 0.056 (m) | 0.047 / 0.056 ? | 0.108 / 0.093 ? |
| 22 | 0.025 / 0.037 ? | 0.032 / 0.037 | 0.030 / 0.042 ? | 0.061 / 0.042 ? |
| 42 | 0.013 / 0.024 ? | 0.023 / 0.023 | 0.011 / 0.021 | 0.026 / 0.028 |

![plan_first](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig85_kernel_plan_first.png)

**Figure 85. plan_first viol under both kernels,** oracle B0 (lines) and the learned mean, EMA weights (diamonds).

- **plan_first [V, P].** Uniform is worse at N = 2 and 4 in every setting, on both viol and plan TV (plan TV at N = 2: 0.15–0.29 against 0.10–0.24).
  - In J-no-anticipation it is lower at every N ≥ 7. The N = 7 cell is "different, better" (z ≈ −2.1), which is O-2's one violation.
  - The other settings go the other way at N = 7 (open-loop 0.216 against 0.135, "different, worse").
  - The confirmation run of §9.5, with 10,000 fresh rows per cell, found the J-no-anticipation effect real but small (D̄ = −0.013) and **not** specific to that setting: F-core shares a smaller version, and J-core and open-loop go the other way.

### 9.4 Verdicts

| Prediction | Verdict | Detail |
|:--|:--|:--|
| O-1: same_law cells except block_seg N = 2 (seen in the first test), "different" ≤ 2% and "similar" ≥ 90% of the powered comparisons (those whose 90% half-width is below Δ) | **INCOMPLETE as written; HOLDS** under `AMEND-20261201-E-UNIFORM-NA` | 0 of 1,090 different; 1,079 of 1,089 powered similar; 2 n/a (F-core block_seg N1 has no free decision 3, so cal_mean and logscore_mean do not exist; the amendment is post hoc for O-1). The table in §9.3 counts 1,118 because it includes block_seg N = 2 |
| O-2: new joint and plan_first B0 cells, no unexpected direction | **FAILS** | 1 of 132 checks: J-no-anticipation plan_first N7 viol, uniform closer (0.096 against 0.126; d −0.030, SE 0.0145) |
| O-3: joint_g1 B2c at N = 4, 8, 24, no "different" | **HOLDS** | 0 of 84 |
| O-4: XU2 passes | **HOLDS** | all 4 settings |

**Sensitivity [X].** The 39 open-loop logscore_mean comparisons are exactly equal under both kernels (−ln 4, zero SE). Without them O-1 is 0 of 1,051 different and 99.05% similar.

**Reading [P].**
- With exact denoisers, the kind of action noise matters only for samplers that reveal actions gradually with few steps. There it is a trade-off, not a ranking. At moderate N, plan_first keeps a difference whose sign depends on the setting: about 1 point in uniform's favour in J-no-anticipation and F-core, 2–3 points against it on average in J-core and open-loop (up to 4.9 at N = 7) (§9.5).
- None of the oracle-phase findings (§3) depends on it:
  - B0's missing motion noise is the same in every one-step-action sampler (motion-noise comparisons there: all similar);
  - B2 and B2c are unchanged;
  - the order × anticipation cells (block_seg) have the same law.
- Gemini review: `REVIEW-20261201-E-UNIFORM-FULL-ORACLE`, 2 rounds, converged.

### 9.5 Confirmation run of the plan_first cells (added 2026-12-02)

**Why.** O-2's one violation, and L-2's, were J-no-anticipation plan_first cells where uniform noise gave fewer grammar violations, each borderline (z ≈ −2.1).

**Design [V].**
- Pre-registered as `PLAN-20261201-E-UNIFORM-CONFIRM`, with `AMEND-...-R1` and `-R2`, after a 3-round Gemini debate and before any data.
- Cells: oracle B0, plan_first (γ = 1), N ∈ {4, 7, 12, 22}, all four settings, both kernels.
- Rows: 2 chunks × 5,000 **fresh** rows per cell. Each chunk has its own seed and its own QMC scramble seed.
- Speed-up: while the motion is still pure noise, the oracle computes each distinct action pattern once for the whole 5,000-row chunk (`DatasetEOracle(unobserved_chunk=...)`). A test shows it gives the same draws as the default. Measured cost: 12.8 CPU-hours (estimate 22).
- Primary test: J-no-anticipation's D̄ = mean d over N = 7, 12, 22, with classes A, B, C, R and M (`dataset_e_uniform_confirm_verdicts.py`).
- Results: `outputs/dataset_e/uniform_confirm/verdicts.json`, log entry `EXP-20261202-E-UNIFORM-CONFIRM`.

**viol, uniform / masking, d (SE) and verdict [V]** (10,000 rows per kernel and cell):

| Setting | N = 4 | N = 7 | N = 12 | N = 22 | D̄ over 7–22 (95% CI), class |
|:--|--|--|--|--|--|
| J-no-anticipation | 0.2340 / 0.2130, d +0.0210 (0.0059) **masking closer** | 0.1171 / 0.1246, d −0.0075 (0.0046) similar | 0.0567 / 0.0732, d −0.0165 (0.0035) indeterminate | 0.0234 / 0.0387, d −0.0153 (0.0025) similar | −0.0131 (−0.0172 to −0.0090), B |
| F-core | 0.2365 / 0.2036, d +0.0329 (0.0059) **masking closer** | 0.1222 / 0.1216, d +0.0006 (0.0046) similar | 0.0609 / 0.0698, d −0.0089 (0.0035) similar | 0.0279 / 0.0379, d −0.0100 (0.0025) similar | −0.0061 (−0.0102 to −0.0020), B |
| J-core | 0.2494 / 0.1830, d +0.0664 (0.0058) **masking closer** | 0.1428 / 0.1095, d +0.0333 (0.0047) **masking closer** | 0.0809 / 0.0644, d +0.0165 (0.0037) indeterminate | 0.0443 / 0.0344, d +0.0099 (0.0027) similar | +0.0199 (+0.0156 to +0.0242), R |
| open-loop | 0.3075 / 0.2315, d +0.0760 (0.0063) **masking closer** | 0.1813 / 0.1325, d +0.0488 (0.0051) **masking closer** | 0.1048 / 0.0848, d +0.0200 (0.0041) indeterminate (exactly at the margin) | 0.0544 / 0.0455, d +0.0089 (0.0031) similar | +0.0259 (+0.0211 to +0.0307), R |

**Predictions:**

| Prediction | Verdict | Detail |
|:--|:--|:--|
| P-C1: J-no-anticipation is class B, D̄ ∈ [−0.015, −0.005], d₇ ∈ (−0.02, 0) | **HOLDS** | D̄ = −0.0131; d₇ = −0.0075 (discovery −0.030) |
| P-C2: no significant uniform advantage in J-core, F-core and open-loop | **FAILS** | F-core D̄ = −0.0061 (CI −0.0102 to −0.0020) |
| P-C3: D̄(J-no-anticipation) − D̄(S) < 0 for S = J-core and open-loop | **HOLDS** | −0.033 (CI −0.039 to −0.027); −0.039 (CI −0.045 to −0.033) |

**Report only.**
- **Plan TV at 5,000 rows** (two chunks, no SEs; not comparable to 1,000-row values):

  | Setting | N4 | N7 | N12 | N22 | 5,000-row law-row floor mean |
  |:--|:--|:--|:--|:--|:--|
  | J-no-anticipation | 0.071 / 0.064 | 0.052 / 0.044 | 0.047 / 0.041 | 0.040 / 0.038 | 0.038 |
  | F-core | 0.110 / 0.074 | 0.082 / 0.059 | 0.060 / 0.053 | 0.054 / 0.042 | 0.046 |
  | J-core | 0.128 / 0.116 | 0.103 / 0.088 | 0.081 / 0.072 | 0.074 / 0.072 | 0.063 |
  | open-loop | 0.110 / 0.101 | 0.090 / 0.095 | 0.081 / 0.085 | 0.081 / 0.077 | 0.079 |

  Where uniform has fewer violations (J-no-anticipation and F-core), its plan TV is higher at every N.
- **Half-to-half checks:** max |z| 2.01 over 32 checks, and 1.76 where QMC is used.
- **Motion noise:** innov_step is equal between kernels within 0.7% in every cell.
- **QMC precision:** mc_rel_se_max is up to 0.080 (F-core), against 0.034 in the grid, because it is a maximum over many more evaluations. No instability is seen.

**Reading [P].**
- The J-no-anticipation effect is real but small, and not specific: it is about 1.3 points there and 0.6 in F-core, and reversed in J-core (+2.0) and open-loop (+2.6). At N = 4, uniform is worse everywhere.
- Descriptive pattern over four settings, not tested: the uniform advantage appears where the arm's preparing motion carries no information about the next action (F-core: the choice ignores the arm; J-no-anticipation: the arm waits at a neutral pose), and its size follows the predictability of the law's decisions (reference logscore_mean −0.363, −0.485, −0.928, −1.386).
- Gemini review: `REVIEW-20261202-E-UNIFORM-CONFIRM`, 2 rounds, converged.

> End of the document.
