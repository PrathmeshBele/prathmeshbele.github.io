> Plain text version of "Dataset E: Action Plans with Amounts and Anticipatory Motion", part 2 of 5. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-3-of-5.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_MILESTONE_REPORT.html)

### 3.1 The posterior given one plan

Fix a plan $a$ that matches the revealed actions. The noisy tokens are a linear function of $x$ plus independent Gaussian noise, and $x \mid a$ is Gaussian, so $x \mid (x_t, a)$ without the choice factors is Gaussian too (`group_law`, `row_posterior`). Call it $\mathcal N(m_a, C_a)$.

The choice factors then **tilt** it. Each "action $k$ beats action $j$" event is $V_k - V_j + \tau(e_k - e_j) > 0$, which is linear in $(x, e)$ (`choice_constraints`). So

$$p(x \mid x_t, a) \;\propto\; \mathcal N(x;\ m_a, C_a)\; \Pr\big(L_a x + \tau\, D e > c_a \ \text{componentwise}\big),$$

an orthant probability of a Gaussian (3 constraints per free decision, up to 12 per row). It is computed by randomised quasi-Monte Carlo with the GHK method (`orthant_ghk`; 1,024 points meet the pre-registered precision). The tilted mean and covariance follow from Stein identities.

### 3.2 The mixture over plans

The oracle weighs every consistent plan by its evidence, the Gaussian likelihood of the noisy tokens times the tilt probability, and prunes plans more than 40 nats behind:

$$w_a(x_t) \;\propto\; \pi(a)\;\mathcal N\big(x_t;\ \text{its mean and covariance under } a\big)\; \Pr(\text{choices} \mid x_t, a), \qquad \mathbb E[x \mid x_t] = \sum_a w_a\, \mathbb E[x \mid x_t, a].$$

### 3.3 The ladder of rungs

| Rung | $\hat x_0$ used by the step |
| :--- | :--- |
| **B0** | the posterior mean $\mathbb E[x \mid x_t]$: what a squared-error network learns |
| **B1** | a draw from one Gaussian with the posterior's exact mean and covariance: the best any Gaussian covariance head could do |
| B1-diag / B1-iso / B1-adpm | B1 with its covariance replaced by its diagonal / one variance per row and noise group / Analytic-DPM's data-averaged scalar per call (§5.5) |
| **B2** | a plan drawn by its weight, then that plan's mean |
| **B2c** | a plan drawn by its weight, then a draw from that plan's (tilted) Gaussian |
| **B3** | an exact posterior sample: the sampler is exact at any N |

### 3.4 Can the oracle be trusted?

Each cluster job ran the Dataset E tests first (48 to 133 tests as the phases grew). The pre-registered exactness check **X** passed: B3's whole-row log-density matches the reference within ±0.04 nats in every setting, and B3 passes the gate through every sampler in all four settings ([oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) §3.1).

---

## 4. How we measure

All metrics are in `evaluation/sequence_metrics_e.py`; per-row quantities come from `row_quantities` and set metrics from `evaluate`.

**Motion noise (innov_step).** Given a row and its plan, the map from the hidden standard-normal draws to the row is affine and triangular in time. So every draw can be **recovered exactly** as a residual divided by its scale (`innovations`). The metric is their mean square,

$$\text{innov\_step} = \frac{1}{n\,T\,5}\sum_{i=1}^{n}\sum_{t=1}^{T}\sum_{c=1}^{5} \hat\xi_{i,t,c}^{\,2},$$

which is 1 for law rows (measured 0.997–1.002). A sampler that smooths the motion gives less than 1; one that adds jitter gives more. Because the object's noise scale is 0.005, an error of 0.005 in an object position already counts as one whole unit.

**Row log-density, impossible and too-smooth rows.** For each row the exact law log-density (`law_log_density`), $\log \mathcal N_a(x) + \sum_h \log P(a_h \mid \cdot)$. Against the law's own 0.1% and 99.9% quantiles, **oos_row** is the share below (nearly impossible; rows stopped by a grammar violation count here too) and **typ_row** the share above (too smooth to be real). Law rows give about 0.001 for each.

**Plan TV.** $\tfrac12 \sum_a \lvert \hat f_a - f_a \rvert$ over the 142 plans. At 1,000 rows, true law rows already give about 0.07–0.15 (the floor), because there are many rare plans.

**Decision metrics,** per decision $e$:
- **calibration error** (cal_e): do the actions taken match the law's probabilities given the generated history up to the decision point? (Equal-count binning, one-vs-rest, averaged over actions.)
- **next-action inconsistency** (nac_e): the share of rows whose generated action is not the law's most likely one given every token before it (including the anticipating transition);
- **ambiguity** (amb_e): the share where the law's best next action has probability below 0.9.

**Floors and null-calibrated gates.** Every metric is compared with the spread that true law rows show at the same row count. Pass rules are set on repeated draws of law rows, as in D.

**A trap worth knowing:** "calibrated given the generated past" does not mean "right plan distribution". block_dec decides each action from exactly the right conditional given what it generated, so its calibration is perfect by construction. But if the generated motion is too smooth, the states it decides from are wrong, and the plan frequencies drift (§5.2).

---

## 5. The oracle phase: what a perfect network does

Every oracle result was pre-registered before the data existed (`PLAN-20261126-E-ORACLE`, `PLAN-20261128-E-STEP4B`); verdicts come only from the verdict scripts (`dataset_e_oracle_verdicts.py`, `dataset_e_step4b_verdicts.py`). The oracle grid had 268 cells (37.5 CPU task-hours); stage 1 added 62. The [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) has every table, with evidence labels.

### 5.1 The posterior-mean step loses the motion noise

**Why, in one line of algebra** (`b0_variance_map`). Take a Gaussian target $\mathcal N(\mu, C)$ with eigenvalues $\lambda$. The B0 step's clean estimate is linear in the noisy input,

$$\hat x_0 = \mu + A_t\,(x_t - \alpha_t \mu), \qquad A_t = \alpha_t C\,(\alpha_t^2 C + \sigma_t^2 I)^{-1},$$

so along each eigen-direction the sampler's output variance follows a scalar recursion, starting from $v = 1$ at $t = 1$:

$$v \;\leftarrow\; \Big(a_{t,s} + b_{t,s}\,\frac{\alpha_t \lambda}{\alpha_t^2\lambda + \sigma_t^2}\Big)^2 v \;+\; c_{t,s}^2,$$

with $a_{t,s}$ (on $x_t$) and $b_{t,s}$ (on $\hat x_0$) as in §2.2. (Corrected on 2 December after an external review: earlier versions of this report had the two coefficients swapped in this line. The code was always right; `b0_variance_map` names them the other way round, $a$ on $\hat x_0$ and $b$ on $x_t$, so no number changes.)

An exact posterior *sample* would end at $v = \lambda$. B0 ends below it, and much further below for small $\lambda$: a direction is only "seen" once $\sigma_t^2$ falls to the size of $\lambda$, and with a few coarse steps that happens only at the very last step, which has no noise left to inject. The motion's step noise is tiny next to the standardised scale (that is what $\sigma_q = 0.005$ means), so these are exactly the small-$\lambda$ directions.

**Predicted** (closed form per plan, [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) §3.2): B0 keeps 0.000 / 0.015 / about 0.05 / 0.10 / 0.17 / 0.27 of the law's step-innovation variance at N = 1 / 2 / 4 / 8 / 16 / 32.

**Measured on the oracle grid:** at up to 84 calls per row, no B0 cell with a resolved plan keeps more than 0.452; the block orders keep at most 0.18. Every row is too smooth (whole-row log-density 99–190 nats above the law in cells with under 5% grammar violations). B2c restores it in all 40 of its cells (0.996–1.005; typ_row ≤ 0.004).

![Motion noise against calls, J-core](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig74_motion_noise.png)

**Figure E6. How much motion noise each reverse step keeps, J-core** (log scales; law = 1). Blue: oracle B0, rising slowly with calls but far below 1. Green: B2c and B1 (hollow) at 1. Orange: the trained network's mean (§6). Pink and yellow: the variance fixes (§5.5, §6.4), far above 1. The joint B0 point at 1 call (about 90) is not law-like noise: there the plan is not yet decided when the motion is drawn, so the recovered "draws" measure misfit to the final plan. (`fig74_motion_noise`)

![Row log-density](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig73_row_density.png)

**Figure E7. How law-like the generated rows are.** Left: the whole-row log-density of law rows (grey), B1 and B2c (green, on top of the law), B0 (blue) and the network mean (orange). B0 and the network sit far to the right: too smooth to be real. Right (note the different scale, in thousands of nats): the per-coordinate variance fixes put every row tens of thousands of nats below the law's 0.1% line.

### 5.2 Sampler order at matched cost

All B0, J-core, budgets 9–84 calls per row ([oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) §3.3):
- **Consistency:** joint, plan_seq and block_dec never pick a next action the law would call inconsistent, at any budget, under F or J. Only block_seg does (N ≤ 4).
- **Low budgets (9–24 calls) trade two errors.** block_dec is calibrated given its own past (by construction) but gets the plan frequencies wrong: plan TV 0.51 / 0.25 / 0.18 at N = 1 / 2 / 4, against a floor (q95) of 0.139. plan_seq gets the plan frequencies right (it draws the plan first, exactly) but its decisions are miscalibrated given its too-smooth motion.
- **High budgets (44–84 calls):** calibration and plan TV reach the floor for joint, plan_seq and block_dec. joint and plan_seq keep 2.5–3.2 times more motion noise than the block orders.
- **plan_first** is beaten by plan_seq at every matched budget.
- **Law F against law J** (prediction P-E6, held): block_dec and plan_seq consistency does not depend on the law. J's extra tilt on a decision-aligned block is small (0.12–0.19 nats SD), so the lean settings cannot tell the two laws apart here.

### 5.3 Order × anticipation: drawing the preparation before the decision

The pre-registered prediction (P-E1) expected block_seg's mean step to *blend* the next-action modes at small N, producing inconsistent rows in a narrow window. **It failed in all four settings**, in an instructive way: with five actions and unequal covariances, the blended mean sits closest to one mode. So block_seg **collapses** onto one next action instead of producing inconsistent rows.

![Plan collapse](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig77_plan_collapse.png)

**Figure E8. Plan shares in J-core with one step per block.** Law rows spread over many plans. B0 in block_seg puts 95% of rows on one plan (PUSH > REACH > REACH > REACH); plan TV 0.94 (F-core 0.75, open-loop 0.98). B1 spreads them, but onto the wrong plans. B2c, which draws the plan before the motion, matches the law. The trained network in block_seg collapses too (81% on one plan; plan TV 0.89–0.92 over the three J-core seeds, every row impossible). In block_dec, where each transition follows its action, the network does not collapse: its plans spread out. They are still not the law's (plan TV 0.51–0.52, the same as B0's 0.51), for the reason of §5.2: one step per block gives too-smooth states to decide from. (`fig77_plan_collapse`)

**Exact B1 in block_seg** (stage 1, prediction P-4B-4 held): the one Gaussian bridges the next-action modes, so rows land *between* pre-poses:

| B1 in block_seg | F-core | J-core | open-loop |
| :--- | :--- | :--- | :--- |
| impossible rows at N = 1 / 2 / 4 / 8 | 0.52 / 0.13 / 0.01 / 0.00 | 0.70 / 0.24 / 0.02 / 0.00 | 0.69 / 0.46 / 0.12 / 0.01 |
| plan TV at N = 1 (B2c) | 0.39 (0.05) | 0.53 (0.06) | 0.60 (0.08) |

**The control is clean:** J-no-anticipation, the same sampler without anticipation, has 0.1% impossible rows, plan TV 0.037 and law-like amounts at N = 1. The error fades by N = 8, consistent with the next-action modes separating at noise times of about 0.5–0.7. **No single Gaussian per call removes it at N ≤ 4; it belongs to the order.** (With 8 steps per block the modes separate in time and even the one-Gaussian step recovers.) This is the hybrid-specific failure of E: continuous tokens that anticipate a discrete choice must not be finished before that choice.

### 5.4 What a correctly shaped Gaussian can do

- **Exact B1 restores the motion noise wherever each call's posterior has one main mode** (plan_seq, block_dec, block_seg at N = 8, joint at N ≥ 8): motion noise 0.997–1.006, amounts 0.97–1.09, too-smooth rows ≤ 0.004, against B0's 0.00–0.23 and 0.97–1.00. In closed form, exact B1 reproduces each plan's Gaussian at any N.
- **B1 matches B2c's distribution** at plan_seq N = 4 in all four settings, and B1 + block_dec is an exact sampler at N = 1, 2 and 4 in F-core and open-loop (P-4B-1, P-4B-2 held).
- **joint with γ = 1** keeps a separate discrete error at small N, even with B1: 3.9–6.9% grammar violations at N = 4, because several actions unmask at once from their marginals.

**Where the missing structure sits** (closed form, [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) §3.5): plan-independent covariance shapes (diagonal, isotropic, low rank, law-average, prior precision) all over-disperse the steps. Shapes that use the plan's own basis, or an autoregressive factor over about two earlier steps plus a few anchors, give 1.00–1.04. So the right covariance is **local in time and depends on the plan**. This is recorded as a diagnosis, not as a proposed method.

### 5.5 Diagonal and isotropic variance analogues, at their best

Three ways of giving the reverse step a variance, modelled on published fixes, each at its exact-mean optimum inside E's own parameterisation and schedule. They are analogues: they use the covariance shape of each fix with oracle moments, not the published training objectives, schedules, bounds or solvers (definitions checked against the papers, `LIT-20261128-E-VARIANCE`):
- **B1-diag**: the exact posterior's diagonal, the optimum shared by Improved DDPM's learned variance (with the variance left unconstrained), SN-DPM and NPR-DPM;
- **B1-iso**: one variance per row and noise-time group (a simple baseline, not a published method);
- **B1-adpm**: Analytic-DPM generalised to per-token noise times: one data-averaged scalar per noise-time group and call (`analytic_dpm_table`).

**Result (P-4B-5 and P-4B-6 held):** in F-core and J-core at plan_seq N = 4, 20 and block_dec N = 2, **every row is impossible** (oos_row 1.000 in all 18 cells) and the motion steps are over-dispersed **8.9–339 times**. Yet B1-diag's decision calibration is within law noise (0.015 / 0.017, against B0's 0.050 / 0.063). A decision-only evaluation would call these fixes a success.

**Why:** positions *integrate* steps. The posterior covariance of the motion is strongly correlated along time; independent noise per coordinate is small in each position but huge relative to the 0.005-sized step increments. Real motion noise lives in the increments, not in the positions. Per-row adaptivity buys nothing either (adpm and iso agree within 0.1–3%), because given the plan the posterior covariance does not depend on the noisy values.

### 5.6 Oracle-phase verdicts at a glance

| Prediction | Verdict | In plain words |
| :--- | :--- | :--- |
| X (B3 exactness) | holds | the oracle is exact |
| P-E1 (blending window) | fails | collapse instead of inconsistency; the window is wider than predicted |
| P-E3 (calibration) | fails (part c only) | under open-loop, calibration ends up testing plan frequencies |
| P-E4 (matched calls) | fails | the dispersion order flips at 2 of 20 budget pairs |
| P-E5 (ladder) | fails (part a only) | a floor's null was mis-scaled; no sampler error found |
| P-E6 (F against J) | holds | consistency does not depend on the law |
| P-E7 (dispersion algebra) | fails | the per-plan algebra assumed the plan was already decided |
| P-4B-1 to P-4B-6, D-adpm (stage 1) | all hold | |

The common cause of the failures: the per-plan algebra is accurate to within 3% wherever one plan is live when the motion is drawn, and it fails where none is yet.

---

## 6. The learned phase: what a trained network does

The [learned-phase report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md) has every table. In short: train the usual way, read four arms from each network, run them through the same samplers and exact metrics, and test four hypotheses fixed in advance.

### 6.1 The network and its training

- **Network** (`SequenceTransformerE`): a bidirectional Transformer over 81 tokens (77 continuous, 4 actions), width 256, 8 layers, 9.78 M parameters. Each token carries its own noise time through AdaLN-Zero. The motion output is preconditioned as $\hat x_0 = \alpha_t x_t + \sigma_t F_\theta(x_t)$, so a clean token is returned exactly. A small **variance head** outputs a log-variance per coordinate, with its gradient stopped so it cannot change the mean.
- **Training patterns** (`PatternSampler`): each training row is noised in one of five ways that match how the samplers call the network: joint 35%, independent per-token 20%, plan_seq 20%, block_seg 12.5%, block_dec 12.5%.
- **Loss** (`sequence_loss`): squared error on the noisy motion coordinates, weighted by $1/\sigma_t^2$; cross-entropy on the masked actions; and a Gaussian negative log-likelihood for the variance head on the detached residual. With $\mathcal N$ the noisy coordinates, $\mathcal M$ the masked actions, $v_j$ the head's variance and sg stop-gradient:

  $$\mathcal L = \frac{1}{|\mathcal N|}\sum_{j \in \mathcal N} \frac{(\hat x_{0,j} - x_{0,j})^2}{\sigma_{t_j}^2} \;-\; \frac{1}{|\mathcal M|}\sum_{h \in \mathcal M} \log \hat p_h(a_h) \;+\; \frac{1}{|\mathcal N|}\sum_{j \in \mathcal N} \frac12\Big[\frac{(\mathrm{sg}(\hat x_{0,j}) - x_{0,j})^2}{v_j} + \log v_j\Big].$$

  Any positive weight in the first term has the B0 posterior mean as its optimum.
- **Recipe** (`train`): fresh exact rows from a rolling 1 M-row pool, AdamW at $3 \times 10^{-4}$ with warm-up and cosine decay, full float32, EMA with decay 0.9999 *and warm-up* (Dataset B's lesson), 100,000 steps (fixed by a pre-registered pilot rule). Six runs: J-core seeds 0–2, F-core, J-no-anticipation, open-loop.

![Training curves](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig78_training.png)

**Figure E9. Holdout losses of the six networks.** Flat by the end: the EMA holdout loss improved by only 0.01–0.10% between 70k and 100k steps. The three J-core seeds lie on top of each other.

### 6.2 The four arms, and how they were scored

From each network, four ways of producing $\hat x_0$ (`LearnedDenoiserE`):
- **mean_raw / mean_ema**: the network's mean, with raw or EMA weights (the learned B0);
- **diag**: the mean plus a draw from the variance head (the learned B1-diag);
- **adpm**: the mean plus Analytic-DPM's scalar per call, estimated from the network's errors on held-out rows (the learned B1-adpm).

Samplers: joint (N = 4, 8, 24), plan_seq (4, 20), block_dec and block_seg (1, 2, 4, 8). Arms of a cell share their sampler seed. Before any sample existed, a Claude–Gemini review found 11 problems in the evaluation code and rules; they were fixed in a binding amendment, which openly records that it was written after the runs were submitted (`AMEND-20261128-E-LEARNED-EVAL`).

### 6.3 The four hypotheses

| Hypothesis | Rule (fixed in advance) | Verdict | What happened |
| :--- | :--- | :--- | :--- |
| **H-E1**: the mean model loses the motion noise like B0 | motion noise < 0.5 × law; too-smooth share ≥ 0.5 in plan_seq and block_dec | **fails** (27 of 96 checks) | Holds in all 60 checks where the network is accurate (motion noise ≤ 0.48, typ_row ≥ 0.95). Fails in the coarsest cells, where the network's own error adds jitter |
| **H-E2**: the order × anticipation error appears | $D(2) \ge 0.10$ in every anticipating setting, near 0 in the control | **fails** (1 of 12) | Present everywhere with anticipation, absent in the control, but smaller than the oracle's; one arm reached 0.089 |
| **H-E4**: no invented anticipation where the law has none | learned rows not more decisive than B0's | **fails** (2–3 of 12 tests) | One coarse decisiveness measure moved; the measures that check the generated action did not; a direct test finds no leak |
| **H-FIX**: the variance fixes over-disperse motion but halve the calibration error | ≥ 3× motion noise; calibration ≤ ½ of the mean model's | **fails** (adpm calibration, J-core) | Over-dispersion 9–327×, every row impossible; diag halves the calibration error, adpm only to 0.505–0.57 |

**H-E1 in detail.** Where the network gets enough calls (joint N = 8, 24; plan_seq N = 4, 20; block_dec N = 4), it **reproduces B0's failure in all six runs**. Figure E7 shows the same picture as for B0: network rows too smooth (median log-density 1,162 against the law's 1,005 at plan_seq N = 4). With one or two calls per block (block_dec N = 1–2, joint N = 4), the network's rows carry 0.4–1.5 times the law's motion noise, where B0 has about 0:

| Cell (EMA) | motion noise: network / B0 | impossible rows: network / B0 |
| :--- | :--- | :--- |
| J-core seed 0, joint N = 4 | 1.06 / 0.07 | 0.18 / 0.07 |
| J-core seed 0, block_dec N = 1 | 0.73 / 0.00 | 0.02 / 0.00 |
| open-loop, block_dec N = 1 | 1.48 / 0.00 | 0.51 / 0.00 |

That is not the network "getting the noise right": the impossible-row share rises to as much as 51%, and the amounts' random draws stay near zero, so the "noise" is deterministic error in the network's prediction. The rule "below half the law's" could not tell these two cases apart.

**H-E2 in detail.** The contrast is $D(N) = \text{plan TV(block\_seg)} - \text{plan TV(block\_dec)}$ at matched row counts.

![Order x anticipation contrast](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig75_order_contrast.png)

**Figure E10. The order × anticipation contrast D(N), oracle B0 (blue) against the network's mean arms (orange).** With one step per block, the network shows the full oracle effect in every anticipating setting (J-core 0.37–0.41 against 0.43; open-loop 0.84 against 0.84). With two steps it is 39–77% of the oracle's. The control without anticipation stays within ±0.06 at every N. (`fig75_order_contrast`)

The network's D shrinks from both ends. Its block_dec gets *worse* than B0's, because its errors disturb the choices; its block_seg gets *better*, because the same errors break B0's tight collapse onto one plan.

**H-E4 in detail.** In J-no-anticipation the network could, in principle, make the motion lean towards the next action even though the law does not (a "leak"). At plan_seq N = 20, the ambiguity of the next action dropped below B0's by 0.05–0.09, breaking the rule. But ambiguity ignores *which* action was generated; the measures that check it (cross-entropy, inconsistency) did not move; and the diag and adpm arms, which only add random noise, showed the same drop. The learned motion had drifted slightly from B0's (log-density 4.8–7.2 nats lower), which alone can change ambiguity. A **direct test** (§6.5) settles it.

### 6.4 Diagonal and scalar variance fixes, learned

The diag and adpm arms repeat stage 1 with real networks: in all 24 cells of the test, 9–327 times the law's motion noise and every row impossible (Figures E6 and E7). On calibration at plan_seq N = 4, diag reaches 0.28–0.39 of the mean model's error (the rule was ≤ 0.5); adpm reaches 0.44 in F-core but 0.505 and 0.57 in J-core seeds 0 and 1. The amendment had warned the margin was tight: even the exact oracle version of adpm only reaches 0.43 there.

> End of part 2 of 5. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-3-of-5.md
