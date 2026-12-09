> Plain text version of "Dataset E, Learned Phase: What a Trained Network Does with Action Plans and Anticipatory Motion", part 1 of 2. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-2-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_LEARNED_REPORT.html)

# Dataset E, Learned Phase: What a Trained Network Does with Action Plans and Anticipatory Motion

**Status: 2026-11-29; §11 added 2026-12-01 (the repeat with uniform action noise).** Stage 3 of Dataset E is trained and evaluated, and the exploratory follow-ups are done, including a per-call comparison of the network with the exact answer (§8). This report tells the story of the learned phase in plain words: what we asked, why, how we tested it, and what we found. The oracle phase that came before it, with exact samplers and no network, is in [`DATASET_E_ORACLE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md).

**Where the numbers come from:**
- Every number below comes from a stored result file made by committed code:
  - the learned cells: `outputs/dataset_e/learned_eval/<run>/cells/<cell>__<arm>.json`;
  - the verdicts: `outputs/dataset_e/learned_eval/verdicts.json`, from `scripts/dataset_e_learned_verdicts.py`;
  - the oracle values: `outputs/dataset_e/oracle/`.
- The research-log entries named in each section hold the full tables. The main one is `EXP-20261129-E-LEARNED`.

---

## 1. Summary

### Why we did this

The oracle phase found one big problem and one smaller one.
- **The big problem:** an exact posterior-mean step (called **B0**) loses almost all of the small random wiggle in the motion. We call this the **motion noise**: the step-to-step randomness of the arm and the object. B0 keeps only 0–28% of it.
- **The smaller problem:** when a sampler draws an arm movement *before* the action that movement is preparing for, few steps can collapse the plan. We call this the **order × anticipation** error.

Both were shown with exact oracles. A real model is a trained network, not an oracle, so the obvious next question was:

> **Does a network trained the usual way (mean-squared error for the motion, cross-entropy for the actions) behave like B0, and do the standard variance fixes help?**

### What we did, in one paragraph

We trained one Transformer per setting (6 runs: three seeds of J-core, plus F-core, J-no-anticipation and open-loop). Each was trained for 100,000 steps with the same recipe. From each network we read four **arms**, meaning four ways of taking a reverse step:
- the plain mean, with raw weights (mean_raw);
- the plain mean, with averaged (EMA) weights (mean_ema);
- the mean plus a learned per-coordinate variance (diag);
- the mean plus Analytic-DPM's single variance per step (adpm).

We ran every arm through the same samplers and cells as the oracle phase and scored them with the same exact metrics. Four hypotheses with numeric pass/fail rules were written down **before** any learned sample existed.

### What we found

| Question | Pre-registered rule | Verdict | In plain words |
|:--|:--|:--|:--|
| H-E1: does the mean model lose the motion noise like B0? | in every joint, plan_seq and block_dec N ≤ 4 cell: motion noise < 0.5 × the law's; in plan_seq and block_dec also too-typical share ≥ 0.5 | **fails** (27 of 96 checks) | Yes wherever the network is accurate. In the coarsest cells (1–2 calls per block, or 4 joint steps) the network's own error adds jitter, partly impossible jitter, so the rule fails there |
| H-E2: does the order × anticipation error appear? | block_seg minus block_dec plan error ≥ 0.10 at N = 2; near 0 without anticipation | **fails** (1 of 12 checks) | It appears in every setting with anticipation and not in the control, but at about half to three quarters of the oracle's size. One arm in one run fell just short (0.089) |
| H-E4: does the network invent a link from motion to the next action where the law has none? | learned rows not more decisive than B0's | **fails** (2–3 of 12 tests) | One decisiveness measure drops; the action-aware ones do not. A direct follow-up test finds no leak (§6.3, §8) |
| H-FIX: do the standard variance fixes over-disperse motion yet fix the action calibration? | ≥ 3× the motion noise; calibration error ≤ half the mean model's | **fails** (clause b, adpm, J-core) | Over-dispersion: yes, 9–327×, every row impossible. Calibration: diag halves the error; adpm improves it less than predicted in J-core |

**The one-sentence result:** a trained network reproduces the oracle's missing-noise failure wherever it is accurate. In the few-call regime its own error takes over, and none of the standard fixes gives law-like motion.

**A caveat found afterwards** (`EXP-20261129-E-DDIM`, §10): all of E's samplers use stochastic steps on a uniform time grid. In an exact closed-form check, a second-order deterministic sampler on a grid dense near t = 0 keeps 94–99% of the motion noise at about 31 calls. So the missing-noise failure is a low-NFE problem (about 16 calls or fewer) and a sampler-configuration problem, not a property of every diffusion sampler.

**Added 2026-12-01 (§11):** all six networks were retrained with uniform action noise (a corrupted action is replaced by a random one instead of being masked). Every main finding above holds under both (H-E2's pass/fail flips only because one masking seed sat just under its threshold). Where the sampler decides each action in one step, the two kinds of networks agree (0 differences in 280 J-core comparisons). With few steps, joint and plan_first trade grammar violations against plan accuracy. The uniform networks are 3–4% less accurate at high noise levels.

### Terms used in this report

| Term | Meaning |
|:--|:--|
| oracle, B0 | the exact answer, computed from the known law; B0 is the exact posterior mean, which is what an MSE-trained network tries to output |
| posterior mean | the average clean row consistent with a noisy input |
| noise level t | 0 = clean, 1 = pure noise; the noisy value is cos(πt/2)·x + sin(πt/2)·noise |
| call, NFE | one use of the network (or oracle) inside a sampler; NFE counts calls per row |
| EMA weights | an exponential moving average of the weights over training (decay 0.9999), often smoother than the raw weights |
| Analytic-DPM (adpm) | a published fix that adds one variance per reverse step, estimated from the model's errors (Bao et al., ICLR 2022) |
| MSE, cross-entropy, NLL | the usual losses for numbers, for categories, and for a predicted variance |
| AdaLN-Zero | a way to feed the noise level into each Transformer layer |
| plan TV | total variation distance between the generated and the true distribution of the 142 plans: half the summed absolute difference of their frequencies |
| motion noise (innov_step) | the step-to-step randomness of the motion, recovered exactly from a row and divided by the law's value; the law gives 1 |
| row log-density | the law's log-probability of a whole row; a posterior-mean row is smoother than real rows, so its log-density is *higher* than typical law rows' |
| oos_row / typ_row | share of rows below the law's 0.1% density quantile (nearly impossible) / above its 99.9% quantile (too typical, i.e. too smooth) |
| cal_e, amb_e, nace_e, nac_e | for decision e (1–4): calibration error of the action probabilities; ambiguity (share of rows where the law's best next action has probability below 0.9); next-action cross-entropy; next-action inconsistency (the law's best action differs from the generated one) |
| floor, q95, q99 | values that true law rows give at the same row count, and their 95% / 99% quantiles over repeated draws |
| SE, z | standard error; z = difference / its SE |

---

## 2. The setting, briefly

A Dataset E row is a short 2D tabletop episode. Full details are in §1 of the [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) and in the [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md).
- **Discrete part:** 4 actions, each from {REACH, PUSH, PULL, GRASP, PLACE}, following a grammar that allows 142 plans.
- **Continuous part:** an 8-step approach, then per action 2 amounts and 16 motion steps of the gripper (position, opening) and the object. That is 372 numbers.
- **The two parts depend on each other:**
  - actions read the state;
  - motion follows the actions;
  - the end of each segment (the **transition**) moves the arm toward the *next* action's starting pose. That is **anticipation**.
- **Two laws:**
  - **F**, forward: decide, then move.
  - **J**, joint: the decision also reads how the arm is prepared.
- **Settings used:**
  - **J-core**: law J with anticipation; the main case.
  - **F-core**: law F with anticipation.
  - **J-no-anticipation**: transitions do not anticipate; this is the control.
  - **open-loop**: actions ignore the state.

Because the motion is Gaussian once the plan is fixed, every quantity can be scored **exactly** against the true law. That is why E is useful: we know the right answer.

---

## 3. The network and how it was trained

### 3.1 The network

A Transformer reads the whole row as 81 **tokens**: one per action, per amount pair, per motion step and so on. It is defined in `models/sequence_transformer_e.py`.
- **Size:** width 256, 8 layers ("m" in `SIZES`), 9.78 M parameters with the variance head.
- **Noise level:** each token carries its own noise level t. It enters through AdaLN-Zero, a standard way to condition each layer on t.
- **Motion output:** the network outputs the clean motion through a "v-target" preconditioning, $\hat{x}_0 = \alpha x_t + \sigma F(x_t)$, which keeps the target well scaled at every noise level.
- **Action output:** logits over the actions.
- **Variance output:** a small **variance head** outputs a log-variance per coordinate. Its gradient is stopped, so it cannot change the mean (one small caveat: the gradient clip is shared with the mean model, so when it binds the head can rescale the mean's update slightly).

### 3.2 What it was trained on

At each training step a row of the law is noised with one of five **pattern kinds**. Each kind matches a way the samplers call the network (`processes/token_patterns_e.py`):

| Kind | Share | What is noised |
|:--|--:|:--|
| joint | 35% | all tokens at one level; actions masked as time passes |
| independent | 20% | each token at its own level |
| plan_seq | 20% | actions one by one, then motion |
| block_seg | 12.5% | one segment-aligned block at a time |
| block_dec | 12.5% | one decision-aligned block at a time |

**The loss** (`losses/sequence_loss_e.py`) has three parts:
- a weighted MSE on the noisy motion tokens;
- cross-entropy on the masked actions;
- a Gaussian negative log-likelihood for the variance head, on the detached error.

### 3.3 Training choices, and why

Training is in `scripts/train_dataset_e.py`.
- **Precision:** full float32 (TF32 off), as in Dataset C. The GPU profile showed bf16 would be 5× cheaper, but H-E1 reads a tiny quantity (the motion noise), so the user chose not to risk precision (`DEC-20261128-E-LEARNED-CHOICES`).
- **Data:** fresh exact rows from a rolling GPU pool (1 M rows, renewed about every 1,950 steps), so the network never sees a row twice.
- **Optimiser:** AdamW at 3e-4, warm-up of 1,000 steps, then cosine decay to 10%.
- **EMA:** an average of the weights, kept with decay 0.9999 and its own warm-up. Dataset A and B taught us that EMA without warm-up can mislead.
- **How many steps:** a 30,000-step pilot on J-core decided it. The pre-registered rule said 100,000 steps if the holdout loss improved by less than 2% between 20k and 30k, else 200,000.
  - The first version of the rule used the total loss. That total includes the variance head's likelihood, which is negative, so the rule's sign flipped.
  - We found this mid-pilot and fixed it with the user's approval, by applying the rule to the two parts separately (`FIX-20261128-E-STEP-RULE`).
  - Both parts improved by under 1%, so the main runs used 100,000 steps (`EXP-20261128-E-PILOT`). The original rule would also have given 100,000 (r = −0.023).
- **Hardware:** the cluster allows one GPU of each type per user at a time, so the six runs went two to a card type, one after the other: H100 NVL (about 102 ms per step), H200 (about 81) and H100-47 slices (about 230). These times include the evaluations.

---

## 4. How we evaluated

### 4.1 Samplers, cells and arms

We used the samplers of the oracle phase. The definitions and the call counts (NFE) are in §1 of the [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md):

| Sampler | Steps N | Rows |
|:--|:--|:--|
| joint (γ = 1: a masked action is revealed by noise level t with probability 1 − t) | 4, 8, 24 | 1,000 |
| plan_seq | 4, 20 | 1,000 |
| block_dec (decision-aligned blocks) | 1, 2, 4, 8 | 1,000 |
| block_seg (segment-aligned blocks) | 1, 2, 4, 8 | 5,000 at N ≤ 2, else 1,000 |

- Each cell was sampled with all four arms. adpm skips joint, because joint has no fixed call pattern.
- The arms of a cell share the sampler seed, so arm differences are not seed noise.
- Sampling ran on a GPU (`run_sample`); exact scoring ran on CPU nodes (`run_metrics`).
- **Which weights the fix arms use** (`arm_weights`): adpm and diag use the EMA weights unless the raw weights have the lower holdout loss on what each arm needs. In every run, EMA was chosen, except J-no-anticipation's adpm, which used raw.

### 4.2 Metrics, in words

All metrics compare generated rows with the exact law. Each has a **floor**: the value that true law rows themselves give at the same number of rows. "At floor" means indistinguishable from the law.

| Metric | Measures | Law value |
|:--|:--|:--|
| motion noise (innov_step) | mean squared step-to-step randomness, recovered exactly and divided by the law's value | 1 |
| oos_row | share of rows the law calls (nearly) impossible | about 0.001 |
| typ_row | share of rows that are "too typical", i.e. suspiciously smooth | about 0.001 |
| plan TV | how far the distribution of the 142 plans is from the law's | about 0.07–0.15 at 1,000 rows (floor) |
| calibration error (cal_e) | how well the action probabilities match the actions taken | small floor |
| ambiguity (amb_e), next-action cross-entropy (nace_e) | how decisive the state makes the next action | law's own value |

### 4.3 The rules, and how they changed before any data

The hypotheses and numbers were fixed in `PLAN-20261128-E-LEARNED`, with the user's choices added in `DEC-20261128-E-LEARNED-CHOICES`.

After the runs were submitted, but **before any sample existed**, a debate between Claude and Gemini found 11 problems in the evaluation code and rules (`REVIEW-20261128-E-LEARNED-DEBATE`). They were fixed in a binding amendment (`AMEND-20261128-E-LEARNED-EVAL`). The amendment openly records that it was written after submission. The main changes:
- **H-E2 always came out "incomplete".** The verdict script asked for a cell (block_dec N = 8) that the evaluation never made, and a test had hidden it. The cell was added, and a new test checks that the verdicts read only cells that exist.
- **H-E2 compared 5,000 rows with 1,000.** Plan TV shrinks with more rows, so that comparison was biased. We now cut the 5,000 rows into five blocks of 1,000 and average (`matched_contrast`).
  - The thresholds were re-derived from the oracle's matched values by a rule fixed in advance (`EXP-20261128-E-H2-B0`).
  - The result: 0.10 kept; the control band widened from 0.05 to 0.06.
- **Both mean arms** (raw and EMA) must pass H-E2.
- **H-FIX's calibration clause** became "not testable" when the mean model's own calibration error is close to its floor. That avoids a meaningless ratio.
- **A report-only training-adequacy check** compares the learned model with B0 in the best-converged cells.
- **All three J-core seeds** must pass every hypothesis.

---

## 5. Is the network trained well enough?

Before reading any hypothesis we checked that the network is a reasonable mean model (`adequacy`).
- In joint N = 24 and plan_seq N = 20, the EMA mean model matches B0 on grammar violations, valid rows and plan TV, within the tolerances. **No run was flagged.**
- The holdout loss curves were flat by the end of training. In all six runs the EMA holdout loss (MSE + CE) improved by only 0.01–0.10% between 70k and 100k steps.
- **Caveat** (from the Gemini review of the verdicts): this check looks only at the mean EMA arm, only at the two most converged cells and only at discrete metrics. It cannot see the few-call errors of §6.1, and it missed a small drift in J-no-anticipation's plan_seq N = 20 motion (§6.3).
  - A per-pattern adequacy readout is part of the follow-ups (§8).

---

## 6. Results

### 6.1 H-E1: the network inherits the missing noise, except where its own error takes over

**Where the network is accurate, it behaves like B0.** In joint N = 8 and 24, plan_seq N = 4 and 20, and block_dec N = 4, all 60 checks pass:
- the motion noise is at most 0.48 × the law's;
- almost every row is too typical (typ_row ≥ 0.95).

That is B0's failure, reproduced by trained networks in all six runs.

**Where the network is called only once or twice per block (or 4 times for a whole joint row), something else happens.** In joint N = 4 and block_dec N = 1–2, the learned rows carry 0.4 to 1.5 × the law's motion noise. B0 has about 0. Of these 36 checks, 27 fail; the other 9 sit just under 0.5, or are J-no-anticipation's block_dec N = 1 (0.37–0.43).

| Cell (EMA) | Motion noise: learned / B0 | Impossible rows: learned / B0 | Row log-density: learned / B0 / law |
|:--|:--|:--|:--|
| J-core s0, joint N = 4 | 1.06 / 0.07 | 0.18 / 0.07 | 993 / 1173 / 1005 |
| J-core s0, block_dec N = 1 | 0.73 / 0.00 | 0.02 / 0.00 | 1058 / 1190 / 1005 |
| F-core, block_dec N = 2 | 0.59 / 0.01 | 0.02 / 0.00 | 1093 / 1197 / 1012 |
| open-loop, block_dec N = 1 | 1.48 / 0.00 | 0.51 / 0.00 | 926 / 1192 / 1006 |

Is the network "getting the noise right" there? No, for three reasons.
- **The impossible-row share rises**, to 51% in the worst cell. The law's motion noise never makes impossible rows.
- **The row density falls below the law's** in several cells. The rows are not law-like; they are off.
- **The amount innovation stays near zero.** The mean sampler adds no randomness, so all the "noise" must be deterministic error in the network's prediction.

**Why small errors look large:** the motion noise is measured in units of the law's noise, and the law's noise is tiny. The object moves with a noise scale of 0.005, so an error of 0.005 in the object's position already counts as one full unit of noise (`dataset_e.innovations`). In units of the law's own noise, the network's small absolute errors are as large as the law's own noise.

**Where the error sits** (follow-up, §8):
- **block_dec N = 1–2:** mostly in the **object** coordinates, whose noise scale is the smallest. In open-loop the object even "moves" during transitions, where it should stand still.
- **joint N = 4:** in F-core and J-core, mostly in the **arm** during the act phase. That joint sampler reveals actions while the motion is still noisy, so motion and actions can disagree: its grammar violations are 8.0–11.5%, against B0's 6.9–9.1%.

**Why the error is largest here** (still a hypothesis): the few-call cells make their decisive calls at high noise (t = 1, and 0.5 at N = 2), and the network may be least accurate there.
- The training loss weights the noisiest levels least, and each block pattern is only about 1.4% of training.
- The holdout error per noise level is U-shaped, but it is measured against the clean row, so its high end mostly reflects irreducible uncertainty, not network error (the same confound as §8.2). It does not support the hypothesis.

The per-call experiment of §8.4 tested it directly.
- One network call at t = 1, on clean law contexts, already produces 2–4 × the law's object motion noise.
- In block_dec the error falls 6–24× by t = 0.25.
- It is about the same size in model units for every coordinate, and only looks largest on the object because of the object's tiny noise scale.
- Block calls err 5–25 × more than plan_seq calls at t = 1.

Why block calls err more (too little training on block patterns, or a harder task) is still open.

**Verdict:** H-E1 fails as written. The rule "motion noise below half the law's" cannot tell "escaped B0's collapse" from "added deterministic error", and the cell metrics show it is the second.

### 6.2 H-E2: the order × anticipation error appears, but smaller

**What D measures:** D(N) = plan TV of block_seg minus plan TV of block_dec, at N steps per block and with the same number of rows.
- block_seg draws each transition **before** the action it prepares for; block_dec draws it **after**.
- If anticipation causes trouble, D is large in the settings with anticipation and near 0 in J-no-anticipation.

| Run / arm | D(1) | D(2) | Rule at N = 2 |
|:--|--:|--:|:--|
| J-core s0 raw / EMA | 0.405 / 0.398 | **0.089** / 0.108 | ≥ 0.10 |
| J-core s1 raw / EMA | 0.388 / 0.371 | 0.112 / 0.131 | ≥ 0.10 |
| J-core s2 raw / EMA | 0.377 / 0.388 | 0.153 / 0.143 | ≥ 0.10 |
| F-core raw / EMA | 0.136 / 0.115 | 0.156 / 0.164 | ≥ 0.10 |
| open-loop raw / EMA | 0.837 / 0.837 | 0.311 / 0.335 | ≥ 0.10 |
| J-no-anticipation raw / EMA | 0.012 / 0.003 | −0.002 / −0.001 | within ±0.06 |
| oracle B0 (J / F / open-loop / control) | 0.434 / 0.123 / 0.839 / −0.001 | 0.227 / 0.217 / 0.434 / 0.026 | — |

**The effect is real:**
- at N = 1 in every anticipating setting, at about the oracle's size;
- at N = 2 in 11 of 12 run–arm checks;
- it is absent in the control: $\lvert D \rvert \le 0.012$.

**But at N = 2 the learned D is only 39–77% of the oracle's.** It shrinks from both ends (J-core s0 raw):
- block_dec gets worse (plan TV 0.339 against B0's 0.253), because the network's error disturbs the action choices;
- block_seg gets *better* (0.428 against 0.480), because that same error breaks B0's tight collapse onto one plan.

**Verdict:** H-E2 fails as written. J-core seed 0's raw arm reached D(2) = 0.089, below 0.10. The direction holds everywhere else.

### 6.3 H-E4: a measure moved, but not the one that would show a leak

In J-no-anticipation the law has no anticipation. If the network made the motion lean toward the next action anyway, that would be a **leak**, and the rows would become more decisive about the next action.

**What moved:** at plan_seq N = 20, the **ambiguity** of the next action dropped below B0's by 0.05–0.09. That happened in 2 (raw) and 3 (EMA) of the 6 tests per arm in that cell; the rule's 12 tests per arm cover N = 4 and N = 20. That breaks the pre-registered rule, which allows at most one test below −q95. (The null stores absolute differences, so −q95 and −2 × q99 are one-sided levels of about 2.5% and 0.5%.) At plan_seq N = 4 everything is clean.

**Why we do not read this as a leak:**
- **Ambiguity ignores which action was generated.** It only asks whether the law is sure about *some* action (`evaluate`).
- **The action-aware measures did not move.** Next-action cross-entropy and next-action inconsistency, which check the generated action, show no drop.
- **The diag and adpm arms show the same drop.** They add random noise around the same mean, which cannot create a targeted leak.
- **The learned motion at plan_seq N = 20 drifted slightly from B0's** (row log-density 4.8–7.2 below B0's, against a floor of about 1). That alone can change ambiguity.

**A direct test** (follow-up, §8) then asked the question H-E4 was about.
- **The question:** does the learned motion put the arm closer to the next action's target than the law does?
- **The answer, in plan_seq N = 20 (the cell where H-E4 failed), for both mean arms: no.** The learned rows match the law within 2 standard errors, and any difference is under 1% of the real anticipation the same test measures in J-core.

**Verdict:** H-E4 fails as written; the rule's measure reacted to the drift, not to a leak. The direct test, which is exploratory, finds no leak.

### 6.4 H-FIX: the standard fixes over-disperse, and help calibration only partly

**The fix arms add noise to the network's mean:** diag adds the variance head's per-coordinate variance; adpm adds Analytic-DPM's single variance per step.
- **Over-dispersion: yes, everywhere.** In all 24 cells of clause (a) (diag and adpm, at plan_seq N = 4 and 20 and block_dec N = 2, in the three J-core runs and F-core), they put 9 to 327 × the law's motion noise into the steps, and every row is impossible (oos_row = 1.000). This repeats the oracle's stage-1 result with real networks.
- **Calibration:** the clause was that each fix arm's calibration error be at most half the mean model's, at plan_seq N = 4.

| Run | diag / mean | adpm / mean |
|:--|--:|--:|
| J-core s0 | 0.36 | **0.505** |
| J-core s1 | 0.39 | **0.57** |
| J-core s2 (not testable) | (0.51) | (0.63) |
| F-core | 0.28 | 0.44 |

- **diag** passes wherever the test is possible. In the untestable J-core seed 2 its ratio is 0.51, just above half.
- **adpm** passes in F-core but misses in J-core. The amendment had warned this margin was tight: even the exact oracle version of adpm only reaches 0.43 there.

**Verdict:** H-FIX fails as written, on adpm's calibration in J-core.

---

## 7. Controls and checks

| Check | Result |
|:--|:--|
| tests in every cluster job | sampling 22 passed, metrics 17 passed; error logs empty |
| completeness | 294 of 294 cell records |
| matched-n contrast vs unmatched | differ by at most 0.012 |
| row order of the 5,000-row cells (exchangeability) | all p ≥ 0.09 |
| oracle B0 matched contrast reproduces the plan's values | yes (`EXP-20261128-E-H2-B0`) |
| J-no-anticipation control for H-E2 | clean (\|D\| ≤ 0.012) |
| training adequacy | no flag (limits in §5) |
| independent reading | Gemini debate, 2 rounds, converged; it rejected calling the misses "artefacts" |

---

> End of part 1 of 2. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-2-of-2.md
