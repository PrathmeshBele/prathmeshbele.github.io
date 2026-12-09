> Plain text version of "Dataset E, Learned Phase: What a Trained Network Does with Action Plans and Anticipatory Motion", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_LEARNED_REPORT.html)

## 8. Follow-ups (exploratory)

These were pre-registered in `PLAN-20261129-E-FOLLOWUP`, with the code in `scripts/run_dataset_e_followups.py`. The results are in `EXP-20261129-E-FOLLOWUP`. None of them can change a verdict.

### 8.1 Where the few-call error sits

We recovered each generated row's step-by-step random draws, exactly as the metric does, and split them by coordinate and by phase:
- coordinates: arm, gripper, object;
- phases: the act steps, and the transition steps between actions.

On the law's own rows every group gives about 1.00 (0.996–1.004), so the split is sound.

EMA weights shown (raw weights are similar or larger, e.g. block_dec N = 2 object up to 2.30 in open-loop):

| Cell | Arm | Gripper | Object | Object share of the total |
|:--|--:|--:|--:|--:|
| block_dec N = 2, all runs | 0.22–0.32 | about 0.07 | 0.84–1.50 | 74–81% |
| block_dec N = 1, J-core | 0.61–0.79 | about 0.01 | 0.99–1.26 | about 62% |
| block_dec N = 1, open-loop | 0.85 | 0.005 | 2.85 (transition steps: 5.2) | 77% |
| joint N = 4, J-core seeds 0 and 1 | 1.97–2.92 (act steps: 2.8–4.3) | 0.28 | 0.54–0.78 | about 20% |
| joint N = 4, J-core seed 2 | 0.52 | 0.27 | 0.60 | about 48% |
| joint N = 24 and plan_seq N = 4 (converged) | 0.05–0.22 | 0.21–0.67 | 0.10–0.29 | — |

**What it means:**
- In block_dec the network's small errors land mostly on the object. The object has the smallest noise scale, so those errors look largest.
- In joint N = 4 there is a second source in two of the three J-core seeds and in F-core: the arm's act steps disagree with the actions, which that sampler reveals early. Seed 2 is more balanced, so this varies between trainings.
- We expected the object to dominate everywhere. It dominates only in block_dec.

### 8.2 Per-pattern losses

We scored each run's final weights on 5,000 holdout rows, separately for each pattern kind.
- **The expectation failed as written:** we expected the block patterns' error at the noisiest level to be at least the joint pattern's. It is lower in every run.
- **We had missed a confound:** this loss includes how unpredictable the clean row is, and that differs by pattern. A joint pattern at high noise hides everything, while a block pattern sees its earlier blocks clean.
- **The seeds agree to four decimals**, which shows the loss is dominated by that unpredictable part. So this readout cannot isolate the network's own error, and the mechanism of §6.1 stays untested.
- **One useful signal:** open-loop's block losses are far above every other run's (block_dec 0.53 against 0.18–0.33), and open-loop also has the worst few-call errors.

### 8.3 A direct leak test

**The idea:** in law J, the next action is chosen partly by how close the prepared arm is to that action's starting pose. So the law itself ties the arm to the next action. We measured that tie, S: how much nearer the arm is to the chosen action's target than average. A leak would make the learned tie stronger than the law's.

| Rows | S at decisions 2–4 |
|:--|:--|
| J-core law (strong anticipation) | −10.4, −10.1, −10.4 |
| J-core learned, plan_seq N = 20 | within 1 SE of the law (decision 1: z up to +1.6) |
| J-no-anticipation law | −0.11, −0.22, −0.19 |
| J-no-anticipation learned, plan_seq N = 20, raw / EMA | z = −1.9, +0.2, −1.4 / −1.1, +0.3, −0.9 against the law |

- **The test sees anticipation where it exists:** J-core's tie is about 50 times J-no-anticipation's, and the network reproduces it.
- **In J-no-anticipation, plan_seq N = 20, the learned tie is not stronger than the law's.** No decision reaches 2 standard errors in either mean arm, so there is no evidence of a leak there. Any difference is under 1% of real anticipation.
- **Other cells:**
  - Elsewhere, one fix-arm value goes a little past 2 SE (adpm at plan_seq N = 4, decision 3: z = −2.6, a difference of 1.6% of real anticipation).
  - In block_dec N = 4 the mean arms tie the arm to the action *less* than the law does (z up to +5.2), which collapsed or wrong motion would do. That is the opposite of a leak, but it also shows a leak could be partly masked there.

### 8.4 One call's error against the exact answer

§8.2 could not separate network error from irreducible uncertainty. This experiment can.
- **Design:** we take 500 law rows and noise them exactly as each sampler call does. We then ask the network and the exact oracle (B0) for their posterior mean on the same input. The difference is the network's error alone.
- **Two scores:**
  - the squared difference in model units;
  - the motion noise of the steps the call finalizes, measured as in H-E1.
- **The oracle's own floor:** the oracle uses random sampling internally, so a second oracle call gives it. It is at most 7e-8 for block_dec calls, 4e-7 for joint and 7e-6 for plan_seq, and exactly 0 in open-loop (no random sampling needed). That is always well below the network's error.
- **Calls scored:** block_dec at N = 1, 2, 4, plan_seq at N = 4 and joint at N = 4.
- **"Model units"** are the standardised units the network works in (each coordinate scaled to unit spread), so errors in different coordinates are directly comparable. The error is the mean squared difference per coordinate.
- Pre-registered in `PLAN-20261129-E-PERCALL`, results in `EXP-20261129-E-PERCALL`, code in `scripts/run_dataset_e_percall.py`.

**block_dec, J-core, by call time** (EMA weights, averaged over the three seeds and the four blocks; from block_dec N = 4's calls; the t = 1 call is the same at N = 1 and 2):

| Call time t | Motion noise of the call's steps: oracle → network (arm / gripper / object) | Network error in model units (arm / gripper / object) |
|:--|:--|:--|
| 1 | 0.00 / 0.00 / 0.00 → 1.25 / 0.02 / 2.29 | 3.0e-3 / 4.0e-3 / 2.2e-3 |
| 0.75 | 0.00 / 0.02 / 0.00 → 0.72 / 0.03 / 2.00 | 6.8e-4 / 8.0e-4 / 8.0e-4 |
| 0.5 | 0.00 / 0.09 / 0.00 → 0.36 / 0.09 / 1.24 | 3.5e-4 / 5.0e-4 / 4.2e-4 |
| 0.25 | 0.01 / 0.30 / 0.01 → 0.17 / 0.30 / 0.62 | 1.4e-4 / 1.7e-4 / 1.9e-4 |

The other settings look similar. At t = 1 the network's object motion noise is 2.1–2.2 (F-core), 2.7 (J-no-anticipation) and 3.8 (open-loop), while the oracle's is 0.00 everywhere. One exception to the steady fall: in F-core the object motion noise *rises* at t = 0.75 (2.84, against 2.16 at t = 1), and so does that of some single blocks in open-loop and J-no-anticipation.

**What it shows:**
1. **One call is enough to cause the failure.** On clean law contexts, a single network call at t = 1 already produces 2–4 × the law's object motion noise, while the exact mean produces none.
   - So the few-call failure is the network's own error in one high-noise call, not something that builds up along the sampler.
   - In fact the full sampler shows *less* of it (J-core block_dec N = 1: object 0.99–1.26). A possible reason is that the network's own, smoother generated contexts calm it down, but this was not tested: the generated actions and scene also differ from the law's.
2. **In block_dec the error shrinks as the noise level falls.** In model units it falls 6–24× from t = 1 to t = 0.25, depending on the coordinate and setting, and falls at every step in between. That does not hold for every sampler: in plan_seq and joint the error *rises* from t = 1 to t = 0.75 before falling.
3. **The object is not predicted worse.** In model units the error is about the same size for the arm, the gripper and the object. The object only *looks* worst because its law noise is tiny (0.005), so the same error counts as several units of motion noise. That is the amplification suspected in §6.1, now shown directly.
4. **Block calls err much more than plan_seq calls at the same noise level:** 5–25 × at t = 1 (the object lowest, e.g. 4.8× in J-no-anticipation) and 2.4–4 × at t = 0.5. This happens even though a block call sees the clean past and so has *more* to go on.
   - That fits the block patterns getting too little training (about 1.4% each), but it does not prove it. Only a retraining with more block patterns would.
5. **Joint calls:** the error is tiny at t = 1 (nothing is observed, so the answer is nearly a plain average), largest at the second call (t = 0.75), then falls.
   - Here the actions were revealed by an approximation of the joint sampler's rule, and only the model-unit error is meaningful.

---

## 9. What we learned

1. **The missing-noise failure is not an oracle curiosity.** Trained networks show it in every setting, wherever they are accurate. That is the main transfer from the oracle phase.
2. **The few-call regime is its own problem.** With 1–2 calls per block (or 4 joint steps), neither "exact mean" nor "trained mean" gives law-like motion.
   - The exact mean is too smooth; the trained mean is wrong, sometimes impossibly so.
   - The trained mean's error comes from a single high-noise call (§8.4), and it is largest for the block patterns.
   - More training on the usual objective is not an obvious fix, because the loss weights exactly those noise levels least.
3. **Coordinate-space variance fixes are the wrong shape for trajectories.** Adding independent noise to every coordinate of every step destroys the motion (9–327 × too much) even while it improves the action calibration. Real motion noise is correlated along time.
4. **Order matters, but less than the oracle suggested at N = 2.** The network's own error partly masks the order × anticipation effect.
5. **No sign of invented anticipation.** In J-no-anticipation's plan_seq N = 20, the network does not tie the arm to the next action more than the law (§8.3), even though a coarse decisiveness measure moved. This rests on one seed, one mechanism (the proximity tie) and a post-hoc test, and collapsed motion could partly mask a leak in other cells.
6. **Process lessons:**
   - a review before data caught a verdict that could never have passed (block_dec N = 8);
   - pre-registered rules can be too blunt (H-E1), and saying so after the fact is honest only if the verdict is left as it is;
   - floating-point boundary values in tests cost one cluster cycle;
   - a loss against the clean row cannot measure network error per pattern, because the unpredictable part of the target dominates it (§8.2).

---

## 10. Limits

- **Sampler configuration (added 2026-11-29, `EXP-20261129-E-DDIM`).** Every sampler result here uses stochastic DDPM steps on a uniform time grid. That is the worst case of the configurations later checked in closed form (exact Gaussian mean, plan resolved): it keeps 0.17–0.18 of the motion noise at N = 16.
  - On a grid dense near t = 0, a second-order deterministic sampler (Heun) keeps 0.94–0.99 at 31 network calls.
  - At about 16 calls no tested configuration keeps more than about two thirds, and stochastic DDPM at most 0.48.
  - So the missing-motion-noise finding is specific to the low-NFE regime and to this sampler configuration. It does not hold for well-configured deterministic samplers at about 30 calls in that idealised case.
- **Seeds:** one seed each for F-core, J-no-anticipation and open-loop. Their results are directionally consistent with J-core but not replicated.
- **Correlated arms:** raw and EMA share sampler seeds, so their values are correlated.
- **The cause of the few-call error is only partly established.**
  - §8.4 shows it is single-call network error at high noise, amplified on the object by the noise scale.
  - Why block calls err more (pattern share against task difficulty), and whether the loss weighting matters, would need retraining.
  - The joint per-call figures use an approximate reveal rule.
- **No covariance-correct learned arm** was trained (`DEC-20261128-E-SCOPE`), so the learned phase cannot show what a correct reverse step would do.
- **No grammar-masked sampler variant:** spec §8 asks for one and it was not run. Grammar violations are at most 0.1% outside joint sampling.
- **E is a toy with linear-Gaussian motion.** It shows which failures can happen when everything is known. It cannot show how large they are on real robot data.

---

## 11. Repeat with uniform action noise (added 2026-12-01)

### Why

Every network above was trained with **masked** actions: a corrupted action is hidden behind a MASK token, so the network knows exactly which actions are missing. The other common choice is **uniform** noise: a corrupted action is replaced by one of the five actions at random, so every action looks real. The user plans to use either one in later work. So all six networks were retrained with uniform noise and evaluated in the same cells. The oracle side of this comparison is in the [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) §9, and the plain-language story of both is in the [milestone report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) §9.

**Where the numbers come from:**
- uniform networks: `outputs/dataset_e/learned_uniform/<run>/`;
- their cells: `outputs/dataset_e/learned_eval_uniform/<run>/cells/`;
- comparisons and verdicts: `outputs/dataset_e/uniform_full/verdicts.json`, from `scripts/dataset_e_uniform_full_verdicts.py`.

The log entries are `PLAN-20261130-E-UNIFORM-FULL` (predictions, written before any data), `IMPL-20261130-E-UNIFORM-FULL`, `AMEND-20261201-E-UNIFORM-NA` and `EXP-20261201-E-UNIFORM-FULL`.

### What changed in training, and what did not

- **Same:** the network, the training patterns, the data, the recipe and the 100,000 steps of §3, and the same six runs.
- **The action noise:** at action noise level $t_a$ an action is replaced by a random one with probability $p = 1 - (1-t_a)^\gamma$. The network is told $p$ for each action (under masking this is always 0 or 1). One network therefore serves every γ: the sampler converts its own noise level to $p$ (`LearnedDenoiserE`).
- **The action loss** is the cross-entropy over every action that might be corrupted, divided by the expected number of corrupted actions (`sequence_loss`). This keeps its size close to masking's. Because it covers different actions, the action losses of the two kinds of noise cannot be compared directly.
- **Evaluation:** the same 13 cells × 4 arms, plus 4 extra cells run for both kinds of noise: joint with γ = 2 at N = 4 and 8, and plan_first at N = 4 and 12 (5,000 rows at N = 4).

### Training

![Training, both kinds of noise](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig87_kernel_training.png)

**Figure 87. Training under both kinds of noise.** Left: holdout motion error of J-core seed 0 (zoomed axis). Right: final error, uniform divided by masking, by noise level of the corrupted coordinates, all six runs.

- **Both settle.** Over the last 30,000 steps the EMA holdout motion error moved by 0.05–0.14% in all 12 runs.
- **Uniform's error is 3.1–4.1% higher** in every setting, for example J-core 0.2204 against 0.2128–0.2130 (the three uniform seeds lie within 0.0001 of each other, the three masking seeds within 0.0002).
- **The gap sits at the noisiest levels:** under 0.5% below the middle of the noise range, up to 7% near pure noise.
- **A plausible reason, not established:** a mask tells the network which actions are missing, while a random action must first be recognised as noise.

**Does the network ignore pure-noise actions?** Redrawing the fully random actions ($p = 1$) of a row changes the network's mean output by at most 0.51% of its error size, and its action probabilities by a negligible amount (KL divergence, a standard distance between probability lists, at most $1.1 \times 10^{-4}$) (`token_invariance`). So it does, as it should. This was tested on the EMA mean, for patterns where every action is either clean or pure noise.

### How the two were compared

For each cell, arm and key metric, the rule takes $d$ = uniform − masking (`dataset_e_kernel_compare.py`):
- **similar:** the 90% range of $d$ lies inside a margin fixed in advance (for example ±0.02 for grammar violations, ±0.05 for plan TV);
- **different:** the 95% range excludes 0 and $|d|$ is above the margin;
- **unclear:** anything else.

For J-core, the three seeds are averaged and their disagreement enters the uncertainty. The other settings have one network per kind of noise, so only row noise is counted, and differences between two individual training runs can appear as "different".

### Results

![Network against network](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig86_kernel_scatter.png)

**Figure 86. The uniform network against the masking network, cell by cell,** for plan_seq, block_seg and block_dec (every arm and setting), where the two kinds of noise have the same law. On the line = identical.

| Prediction (fixed in advance) | Verdict | Detail |
|:--|:--|:--|
| L-1: plan_seq, block_seg, block_dec cells (every arm): "different" ≤ 5%, "similar" ≥ 80% of the comparisons with enough rows to decide | **INCOMPLETE as written; HOLDS** under `AMEND-20261201-E-UNIFORM-NA` (made before any uniform learned data) | 22 of 1,116 different (2.0%); 1,034 of the 1,090 decidable comparisons similar (94.9%); 4 n/a: the F-core block_seg N = 1 mean arms never reach a free decision 3 under either kind of noise, so their calibration and log-score averages do not exist |
| L-2: joint and plan_first mean arms do not reverse the oracle's direction | **FAILS** (1 cell) | J-no-anticipation plan_first N = 12 mean_raw, grammar violations 0.050 against 0.072 (d −0.022, SE 0.011). The oracle has the same sign in that setting (oracle report §9.3). A later oracle confirmation with 10,000 fresh rows found this effect real but small (about 1.3 points) and shared by F-core (oracle report §9.5) |
| L-3: J-core 3-seed readouts of H-E1, H-E2 and H-FIX(b): none "different" | **HOLDS** | 0 of 26 different; 9 unclear (4 of them without enough data to decide: H-E1 joint N = 4 and 8) |

**Where the law is the same, the networks agree.**
- J-core, where the seed spread is counted, has **0 differences** in 280 comparisons.
- The 22 differences are all in the one-network settings: F-core 8, J-no-anticipation 3, open-loop 11.
  - All are at N ≤ 4 in block_dec and block_seg, and they point both ways (17 towards uniform, 5 towards masking).
  - The same network can flip sign between its raw and EMA weights: F-core block_dec N = 2, too-typical share +0.175 raw, −0.219 EMA.
  - So these are differences between single training runs.
- Open-loop's 40 logscore comparisons are exactly equal (−ln 4 under both). Without them L-1 is 2.04% and 94.7%.

**In joint and plan_first, the networks repeat the oracle's trade-off** (diamonds in the oracle report's Figures 84 and 85).
- **joint at N = 4:** uniform has far fewer grammar violations in every setting and arm (J-core EMA 0.005 against 0.095), but a higher plan TV (0.437 against 0.327).
- **By N = 24 (joint) or N = 8 (joint with γ = 2):** the violation shares are similar everywhere.
- **plan_first at N = 4:** uniform is worse in F-core, J-core and open-loop (open-loop EMA 0.311 against 0.227), and unclear in J-no-anticipation.

**The hypotheses under both kinds of noise (report only):**

| Hypothesis | Masking | Uniform | Reading |
|:--|:--|:--|:--|
| H-E1 | fails (27 of 96 checks) | fails (37 of 96) | same pattern; all 10 extra uniform failures are in the coarsest cells, block_dec N = 1–2 and joint N = 4–8 (below) |
| H-E2 | fails (1 of 12) | holds (0 of 12) | a threshold crossing: masking J-core seed 0 raw had D(2) = 0.0885, just under 0.10; uniform's is 0.111–0.150. The 3-seed averages agree: 0.128 against 0.118 raw, 0.137 against 0.127 EMA |
| H-E4 | fails | fails | same |
| H-FIX | fails (adpm, J-core) | fails (adpm, J-core) | same: adpm fails the calibration half (it should halve the mean model's calibration error) in J-core seeds 0 and 1 under both; seed 2 cannot be tested under either |

**One small difference in a consistent direction.** In all 16 H-E1 readouts (J-core, 3 seeds), the uniform networks keep more motion noise than the masking networks, by 0.003 to 0.35. None is called "different": two are above the margin on average (joint N = 4 and 8, raw weights) but driven by one seed, with ranges that include zero, and five are unclear.
- In the cells with enough calls this means slightly less missing noise (for example plan_seq N = 4 EMA: 0.147 against 0.138).
- In the coarsest cells it is the network's own error (§6.1). That is where H-E1's 10 extra failures come from (block_dec N = 1–2 and joint N = 4–8; for example block_dec N = 2 raw: 0.68 against 0.59).
- It fits the higher training error at high noise levels. It is small next to the effects in §6, but it is a direction, not noise.
- One run's training-adequacy check (is the network's plan error close to the exact oracle's where both should be good?) is flagged, by one cell: J-core seed 1, joint N = 24 EMA plan TV 0.176 against the uniform oracle's 0.121, 0.005 over the 0.05 tolerance. It decides no hypothesis.

### What we learned

- **The kind of action noise does not change any finding of this report.** The trained network still loses the motion noise where it is accurate, still shows the order × anticipation error, still leaks nothing, and the standard variance fixes still over-disperse.
- **Where the sampler decides each action in one step, either kind of noise can be used.** Where actions are revealed gradually with few steps, test both: uniform trades plan accuracy for fewer impossible action orders.
- **The uniform networks are slightly less accurate at high noise** (3–4% overall). This shows up as a small, consistent excess in the coarsest cells.
- **Limits:**
  - one network per kind of noise outside J-core;
  - only γ = 1 (and γ = 2 for one joint variant);
  - only E's samplers; no sampler designed for uniform noise was tried;
  - the Gemini review agreed with every reading here (`REVIEW-20261201-E-UNIFORM-FULL`).

---

## Appendix A. Reproduce

```bash
# train (GPU, per run; tests first)
sbatch --export=ALL,STEPS=100000 --array=0-5 scripts/submit_e_train.sh runs
# sample (GPU) and score (CPU), per run r
sbatch --export=ALL,RUN=<run> scripts/submit_e_eval_sample.sh
sbatch --partition=long --exclude=xcng1 --array=<4r>-<4r+3> scripts/submit_e_eval_metrics.sh
# oracle B0 matched contrast (CPU)
sbatch --partition=long --exclude=xcng1 scripts/submit_e_h2_b0.sh
# verdicts (torch-free, local on the pulled JSON)
python3 -m scripts.dataset_e_learned_verdicts
# §11, uniform action noise: every stage (train, sample, score, oracle grid,
# bootstrap) in dependency order by one small driver job
sbatch --partition=long scripts/submit_e_uniform_all.sh
python3 -m scripts.dataset_e_uniform_full_verdicts
python3 -m visualization.plot_dataset_e_kernels
```

## Appendix B. Log entries

| Entry | What |
|:--|:--|
| `PLAN-20261128-E-LEARNED` | hypotheses, cells, budget frame |
| `EXP-20261128-E-PROFILE` | GPU profile |
| `DEC-20261128-E-LEARNED-CHOICES` | precision, seeds, open-loop, floor rules |
| `IMPL-20261128-E-TRAIN`, `IMPL-20261128-E-EVAL` | trainer; evaluation |
| `FIX-20261128-E-STEP-RULE`, `EXP-20261128-E-PILOT` | step rule; pilot |
| `REVIEW-20261128-E-LEARNED-DEBATE`, `AMEND-20261128-E-LEARNED-EVAL`, `IMPL-20261128-E-AMEND-EVAL` | pre-data review and binding amendment |
| `EXP-20261128-E-H2-B0` | frozen H-E2 thresholds |
| `EXP-20261129-E-LEARNED` | results and verdicts |
| `PLAN-20261129-E-FOLLOWUP`, `EXP-20261129-E-FOLLOWUP` | exploratory follow-ups and results |
| `PLAN-20261129-E-PERCALL`, `EXP-20261129-E-PERCALL` | one call's error against the exact posterior mean |
| `FIX-20261129-E-REPORT-NUMBERS` | corrections from the report review |
| `PLAN-20261130-E-UNIFORM-FULL`, `IMPL-20261130-E-UNIFORM-FULL` | the repeat with uniform action noise: predictions and code |
| `AMEND-20261201-E-UNIFORM-NA`, `EXP-20261201-E-UNIFORM-FULL`, `REVIEW-20261201-E-UNIFORM-FULL` | its amendment, verdicts and review |

> End of the document.
