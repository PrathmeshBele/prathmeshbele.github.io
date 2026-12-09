> Plain text version of "Dataset E, Learned Phase: What a Trained Network Does with Action Plans and Anticipatory Motion", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT_pre-uniform_20261201-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_LEARNED_REPORT_pre-uniform_20261201.html)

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

> End of the document.
