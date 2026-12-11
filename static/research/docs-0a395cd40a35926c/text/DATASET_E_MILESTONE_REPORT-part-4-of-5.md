> Plain text version of "Dataset E: Action Plans with Amounts and Anticipatory Motion", part 4 of 5. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-3-of-5.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-5-of-5.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_MILESTONE_REPORT.html)

### 9.4 With the exact oracle

![Where the two kinds of noise agree](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig83_kernel_summary.png)

**Figure E19. How often the two kinds of noise agree.** Each bar collects comparisons (one cell, one measure); grey = similar, hatched = unclear, blue = masking closer to the law, orange = uniform closer. Top four bars: exact oracle. Bottom four: trained networks (§9.5). (`fig83_kernel_summary`)

- **Samplers that draw each action in one step:** 0 differences in 1,118 comparisons (99% similar, the rest unclear). The built-in check passes. (The prediction O-1 below counts 1,090 of them: it leaves out block_seg N = 2, which had already been looked at in the first small test.)
- **B2 and B2c** (the plan is drawn first): 0 differences in 168.
- **joint and plan_first with more steps** (N ≥ 14 for joint, N ≥ 22 for plan_first): 0 differences in 252.
- **joint and plan_first with N up to 12:** 93 of 336 comparisons differ, and they point both ways (56 favour masking, 37 uniform).

![The joint trade-off](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig84_kernel_joint.png)

**Figure E20. The joint sampler: a trade-off at few steps.** Top: the share of rows whose action order breaks the grammar (for example, something other than PLACE after GRASP). Bottom: plan error minus what real data rows give at the same row count (0 = as good as real data). Lines: exact oracle B0; diamonds: trained networks (mean, EMA; J-core averaged over 3 seeds). Blue = masking, orange = uniform. (`fig84_kernel_joint`)

The joint sampler shows a clear trade-off between N = 2 and 8, the same in all four settings:
- **Uniform noise almost removes impossible action orders:** at N = 2 the share falls from 0.20–0.27 to 0.03–0.15, and at N = 4 from 0.07–0.09 to 0.00. A likely reason (not tested separately): under masking, several hidden actions can be revealed in the same step, each from its own probabilities, and nothing checks them against each other afterwards. Under uniform noise every action stays open to change until the last step, so a conflicting pair can still be repaired.
- **But uniform noise gets the plan frequencies more wrong:** at N = 2 the plan error rises from 0.29–0.50 to 0.55–0.81 (J-core 0.504 → 0.814).
- At one step both are equally bad. By N = 8–24 both lines meet.

![plan_first](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig85_kernel_plan_first.png)

**Figure E21. The plan_first sampler: share of rows with an impossible action order.** Same colours as Figure E20. (`fig85_kernel_plan_first`)

In plan_first, uniform noise is **worse** at N = 2 and 4 in every setting (J-core N = 2: 0.454 against 0.345), and the two come together by N = 22–42. At moderate N the first run pointed the other way in some settings: in J-no-anticipation, uniform had fewer impossible orders at every N from 7 to 42 (N = 7: 0.096 against 0.126), and in F-core at N = 22 and 42. The trained networks show the same sign there (N = 12: 0.050 against 0.072). Each of these two cells was only just over the margin on its own. A confirmation run with ten times more rows (§9.9) found the effect real but small (about 1.3 points), and **not** specific to that setting: F-core shows a smaller version, while J-core and open-loop go the other way.

### 9.5 With trained networks

![Both kinds of noise side by side](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig88_kernel_side_by_side.png)

**Figure E22. The two kinds of noise side by side, J-core, per sampler.** Top: motion noise kept (law = 1, log scale); bottom: plan error above what real data rows give. Thick blue: masking oracle; dashed orange: uniform oracle; diamonds: trained networks (mean, EMA, three seeds averaged). In plan_seq, block_dec and block_seg the two lines lie on top of each other, and so do the diamonds: the same law gives the same results. (plan_seq's plan error stays below 0.03 everywhere, so its wiggles are row noise.) Only joint separates, at N = 2–4. The main failure of §5.1, motion noise far below 1, is the same under both. (`fig88_kernel_side_by_side`)

![Network against network](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig86_kernel_scatter.png)

**Figure E23. The uniform network against the masking network, cell by cell,** for the samplers that draw each action in one step (every arm, every setting). On the line = identical. Left: motion noise (log scale; the variance-fix arms sit near 10–7,000, equally exploded under both). Middle: plan error. Right: share of too-smooth rows. (`fig86_kernel_scatter`)

- **Where the law is the same, the networks agree.** In J-core, where the three seeds give a fair measure of training noise, there are **0 differences in 280 comparisons**. In the one-network settings there are 22 in 836 (Figure E23, the few points off the line). All 22 are at N ≤ 4 in the block samplers, they point both ways, and the same network can flip sign between its raw weights and its averaged (EMA) weights (F-core block_dec N = 2: +0.18 raw, −0.22 EMA in too-smooth rows). So they are differences between two individual training runs, not between the kinds of noise.
- **In joint and plan_first, the networks repeat the oracle's trade-off** (diamonds in Figures E20 and E21). For example, J-core joint N = 4 (EMA, three seeds averaged): impossible orders 0.005 against 0.095, plan error 0.437 against 0.327.
- **The main findings do not change.** The missing motion noise (H-E1), the absence of a leak (H-E4) and the over-dispersion of the variance fixes (H-FIX) come out the same.
- **One small difference runs in a consistent direction.** In all 16 J-core motion-noise readouts of H-E1 (the missing-motion-noise test), the uniform networks keep a little more motion "noise" than the masking networks, by 0.003 to 0.35. None is called "different". Two are above the margin on average (joint N = 4 and 8, raw weights), but one seed drives them and their range includes zero; five readouts are unclear. In the coarsest cells this extra is the network's own error, not real motion noise (§6.3), and it matches the uniform networks' higher error at high noise levels (Figure E24). It is also why H-E1's rule fails in 37 of 96 checks under uniform noise against 27 under masking: all 10 extra failures are in the coarsest cells (block_dec N = 1–2, joint N = 4–8). H-E2 passes under uniform noise and failed under masking, but only because one masking seed fell just short of its 0.10 threshold (0.0885); averaged over the three seeds the two kinds of noise give the same contrast (0.128 against 0.118).
- **The uniform networks ignore pure-noise actions,** as they should: redrawing the fully random actions moves the network's output by at most 0.5%.

![Training, both kinds of noise](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig87_kernel_training.png)

**Figure E24. Training under both kinds of noise.** Left: holdout motion error of J-core seed 0 (note the zoomed axis: the final gap is 3.6%). Right: the final error of the uniform network divided by the masking network's, by how noisy the coordinates are, for all six runs. (`fig87_kernel_training`)

Both trainings settle: over the last 30,000 steps the motion error on held-out rows moved by only 0.05–0.14%, under both kinds of noise. The uniform networks end with a **3–4% higher motion error in every setting**, and almost all of it is at the noisiest levels (up to 7% there, nothing below the middle). A plausible reason, not established: a mask tells the network which actions are missing, while a random action has to be recognised as noise first. The training losses on the actions cannot be compared between the two, because uniform's counts more actions.

### 9.6 Denoising step by step under both kinds of noise

Figures E12 and E13 (§7.1–7.2) already show both kinds of noise on one time axis and in round trips. To see the difference call by call, the step-by-step job of §7.3 was run again with uniform noise (job 1241979, 10 CPU tasks, illustration only, no hypothesis). It ran joint N = 4 and 8 and plan_seq N = 4, in J-core and J-no-anticipation, for the exact rungs B0, B2c and B3 and the uniform networks. Each run started from **the same initial noise as its masking twin**.

![Actions call by call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig90_kernel_actions.png)

**Figure E25. The actions the denoiser sees before each call: one J-core row through the joint sampler with 8 steps.** Grey ? = hidden; light = already the row's final action; pink = a different action that will still change; blue = the final actions.
- **Under masking,** an action stays hidden until it is revealed, and then it never changes. In this row, two of the four actions are revealed together at the very last step, each drawn on its own.
- **Under uniform noise,** all four positions show an action from the first call, random at first. They keep changing until the plan settles in the last calls.
- This picture fits the likely reason for the joint trade-off of §9.4: uniform noise can still repair a conflicting pair of actions late, and masking cannot. It is one row, so it illustrates the idea; it does not test it.

(`fig90_kernel_actions`)

![Motion call by call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig91_kernel_denoising.png)

**Figure E26. The call's clean motion estimate along the same runs.**
- At call 1 the exact sampler's estimate is identical under both kinds of noise: a fully random action carries no information, just like a mask.
- After that the runs part ways, because they settle on different plans.
- Under both kinds of noise the exact mean step and the network mean draw smooth, straight segments (the missing motion noise of §5.1), while the exact sampler keeps its small wiggles.

(`fig91_kernel_denoising`)

The 300 finished rows of the same runs (joint N = 8) agree with the main grid:
- **The motion noise is the same under both kinds of noise:** exact mean step 0.108 against 0.107 in J-core, exact sampler 0.994 against 0.998.
- **Impossible action orders disappear under uniform noise:** from 4 and 7 rows of 300 (J-core, J-no-anticipation) to 0 for the exact mean step, and from 1 and 10 to 0 for the network mean.

The joint runs of this job (8 and 4 calls) are played back as robot episodes in the [rollout gallery](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ROLLOUT_GALLERY-part-1-of-2.md) (kinds C and D; §7.4), with F-core added from a later run of the same job.

### 9.7 Verdicts at a glance

| Prediction (fixed in advance) | Verdict | In plain words |
| :--- | :--- | :--- |
| O-1: one-step-action samplers agree under the oracle | holds (as first written: incomplete, because of the 2 non-existent averages) | 0 differences in 1,090 comparisons; 99% similar |
| O-2: no unexpected differences in the new joint and plan_first cells | **fails** (1 of 132 checks) | J-no-anticipation plan_first N = 7: uniform has fewer impossible orders than predicted possible |
| O-3: B2c agrees | holds | 0 differences in 84 |
| O-4: the uniform oracle is exact | holds | in all four settings |
| L-1: one-step-action samplers agree with networks | holds (as first written: incomplete, because of 4 non-existent averages) | 22 of 1,116 different (2.0%, limit 5%); 94.9% similar among the comparisons with enough rows to decide (needed 80%) |
| L-2: networks do not reverse the oracle's direction | **fails** (1 cell) | the same J-no-anticipation plan_first effect, at N = 12; it matches that setting's oracle |
| L-3: the J-core hypothesis readouts agree | holds | 0 of 26 different; 9 unclear |

Both failures come from one small effect the predictions did not foresee: they assumed uniform plan_first is worse everywhere, as it is at few steps. A Gemini review agreed with every reading in this table (`REVIEW-20261201-E-UNIFORM-FULL`). The later confirmation run of §9.9 (reviewed separately, `REVIEW-20261202-E-UNIFORM-CONFIRM`) shows that at moderate N uniform plan_first is slightly better in two settings (J-no-anticipation and F-core) and worse in the other two.

### 9.8 What this means for choosing between them

- **Either kind of noise is fine** for samplers that decide each action in one step (plan_seq, block_seg, block_dec), for samplers that draw the plan first (B2, B2c), and for any sampler with enough steps (about 14 or more for joint, 22 for plan_first).
- **Test both** if you reveal actions gradually with few steps. Uniform noise trades plan accuracy for fewer impossible action orders in the joint sampler. In plan_first it is worse at few steps. At moderate step counts it is slightly better in two settings (about 1 point on average) and worse in the other two (2–3 points on average, up to 5 points at N = 7), so the sign depends on the setting (§9.9).
- **None of E's conclusions depends on the choice.** The missing motion noise, the order × anticipation error and the wrong shape of the variance fixes appear under both.

### 9.9 Settling the plan_first question: a confirmation run

The two failed predictions (O-2 and L-2) pointed at one small effect: in J-no-anticipation, plan_first with uniform noise had fewer impossible action orders at moderate step counts. Each result was borderline on its own. So the oracle cells were run again with **10,000 fresh rows per cell**, ten times the first run, under both kinds of noise, in all four settings, at N = 4, 7, 12 and 22. The predictions and the rule were written down first (`PLAN-20261201-E-UNIFORM-CONFIRM`, revised twice after a Gemini review, all before any data). The results are in `EXP-20261202-E-UNIFORM-CONFIRM`. The run took 12.8 CPU-hours of sampling and scoring (estimated beforehand at about 22) (`run_dataset_e_uniform_confirm.py`, `dataset_e_uniform_confirm_verdicts.py`).

![The confirmation run](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig94_kernel_confirm.png)

**Figure E27. plan_first: uniform minus masking, the share of rows with an impossible action order.** One panel per setting. Open circles: the first run (1,000 rows); black diamonds: the confirmation (10,000 fresh rows); bars: 95% ranges. Below 0 (orange tint), uniform noise has fewer impossible orders; above 0 (blue tint), masking has fewer. The grey band is the ±0.02 margin we call meaningful. The panel title gives the average over N = 7, 12 and 22. (`fig94_kernel_confirm`)

What it shows:
- **The effect is real, but small.** In J-no-anticipation, averaged over N = 7, 12 and 22, uniform noise has 1.3 percentage points fewer impossible orders (95% range 0.9 to 1.7). That is inside the 2-point margin.
  - At N = 7 the effect shrank from the first run's 3.0 points to 0.75. That first value was the most extreme of four and partly luck, as predicted.
  - At N = 12 and 22 it is 1.5–1.7 points. At N = 12 the 90% range (1.1 to 2.2 points) does not quite rule out a little more than 2.
- **It is not specific to J-no-anticipation.** F-core shows a smaller version: 0.6 points (95% range 0.2 to 1.0). In J-core and open-loop it goes the other way: uniform noise has 2.0 and 2.6 points *more* on average, and at N = 7 3.3 and 4.9 points more.
- **At N = 4, uniform noise is worse in every setting,** by 2.1 to 7.6 points, as in the main grid.
- **Fewer impossible orders is not the whole story.**
  - Where uniform noise has fewer (J-no-anticipation and F-core), its plan frequencies are further from the law at every N. For example, in F-core at N = 7 the plan error is 0.082 against 0.059, where real rows give 0.046. That is the same trade-off as in the joint sampler (§9.4).
  - In J-core uniform noise is worse on both counts.
  - These plan errors come from two chunks per cell, so they carry no uncertainty and are descriptive only.
- **A pattern, not an explanation.** The two settings where uniform noise helps are the two where the arm's preparing motion carries no information about the next action. In F-core the choice ignores the arm altogether; in J-no-anticipation the arm waits at a neutral pose instead of preparing. They are also the two settings whose decisions are most predictable. With four settings this is a description; it was not tested.

| Prediction (fixed in advance) | Verdict | In plain words |
| :--- | :--- | :--- |
| P-C1: real but small in J-no-anticipation | holds | average −0.013 (95% range −0.017 to −0.009), inside the margin; N = 7 shrank to −0.0075 |
| P-C2: no uniform advantage in the other settings | **fails** | F-core shows a small one (−0.006, range −0.010 to −0.002); J-core and open-loop go the other way |
| P-C3: larger in J-no-anticipation than in J-core and open-loop | holds | differences −0.033 and −0.039, both clearly below 0 |

**Checks:**
- The two halves of every cell agree; they used independent random seeds and independent random scrambles for the oracle's numerical integration. The largest gap is 2.0 standard errors over 32 checks.
- The motion noise is the same under both kinds of noise in every cell (within 0.7%), as it must be, because the motion stage is the same.
- One cell (open-loop N = 12) sits exactly on the margin (0.0200); it counts as unclear, not different.

A Gemini review agreed with every reading here (`REVIEW-20261202-E-UNIFORM-CONFIRM`).

---

## 10. What E taught us

### 10.1 The main lessons

1. **The posterior-mean step's loss of spread (the "W4" weak link of Datasets A–C) is now measured on trajectories, with exact oracles, and transfers to trained networks.** On E it shows as missing *fine* motion noise: rows that are too smooth to be real, a failure that per-coordinate or decision-only metrics would not see.
2. **Few-call networks fail differently from the exact mean.** With one or two calls per block, a trained network adds its own deterministic error, magnified on low-noise coordinates. Scoring it against "law noise = 1" can make that error look like success. Exact recovery of the hidden draws, together with the impossible-row share, tells the two apart.
3. **Order matters when continuous tokens anticipate a discrete choice.** Finishing the anticipating motion before the choice forces a mixture posterior that neither a mean step nor a single Gaussian step handles at coarse budgets. Draw the choice first (block_dec, plan_seq), or give the motion enough steps for the modes to separate.
4. **Variance fixes must match the data's correlation structure.** For integrated quantities like trajectories, independent per-coordinate noise is catastrophically wrong (every row impossible), even while action calibration improves. The structure that is missing is local in time and plan-dependent.
5. **"Calibrated given the past" is not "right distribution".** A sampler can make every decision correctly given its own history and still produce the wrong plan frequencies, if that history is wrong.
6. **Hiding an action and replacing it by a random one give the same results, except when actions are revealed gradually with few steps** (§9). There the choice trades impossible action orders against plan accuracy. At moderate step counts plan_first keeps a difference whose sign depends on the setting: about 1 point in uniform noise's favour in two settings, 2–3 points against it in the other two (§9.9). None of the lessons above depends on it.

### 10.2 Process lessons

- A review before any data caught a verdict that could never have passed (it read a cell the evaluation never made).
- Pre-registered numeric rules can be too blunt (H-E1). The honest response is to leave the verdict as written and explain it, which this report does.
- A loss measured against the clean row cannot isolate network error per pattern; comparing with the exact posterior mean on the same input can (§6.5).
- Exact recovery of the hidden draws is a powerful diagnostic. It turned "the motion looks fine" into a number, and it located the error by coordinate and phase.
- Cells whose law is the same under both kinds of noise gave the comparison of §9 a built-in check: the rule found 0 differences in 1,118 of them, so its "different" verdicts elsewhere can be trusted.
- Two things to avoid in future predictions: a rule that counts a non-existent quantity as missing data (it can never pass), and a prediction that fixes one direction for every setting when the effect can change sign between settings.

### 10.3 What E hands on

A problem statement in three tiers is drafted ([problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)): (1) measure within-mode fine-variability loss at 16 calls or fewer on real data; (2) measure its consequence for discrete-decision calibration and feasibility; (3) only if both hold, a method. It is framed beyond robotics (robotics first, plus a second domain), and it waits for the user's confirmation and the approval of a Phase 3.0 audit. The literature review found the mechanism itself to be prior art; its "not found" verdicts are limited by a budget-stopped search.

---

## 11. Limits and loose ends

- **A toy with linear-Gaussian motion.** E shows which failures *can* happen when everything is known. It cannot show how large they are on real robot data: contact and holding switch by step index, not geometry, and there are no images.
- **Sampler configuration** (§8): the missing-noise failure is a few-call failure of stochastic DDPM on a uniform grid.
- **Seeds:** three network seeds in J-core, one each in F-core, J-no-anticipation and open-loop.
- **The few-call error's cause** is only partly established: one high-noise call, magnified by the object's noise scale. Whether block patterns need more training share would need a retraining.
- **Variance fixes are analogues.** E tested diagonal and scalar covariance shapes modelled on Improved DDPM, SN-DPM, NPR-DPM and Analytic-DPM (with oracle moments, and as learned heads), inside E's own parameterisation and schedule, not the full published pipelines.
- **No covariance-correct learned arm** was trained (scope decision `DEC-20261128-E-SCOPE`), so what a correctly shaped learned step would do on trajectories is open.
- **Not run:** J-weak, J-strong, J-sharp and J-soft (data exist), the long horizon, the causal-pyramid and partial-cascade samplers, a grammar-masked sampler.
- **Pre-registration flaws on record:** P-E5a's floor null was mis-scaled; P-E1's two-mode surrogate scored the wrong quantity; P-E7's algebra assumed a decided plan; H-E1's rule could not separate added error from restored noise; O-1 and L-1 counted non-existent averages as missing data; O-2 and L-2 fixed one direction for every setting.
- **The noise comparison (§9)** used one network per kind of noise outside J-core, so differences between single training runs show up there as "different". It tested $\gamma = 1$ (and $\gamma = 2$ for one joint variant) and only E's samplers; other corruption schedules, or a sampler built for uniform noise, were not tried. Why the joint trade-off happens is a likely explanation, not a tested one, and so is the pattern across settings in the plan_first confirmation run (§9.9).

---

## Appendix A. Reproducing and checking

All serious compute runs on the cluster; figures and verdict scripts may run locally on pulled results.

```bash
# push code (check `squeue -u <user>` first: a pending job runs the new code)
scripts/soc_push_dataset_e.sh
# data (CPU): calibration, splits, audit
STAGE=data sbatch --partition=long scripts/submit_e_phase1.sh
# oracle grid and stage 1 (CPU)
sbatch --partition=long --exclude=xcng1 scripts/submit_e_oracle.sh
sbatch --partition=long --exclude=xcng1 scripts/submit_e_step4b.sh
# learned phase: train (GPU), sample (GPU), score (CPU)
sbatch --export=ALL,STEPS=100000 --array=0-5 scripts/submit_e_train.sh runs
sbatch --export=ALL,RUN=<run> scripts/submit_e_eval_sample.sh
sbatch --partition=long --exclude=xcng1 --array=<4r>-<4r+3> scripts/submit_e_eval_metrics.sh
# denoising trajectories for §7 (CPU, illustration only)
sbatch --partition=long --exclude=xcng1 --array=0-13 scripts/submit_e_trajectories.sh
# §9, masking against uniform: every stage in dependency order, by one
# small driver job (it waits for free queue slots; ids in
# outputs/dataset_e/logs/uniform_all_jobs.txt)
sbatch --partition=long scripts/submit_e_uniform_all.sh
# §9.9, the plan_first confirmation run (CPU, 16 tasks, about 22 CPU-hours)
sbatch --partition=long --exclude=xcng1 --array=0-15 scripts/submit_e_uniform_confirm.sh
# §7.1-7.2, there and back and round trips (CPU, illustration only)
sbatch --partition=long --exclude=xcng1 --array=0-5 scripts/submit_e_roundtrip.sh
# §9.6, denoising step by step with uniform noise (CPU, illustration only)
sbatch --partition=long --exclude=xcng1 --array=0-9 --export=ALL,KERNEL=uniform scripts/submit_e_trajectories.sh
# pull, then verdicts and figures locally
scripts/soc_pull_dataset_e.sh
python -m scripts.dataset_e_oracle_verdicts
python -m scripts.dataset_e_step4b_verdicts
python -m scripts.dataset_e_learned_verdicts
python -m scripts.dataset_e_uniform_full_verdicts
python -m scripts.dataset_e_uniform_confirm_verdicts
python -m visualization.plot_dataset_e_story
python -m visualization.plot_dataset_e_trajectories
python -m visualization.plot_dataset_e_kernels
python -m visualization.plot_dataset_e_roundtrip
```

> End of part 4 of 5. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-5-of-5.md
