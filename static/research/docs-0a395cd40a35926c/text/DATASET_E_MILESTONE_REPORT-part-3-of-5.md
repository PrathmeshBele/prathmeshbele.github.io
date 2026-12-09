> Plain text version of "Dataset E: Action Plans with Amounts and Anticipatory Motion", part 3 of 5. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-2-of-5.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-4-of-5.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_MILESTONE_REPORT.html)

### 6.5 Follow-ups: where the network's error comes from

All exploratory, pre-registered before running, and none can change a verdict.

**One call against the exact answer** (`run_dataset_e_percall.py`). 500 law rows are noised exactly as a sampler call would noise them, and the network and the exact posterior mean are asked for $\hat x_0$ on the same input. The difference is the network's error alone. (The oracle's own repeat noise is at most $7 \times 10^{-6}$, far below.)

![Per-call error](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig76_percall.png)

**Figure E11. One network call compared with the exact posterior mean, J-core.** Left: the squared difference in model units by call noise time; block_dec calls (orange) err 5–25 times more than plan_seq calls (grey) at t = 1, and the error falls 6–24 times by t = 0.25. Right: the same error read as object motion noise. A single block call at t = 1 already gives about 2–3 times the law's object motion noise, where the exact mean gives essentially none. (`fig76_percall`)

What it shows:
1. **One high-noise call is enough to cause the few-call failure.** It is not something that builds up along the sampler.
2. **The object is not predicted worse.** In model units the error is similar for the arm, the gripper and the object. The object only *looks* worst because its law noise (0.005) is tiny, so the same error counts as several units of motion noise.
3. **Block calls err much more than plan_seq calls**, even though a block call sees the clean past. That fits the block patterns getting little training (each block pattern is about 1.4% of training), but only a retraining could prove it.

**Where the error sits in full sampler runs** (exact recovery split by coordinate and phase): in block_dec N = 1–2 mostly the object (74–81% of the excess at N = 2); in joint N = 4 mostly the arm's act phase in two of three J-core seeds and F-core, because that sampler reveals actions while the motion is still noisy.

**Direct leak test.** In law J the next action is chosen partly by how close the prepared arm is to its starting pose, so the law itself ties the arm to the next action. That tie measures −10.1 to −10.4 in J-core and −0.1 to −0.2 in J-no-anticipation. The network reproduces J-core's tie, and in J-no-anticipation (plan_seq N = 20) its tie is within 2 standard errors of the law's in both mean arms: **no evidence of a leak**, and any difference is under 1% of real anticipation.

---

## 7. Denoising, step by step

The sections above score finished rows. This section opens the sampler and looks at what happens in between. Two small illustration jobs (no hypothesis; they cannot change any result above) recorded the reverse runs call by call.

### 7.1 There and back: noising and denoising on one axis

The first picture puts the forward process and the reverse sampler on **one time axis**: real rows are noised from clean to pure noise (left half), and the samplers take noise back to clean rows (right half). It follows one quantity that shows the motion noise directly: **the object's jitter while nothing touches it**. During the 8-step approach the object moves only by its random steps (size 0.005), so the size of its steps there is pure motion noise. It is measured per row as the typical size (root mean square) of the object's 7 steps inside the approach, in model units, and divided by the median over real rows, so a typical real row gives 1. The job (`scripts/run_dataset_e_roundtrip.py`, J-core, joint sampler, 300 rows, every call of every row recorded) ran both kinds of action noise of §9 for the exact sampler B3, the exact mean step B0 and the seed-0 network's mean.

![There and back](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig92_there_and_back.png)

**Figure E12. There and back, J-core, joint sampler with 24 steps.** Top: the object's jitter while untouched (log scale; real rows = 1); lines are medians over 300 rows, bands the 10–90% range. Left half: real rows noised (grey). Right half: the reverse runs. The dotted line is the forward median mirrored: an exact sampler must retrace it, because at every noise level its rows are distributed exactly like real rows noised to that level. The inset zooms on the last quarter. Bottom: the action tokens as shares: hidden (grey), showing the row's true action (forward) or final action (reverse) (blue), or another action (pink); in the reverse half the shading is the exact sampler's, and the dashed lines give the mean step's and the network's share of final actions. Rows that stop on a grammar break are left out (1 of 300 for the mean step and the network under masking). Left column masking, right column uniform noise. (`fig92_there_and_back`)

What it shows:
- **On the way in,** the jitter grows about a hundredfold as noise is added, under both kinds of noise (the continuous noise is the same).
- **On the way back, all three samplers are indistinguishable until the very last step.** As long as noise is left, the noise in the state hides the tiny jitter, and every sampler follows the mirrored forward curve.
- **The last step decides the motion noise.** The exact sampler lands on the law's value (median 1.01 under masking, 0.99 under uniform noise). The mean step lands at 0.23–0.24 and the network at 0.27: about a quarter of the jitter, or 5–7% of its variance. This is the algebra of §5.1 made visible: a small-noise direction is only "seen" once the noise level falls to its size, which with a coarse grid happens only at the last step, and the last step adds no noise.
- **The actions mirror the forward process too.** Under masking the share of hidden actions falls back from all to none; under uniform noise the share of shown actions that are the final ones climbs back from 1 in 5 to all. The mean step and the network (dashed lines) follow the exact sampler closely here.

### 7.2 Round trips: what comes back?

The second picture starts from real rows instead of pure noise: each of 300 rows is noised to a time t0 (0.25, 0.5 or 0.75), then sampled back to clean with the same step size as an 8-step run (2, 4 or 6 steps). Both kinds of action noise and all arms start from the same noised positions and the same choice of which actions are corrupted (hidden under masking, replaced by a random action under uniform noise).

![Round trips](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig93_round_trip.png)

**Figure E13. Round trips, J-core, joint sampler.** Top: one row: the original, the row noised to t0 = 0.5 (dots: the noisy positions; actions hidden as ? or replaced by random ones), and the row brought back by each sampler, under masking (upper) and uniform noise (lower). Bottom, over 300 rows: the share of rows whose plan came back, the motion noise of the brought-back rows (law = 1, log scale), and the share of corrupted actions that came back as the true action. Solid lines and filled dots: masking; dashed lines and open diamonds: uniform. (`fig93_round_trip`)

What it shows:
- **The plan comes back; the motion noise does not.** From t0 = 0.25 and 0.5 every sampler restores the plan in 99–100% of rows. But the brought-back rows keep only 0.11–0.12 of the motion noise with the mean step and 0.16–0.18 with the network, against 0.99–1.01 for the exact sampler, at every t0. Starting closer to the clean row does not help the mean step: the loss happens in its own last step.
- **From t0 = 0.75 some plans are lost**, for every sampler including the exact one: 78–79% come back under masking and 71–75% under uniform noise; about 90% of the corrupted actions come back as the true action. This is information destroyed by the noise, not a sampler error, since the exact sampler loses at least as many.
- **At the same noise time, uniform noise destroys a little more of the plan than masking** (exact sampler: 71% against 79% of plans kept from t0 = 0.75, 300 rows). It must: a uniform-noised action can be made from a masked one by replacing each ? with a random action, so it cannot carry more information, and a random wrong action gives no warning that it is wrong.

### 7.3 One row, call by call

The earlier job (`scripts/run_dataset_e_trajectories.py`, job 1230170, 14 CPU tasks, all tests passed) ran J-core and J-no-anticipation through six cells: plan_seq N = 20 and 4, block_seg N = 1 and 8, block_dec N = 2, joint N = 8. It used the oracle rungs B0, B1, B2c and B3 and the seed-0 network's mean (EMA) and diag arms. Every arm in a cell starts from the **same initial noise**. For 4 rows the job records each call's noisy input, clean estimate and actions (`TracingSampler`); for 300 rows it keeps the finished rows with their recovered step draws and prepared-arm readouts. Its motion-noise values reproduce the oracle grid: B0 at plan_seq N = 4 keeps 0.051 (grid 0.051), and B1, B2c and B3 sit at 0.99–1.01 in every cell but one: B1 in J-core block_seg N = 1 gives 1.22, the bridging of §5.3.

![Denoising one row, plan_seq N = 20](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig79_denoising_J-core.png)

**Figure E14. One J-core row through plan_seq N = 20.** Each panel row is an arm; the columns are the call's clean estimate at t = 1, 0.75, 0.5 and 0.25, and the finished row. Light dots are the noisy input, the blue line the gripper path of the estimate, the dashed line the object. The plan is drawn in the first four calls. B0, B1 and both network arms draw the same plan from the same noise (PUSH > REACH > PUSH > PUSH); B3 draws its plan from the exact posterior's own random stream and gets a different one.
- **B3** (top) shows a complete, realistic episode already at t = 1, because each call draws a full exact sample; later calls only refine it.
- **B0 and the network mean** are almost indistinguishable: straight, smooth segments from the first call to the last. This is the missing motion noise of §5.1 and §6.3 seen directly.
- **B1** follows the same plan with small wiggles: the motion noise is put back.
- **diag** (bottom) is a tangle at t = 1 and still visibly jittery at the end: independent per-coordinate noise.

![Denoising one row, block_seg N = 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig80_block_seg_J-core.png)

**Figure E15. One J-core row through block_seg N = 1:** the clean estimate after each block call (each block is finished in that one call). The actions above each panel are those drawn so far. Look at the transition at the end of each block: it must prepare for an action that is not drawn yet. B0 and the network mean draw the same row and the same plan (PUSH > REACH > REACH > ...), the plan B0 collapses onto in Figure E8. B1 and B3 draw a GRASP > PLACE plan with law-like motion in this row; the 300-row readout below shows where B1 goes wrong.

![Prepared arm before each decision](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig81_readout.png)

**Figure E16. Where the arm is before decisions 2–4, coloured by the action that follows** (300 rows per panel; top J-core, bottom J-no-anticipation). This is the clearest picture of the order × anticipation error:
- **Law rows** (left): one tight cluster per next action in J-core; one neutral cluster (plus the closed grip before PLACE) without anticipation.
- **B0, block_seg N = 1:** every row is at **one point**. The transition is finished in one mean step before the next action exists, so all rows prepare for the same thing: the collapse of §5.3.
- **B1, block_seg N = 1:** the clusters are smeared and bridged. The one Gaussian puts rows between pre-poses, which is why 52–70% of its rows were impossible.
- **B3, block_seg N = 1:** the law's clusters. The order is not the problem for an exact sampler; it is the problem for a mean or Gaussian step.
- **Network mean, block_seg N = 1:** collapsed to one point, like B0.
- **Network mean, block_dec N = 2:** each transition follows its action, so the clusters come back, but they are tighter than the law's: the missing motion noise again.
- **J-no-anticipation** (bottom): there is nothing to anticipate, so B1 and B3 match the law; B0 and the network still shrink the cloud to a point, the missing noise without the order error.

![Recovered step draws](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig82_step_draws.png)

**Figure E17. The hidden random draws behind each row's motion, J-core plan_seq N = 4.** Left: histograms of the recovered step draws (log scale); right: their root mean square (law = 1). Law rows, B1 and B3 lie on the same standard-normal curve (rms 1.00). B0 is a narrow spike (rms 0.23, that is 0.051 of the variance), and the network mean is a little wider (rms 0.37). The diag arm is flat and wide (rms 7.8, many draws beyond ±5). This is the motion-noise metric of §4, drawn as a picture.

## 8. How general is the main failure? The sampler-configuration check

E's samplers all use stochastic DDPM steps on an evenly spaced grid. A closed-form check (`EXP-20261129-E-DDIM`; exact Gaussian mean, plan already decided) compared other configurations at matched calls (`ddim_variance_map`, `heun_variance_map`):
- E's configuration is the **worst** tested: 0.17–0.18 of the motion noise at N = 16.
- A deterministic second-order sampler (Heun) on a grid dense near t = 0 keeps **0.94–0.99 at 31 calls**. (Call counts: this solver's first step needs no network call and its last is a plain Euler step, so 16 steps use 29 calls; the tables count 31, which slightly overstates its cost. Its first step is a first-order DDIM step, so the small-N Heun numbers carry that error.)
- At about 16 calls, no configuration tested keeps more than about two thirds; stochastic DDPM at most 0.48.

So the missing-motion-noise finding is real **in the few-call regime** and for E's sampler configuration. It does not hold for a well-configured deterministic sampler at about 30 calls, at least in this idealised case. The order × anticipation error (§5.3) and the wrong shape of per-coordinate variance fixes (§5.5) do not depend on this caveat: they are about the order and about the covariance's shape, not about the grid.

---

## 9. Does the kind of action noise matter? Masking against uniform

Everything above adds noise to an action by **hiding** it (masking). The other common choice is to **replace** it by a random action ("uniform" noise). The user plans to use either one in later work, so on 30 November – 1 December we repeated the whole of E with uniform noise: every oracle cell, six newly trained networks, and every learned cell. The predictions and the rule for "similar" were written down before any data (`PLAN-20261130-E-UNIFORM-FULL`); the results are in `EXP-20261201-E-UNIFORM-FULL`.

**The answer in one paragraph.** For most of E the two kinds of noise give the same results, with the exact oracle and with trained networks. They differ in one place: samplers that reveal the actions gradually (joint, plan_first) with few steps (N up to about 12). There, neither kind wins. Uniform noise gives far fewer impossible action orders in the joint sampler, but its plan frequencies drift further from the truth; in plan_first it is mostly worse. Every main finding of §5–§8 is the same under both.

### 9.1 Two ways of adding noise to an action

At noise time $t$, an action is corrupted with probability $p = 1 - (1-t)^\gamma$ under both kinds of noise. The number $\gamma$ sets the pace: with $\gamma = 1$ (the default) the chance grows evenly with $t$, and with $\gamma = 2$ actions are corrupted sooner. What "corrupted" means differs:

| | Masking (used in §1–§8) | Uniform |
| :--- | :--- | :--- |
| a corrupted action becomes | a special MASK token | one of the 5 actions, drawn at random (it can be the true one by chance) |
| in symbols, $q(a_t = k \mid a_0)$ | $1-p$ for $k = a_0$; $p$ for MASK | $(1-p)\,\mathbf 1[k = a_0] + p/5$ |
| does the network know which actions are corrupted? | yes: it sees the masks | no: every action looks real; it only knows each action's corruption chance $p$ |
| during sampling | a hidden action stays hidden until it is revealed, then it is fixed | every action can still change at every step, until the last |

![Forward noising of the actions](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig89_kernel_forward.png)

**Figure E18. Adding noise to one row's actions under both kinds of noise.** Left: the four actions of one J-core row at five noise times, three random draws each. The same random numbers decide which actions are corrupted under both kinds, so the same boxes change. Masking hides them (?); uniform noise shows a random action instead, often a wrong one (pink), sometimes the true one by chance. Right: the chance that an action is corrupted is the same for both (grey). The chance that the shown action is the true one falls to 0 under masking but only to 1/5 under uniform noise, because a random draw can hit the true action. The motion part is noised exactly as in Figure E4 under both. (`fig89_kernel_forward`)

The uniform reverse step is in `uniform_reverse_probs`; the network gets $p$ as each action's noise input (`LearnedDenoiserE`), and training draws the random replacements in `noise_rows`. Under uniform noise the action part of the loss covers every action that might be corrupted, divided by the expected number of corrupted actions, so that its size matches masking's.

**Why half the samplers cannot tell the two apart.** plan_seq, block_seg and block_dec decide each action **in one step**, from fully noised straight to decided. A fully noised uniform action is a pure random draw: it carries no information, exactly like a mask. And the decided action is drawn from the same probabilities in both cases. So for these samplers the two kinds of noise produce **the same law**. That makes them a built-in check of the comparison itself: if the rule ever called them "different", the rule would be wrong. Only joint and plan_first, which reveal actions gradually over several steps, can truly differ.

### 9.2 What was run

- **Exact oracle:** all 268 cells of the oracle grid (§5) under uniform noise, with the same rows and seeds. A new exactness check (XU2: the exact sampler B3, which must reproduce the law at any N, run through the joint sampler with $\gamma = 2$) passed in all four settings.
- **Six new networks:** the same architecture, data, recipe and 100,000 steps as §6.1, trained with uniform noise. Each took about 3 hours on the faster GPU type (H100) or 5 on the slower one (A100).
- **Learned cells:** the same 13 cells × 4 arms as §6, plus 4 extra cells (joint with $\gamma = 2$ at N = 4 and 8, plan_first at N = 4 and 12), for both kinds of noise.
- **Uncertainty:** every stored cell was resampled 200 times by rows (a "row bootstrap", `boot_dataset_e_cells.py`).

### 9.3 How "similar" was decided

For every cell, seven measures were compared: rows with an impossible action order, impossible rows, too-smooth rows, plan error, motion noise, and the decision calibration and log score. For each, the difference $d$ = uniform − masking, with its uncertainty, falls into one of three classes (`dataset_e_kernel_compare.py`):
- **similar:** the 90% range of $d$ lies inside a margin fixed in advance, for example ±0.02 for the share of impossible action orders and ±0.05 for plan error;
- **different:** the 95% range of $d$ excludes zero *and* the difference is bigger than the margin. The direction says which kind of noise is **closer to the law**;
- **unclear:** anything else (usually: not enough rows to decide).

For J-core the three network seeds are averaged, and the uncertainty includes how much the seeds disagree. The other settings have one network per kind of noise, so their uncertainty covers row noise only: a difference between two individual training runs can show up there as "different".

Two small corrections are on record. Two averages over decisions 2–4 (of the calibration error and of the log score) do not exist in one oracle cell, because F-core block_seg N = 1 never reaches a free decision 3, and the same holds for its two network-mean arms. The rule had counted them as missing data, which would have blocked two predictions forever. They are now marked "not applicable" (`AMEND-20261201-E-UNIFORM-NA`), and both readings are reported below.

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

> End of part 3 of 5. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-4-of-5.md
