> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 1 of 8. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-2-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

# Hybrid Diffusion Research: Final Report on All Experiments

**Datasets A to F and the real robot data check (Phase 3.0)**

**Final version, 10 December 2026; updated 11 December** (Dataset E rollout animations, and the thesis-direction parts aligned with the pre-read of 11 December). It replaces the discussion brief of 4 December, which is kept in [`archive/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-1-of-4.md). Every number is copied from the dataset reports and the research log named in "Sources" at the end, except two small worked examples (§2.1, §3.2), which were computed for this report. No new experiment was run for this report.

**Who this is for.** A reader who knows diffusion models but does not know this project's names for things. Each name is explained the first time it appears, and §2 collects the main ones.

**How to read it.**
- §1 gives the whole story in two pages; §1.5 lists the results used in the thesis-direction pre-read, and a <span class="preread">Pre-read</span> tag marks each of them where it appears.
- §2 explains the shared tools and the main derivations once, so later sections can refer back to them.
- §3 to §11 take each experiment in the order it was done. Each has the same parts: what we asked, how it works, what we found, what it means.
- §12 puts it all together, §13 lists the decisions still open, §14 the process lessons, and the appendices keep the full tables.

---

## 1. The short version

### 1.1 The question

Many generators produce **two kinds of data at once**: discrete tokens (a label, a graph edge, an action such as "grasp") and continuous numbers (positions, distances, motion). A **hybrid diffusion model** adds noise to both and learns to remove it. The continuous part gets Gaussian noise; the discrete part gets masked (hidden) or randomly replaced.

We asked one question in many forms:

> **When a hybrid diffusion model generates with a small number of network calls, does it keep the two kinds of data correctly paired, and does it keep the right amount of spread in the continuous numbers?**

Every dataset was built so that the **true answer is known exactly**. We can then compute a "perfect network" (an **oracle**) and compare it with a trained one. That separates three possible causes of an error:
1. the **sampler** (the rule that turns network outputs into the next noisy state);
2. the **order** in which the two kinds of data are generated;
3. the **trained network** itself.

### 1.2 What we found

1. **Correct parts can hide a wrong pairing** (Dataset A). Drawing the label and the position independently, even from exact distributions, gives chance pairing (50%) with one step. Deciding the label first, then the position given the label, is exact.
2. **The main error everywhere is the "average step".** A network trained with squared error predicts the **average** clean value. A sampler that plugs in that average loses spread at every step and cannot put it back when there are few steps. In A it shows as the learned model's one-step collapse to the centre; in B to E it was confirmed with exact oracles:
   - B: a perfect average predictor keeps 43% of the spread at 4 steps and 94% at 64.
   - C: at one step every node lands on the shape's centre, and at 1–2 steps no graph is valid.
   - D: motion keeps 38% of its spread at 4 steps, and decisions that read the motion become over-confident, close to the predicted amount.
   - E: the tiny step-to-step motion noise of a toy robot arm is almost entirely lost (at most 45% kept even at 84 calls) with E's sampler (random steps on an even grid). A second-order solver on a better grid keeps 94–99% at about 31 calls, in closed form (§8.8).
3. **Trained networks add little to the lost spread, once the right weights are scored.** An early "learned shrinkage" in B was an artefact of averaged weights (EMA without warm-up). With the raw weights, B's network (at β = 0, where an exact oracle exists) and C's network keep about as much spread as the perfect average predictor. Networks do make errors of their own elsewhere: small geometric errors near hard limits (C), and large errors when given only 1–2 calls per block (E).
4. **Small errors become large when a generated value is treated as exact** (Dataset C). Reading the graph off a generated shape while telling the network the shape is exact gives five times the oracle's graph error. Telling it the shape is slightly noisy cuts the error by four. A rule that sets this noise level from the network's own error, without tuning, closes 82% of the gap (§11).
5. **Order matters when motion prepares for a later decision** (Dataset E). If the motion that prepares for the next action is finished before that action is chosen, then at one step per block the average step puts 95% of J-core rows on one plan, and even a perfect single-Gaussian step makes 52–70% of rows impossible. This is a few-step error: the average step's extra plan error is mostly gone by 4 steps per block, and the single-Gaussian step's impossible rows by about 8 (§8.4, Figure E7). Choosing the action first avoids it, although plan frequencies can still be off at one or two steps because the motion is too smooth.
6. **The usual variance fixes have the wrong shape for trajectories** (Dataset E). Adding independent noise to each coordinate makes the motion steps 9–339 times too noisy and every row impossible, while the diagonal fix's decision scores look fine.
7. **On real robot demonstrations, a closed form with a perfect network predicts a large loss in absolute actions** (Phase 3.0, Robomimic Can and Square; nothing trained). Diffusion Policy's deployed sampler would keep only 29–38% of the demos' step-to-step variance, and a flow-matching sampler 3–13%. Most of Diffusion Policy's loss comes from its noise schedule's smallest noise level, not from the small number of steps. In delta actions the *excess* loss (beyond what plain noise would lose) is small, and a better time grid removes it. This is a predicted loss, not a measured cost.
8. **When pieces of the output are frozen as they are generated, the order fixes work unless timing is hidden** (Dataset F, perfect single-Gaussian steps, no late-arriving information). "Revision" (re-opening both kinds of data before freezing) never beat the best cheap fix at the same number of calls. Where segments have hidden lengths, revision did beat the decide-first orders, but **no committed sampler reached the floor**, while a perfect mixture draw did. That points to a network that predicts a mixture, not a single Gaussian.

### 1.3 Map of all experiments

| Experiment | Question | Status | Main answer |
| --- | --- | --- | --- |
| **A**: 4 Gaussian blobs + a label | Can correct parts hide a wrong pairing? | Done, 3 seeds | Yes. Independent draws give 50% pairing at one step; label-first is exact |
| **B**: tables, 8 labels + 32 numbers | Does generation order or training fix pairing and spread? | Done; re-scored with raw weights | The average step costs spread; the network adds 1–2%; strong warping breaks whole rows |
| **C**: graphs with 2D shapes | Same, with geometric rules | Done; 19 networks; independently verified | Average step squashes shapes at few steps; generated shapes treated as exact magnify small errors |
| **D**: trajectories with yes/no events | Do decisions stay calibrated over time? | Closed after the oracle phase | Missing spread makes decisions over-confident by a predicted amount; cannot test coupling |
| **E**: robot-arm plans with motion | Fine motion noise, order, variance fixes | Done: oracle + 12 networks | Fine motion noise lost; order × anticipation error; per-coordinate fixes over-disperse |
| **Phase 3.0**: real robot demos | Would deployed policies lose fine motion detail? | Done (closed form) | 7 of 8 verdicts GO; loss large in absolute actions, small in delta actions |
| **F**: frozen chunks, hidden timing, two-ahead | Does revision beat cheap ordering fixes? | Oracle gate done | "SHRINK" (the claim shrinks): revision never beat the best cheap fix; hidden timing defeats every committed order |
| **Option 2, step A1** (a side plan on reading one data type off the other; tested on C) | Can the readout noise level be set without tuning? | Done | A rule lands at 0.012 (tuned 0.03) and closes 82% of the gap |

### 1.4 What this means

- **For practice.** Score the whole joint distribution, not each part. Report which weights (raw or EMA) were scored. Compare every metric with the value true data give at the same sample size. When one data type is read off another that was generated, try an effective noise level instead of telling the network the value is exact, and check what it costs. Do not finish motion that prepares for a choice before the choice is made. Check that a variance fix has the right shape (correlated in time), not only that decision scores improve.
- **For the thesis direction** (as planned in the pre-read of 11 December, §1.5). The results feed one theme, keeping discrete and continuous parts consistent in hybrid generative models, planned as three papers:
  - **Paper 1, generate:** a joint hybrid denoiser, trained with a loss that is lowest only at the true joint distribution. Its evidence is A's pairing collapse, C's budget-dependent best order, E's plan collapse and F's result that every committed order fails when segment timing is hidden, while exact mixture draws (B2c; the pre-read's "exact coupled draws") reach the floor in 9 calls. F also ruled out revision (fixing bad steps after the fact) as the thesis centre. The paper absorbs the short sampler study (as its diagnostic section) and the robot skill-switching work (as its robot chapter).
  - **Paper 2, check:** flag generated samples whose parts each look fine but do not belong together, on tables and robot policies (not molecules). Its kill test runs first: if strong per-part detectors already match the pair score at the operating point that matters, the paper stops. A and B are its toy checks.
  - **Paper 3, track:** keep a calibrated hybrid belief over time on a real robot. C's calibrated noise level, and the A1 rule that sets it without tuning (§11), become one module of it.
  - **Scope:** the main results use mixed-type tables and robot manipulation; molecules stay in reserve and driving is dropped. No new toy datasets are planned after F: A–F serve as short checks that separate sampler errors from network errors.
  - **Order:** a short test before starting decides which paper goes first: on tables, TabDiff on Adult at few steps plus paper 2's kill test; on robots, HDP's sorting tasks with committed chunks. A large robot gap, or a table gap a joint loss can close, puts paper 1 first; small gaps with real mismatches that the pair score catches put papers 2 and 3 first; if per-part detectors already suffice, paper 2 is dropped; if everything is small and paper 2 fails, paper 3 goes first and molecules are reconsidered for paper 1 only after a discussion with the advisor.
  - **Alongside:** the Robomimic training (Phase 3.1, about 3 weeks of GPU) checks whether the predicted loss of fine motion detail lowers success. It stops if there is no cost, and it does not decide the first paper.

### 1.5 Results used in the thesis-direction pre-read

The thesis-direction pre-read (version of 11 December) proposes one theme, keeping discrete and continuous parts consistent in hybrid generative models, as three papers: **paper 1, generate** (a joint hybrid denoiser), **paper 2, check** (flag generated samples whose parts do not fit together) and **paper 3, track** (a calibrated hybrid belief over time on a robot, with the calibrated noise level of Dataset C as one module). A short test before starting decides which paper goes first. The results below are the ones it uses. Each is marked in this report with a <span class="preread">Pre-read</span> tag where it appears, so it can be checked against its full context. The second column says where the pre-read uses it: "why hybrid" is its comparison with simpler options, "findings" its table and figures of what the exact-oracle studies established, and "room left" its table of how much each paper could still gain.

| Pre-read claim | Used for | Key number | Where in this report |
| --- | --- | --- | --- |
| Independent draws in one step break the pairing while the parts look perfect (A) | findings; evidence for papers 1 and 2; the toy checks of papers 1 and 2 (in A the true pairing score is known exactly, §3.2) | factorized oracle 50.15% agreement at one step (rounded to 50.2% in the pre-read's table), with its coordinate W1 0.047 close to the floor (0.035 ± 0.012), then 95.1% at 2 and 99.1% at 4; coupled oracles right in one step (99.95% joint, 99.98% sequential); learned 49.79% / 97.5% / 99.96% / 99.99% at 1 / 4 / 16 / 64 steps; W1 1.96 / 0.085 / 0.059 at 1 / 16 / 64 (floor 0.035) | §3.2, §3.3, Tables A1 and A2, Figure A2, Appendix A |
| Column scores hide whole-row failure; each part at the floor while the pairing is at chance (B) | findings; evidence for paper 2 | whole-row agreement 0.82% against 13.89% at equal column agreement; drawing the two exact clean marginals independently gives chance category agreement (24.97%) with continuous W1 0.0420, against 85.02% and 0.0415 for the exact joint | §4.5, Table B3, Appendix B |
| The average step loses spread and the network copies it; an unwarmed EMA faked extra loss (B) | findings | VR at 4 / 16 / 32 / 64 steps: exact mean 0.430 / 0.774 / 0.880 / 0.940, raw 0.424 / 0.761 / 0.861 / 0.922, EMA 0.369 / 0.542 / 0.545 / 0.510; exact sampling 1.004–1.011; closed-form average step for a unit Gaussian 0.436 / 0.774 / 0.872 / 0.931 (the pre-read calls this Analytic-DPM's closed form; adding the missing term back, as Analytic-DPM does, keeps 1.000) | §2.3, §4.4, Table B2, Figure B3 |
| Averaging breaks shapes at few steps (C) | findings | mean-oracle validity 0 at 1–2 steps, 0.07–0.64 at 4, 0.88–0.99 at 8 (the pre-read's 0.96–0.99 leaves out the top6 graph, 0.88), 1.00 at 16; chord collapse (two mirror-image folds average to a shortened bond) | §5.3, Table C2 |
| The best order depends on the budget (C) | findings; evidence for paper 1 | parallel best up to 32 calls (validity 0.748 against 0.333 at 8); graph-first slightly ahead at 64 and best at 128 (struct TV 0.017 against 0.038, 9 of 9 seed pairs) | §5.3, Table C3, Figure C5 |
| Reading the graph off a generated shape as exact magnifies error; a noise level repairs most of it (C) | findings; evidence for paper 3's noise-level module; room left | struct TV 0.209 against 0.043 (oracle), about five times; 0.052 with t_X = 0.03 tuned on held-out data, at 3.3 validity points (0.962 to 0.929); jittered shapes 0.243 / 0.316 → 0.008 / 0.014 (true shapes 0.010); one extra call 0.85 → 0.98, 0.49 → 0.93 | §5.5, Tables C5–C7, Figure C7 |
| A no-tuning rule for the noise level (Option 2 A1) | paper 3's noise-level module | 0.081, closing 82% of the gap, at 1.1 validity points (a third of the tuned level's 3.3) | §11, Table O1 |
| The average step loses the fine motion noise (E) | findings; paper 1's one-row figure | at most 0.452 kept up to 84 calls (block orders 0.18), rows 99–190 nats too smooth; B2c 0.996–1.005 (the pre-read's "exact plan-first draws" are B2c, which draws a plan by its posterior weight and then from that plan's Gaussian, not the plan_first sampler order; its "plan first, 20 motion calls" figure is plan_seq); network at most 0.48 where it gets enough calls (with 1–2 calls per block its own error adds wrong jitter instead); variance fixes 8.9–339 times too noisy | §8.3, §8.6, Figures E2 and E4 |
| Drawing the preparation before the decision collapses the plan (E) | findings; paper 1's evidence and figures | 142 possible plans (§8.2); 95% on one plan (plan TV 0.94); exact B1 52%, 70% and 69% impossible rows at one step per block (F-core, J-core, open-loop), about 0 by 8 steps; network 81% on one plan; decide-first drifts (plan TV 0.51–0.52) | §8.2, §8.4, Figures E5 and E6 |
| Limits of E's results | findings (limits line) | second-order solver keeps 94–99% at about 31 calls; deciding the action first (block_dec, one block of lookahead; or plan_seq) or about 8 steps per block (44 calls) avoids the order error, in F-core, J-core and open-loop alike (the pre-read's "in open loop" reads as if this held only in the open-loop setting) | §8.4, §8.8 |
| With exact draws every order is exact; the failure needs a mean or single-Gaussian step | paper 1's key observation | E: the exact sampler recovers the law in every order; F: exact mixture draws at the floor | §8.4 (Figure E6), §10.1, §10.3 |
| Hidden timing breaks every committed order; exact joint draws do not (F) | why hybrid (two separate models); findings; paper 1's F figure and "why paper 1 first"; room left | excess +0.10 to +0.78 at 14–15 calls, none at the floor by 25; control and two ahead: block_dec −0.001, plan_seq −0.003 (two ahead), revision 0.005 / 0.009; variable lengths (F-dur / F-both): block_dec 0.688 / 0.775, plan_seq 0.477 / 0.477, revision 0.239 / 0.244, receding horizon 0.121 / 0.100; uncommitted +0.005 to +0.012; exact draws −0.011 to 0.012, at the floor at 9 calls; closed form 97% of rows failing at one call per chunk against 96% measured | §10.2, §10.3, Table F1, Figure F1 |
| F's caveats | paper 1 (caveats on F) | revision's last chunk fails in 19% of rows; receding horizon gets an extra motion step per chunk; gate largest z 1.89 against 2.99, 3 of 36 single checks fail; 10 of 15 predictions held | §10.3 |
| Deployed robot samplers would lose fine motion detail (Robomimic, closed form) | why hybrid (binning); findings; paper 1's diagnostic section; "alongside" | 7 of 8 GO (Square's DP verdict in delta actions UNCLEAR); DP keeps 29–38% (48–52% even at 100 calls), flow Euler 3–13%; abs E 0.40–0.45 (DP, 8–16 calls) and 0.07–0.17 (flow, 4 and 10 calls); delta E 0.76–0.93, approach-phase position 0.55–0.77 | §9.4, Table P1, Figures P1 and P2 |
| Much of DP's loss is the noise floor; lowering the floor alone is not a cheap fix | findings | R₁₀₀ 0.48 (Can) and 0.52 (Square) in abs, 0.94 in delta; few-step factor 0.62–0.74 (DP), 0.04–0.18 (flow, abs); a lower floor lowers retention at 8–16 calls | §9.4, Table P2, Figure P2 |
| In delta actions a better time grid removes the excess | findings | quadratic and Karras grids, E 0.92–1.06 | §9.5 |
| Gripper timing is uncertain; anticipation is a shift within one mode (Robomimic) | findings; evidence for papers 2 and 3 | neighbour agreement 0.25–0.38 for close and release; contact predictable only in its last 2–5 steps; separation 0.33–0.72 (Can contact), 0.63–1.10 (Square contact), except Can close; actions add 0.05–0.12 bits; gaps in at most 5.1% of queries (0–1.2% pooled) | §9.6, Figure P5 |

The pre-read rounds a few numbers; apart from the four wording points noted in the table (C's validity range at 8 steps, "plan-first draws" meaning B2c, the "plan first" one-row figure being plan_seq, and "in open loop"), they match this report. Its B spread values (0.861 raw, 0.545 EMA, 0.880 exact mean at 32 steps) are the three-seed values of Table B2. Results the earlier version used and this one does not (the one-seed EMA check of §4.4, the mixture head's component counts and the barrier's ranking of E's failures, §10.4) are no longer tagged.

---

## 2. Shared tools, words and derivations

### 2.1 Adding noise (the forward process)

Every dataset uses the same two noise processes.

**Continuous numbers: Gaussian noise that keeps the overall scale.** At noise time t (0 = clean, 1 = pure noise),

$$x_t = \alpha_t\, x_0 + \sigma_t\, \varepsilon, \qquad \alpha_t = \cos(\pi t / 2), \quad \sigma_t = \sin(\pi t / 2), \quad \varepsilon \sim \mathcal N(0, I).$$

Because $\alpha_t^2 + \sigma_t^2 = 1$, a unit-variance input stays unit variance at every t. This is called **variance preserving**. The other common kind, **variance exploding**, only adds noise ($x_t = x_0 + \sigma_t \varepsilon$ with $\sigma_t$ growing large), so the scale grows with t.

**Discrete tokens: masking.** Each token is hidden independently. It survives (stays visible) with probability $\beta(t) = (1-t)^\gamma$, with $\gamma = 1$ unless stated. Once hidden it stays hidden. Dataset E also repeats everything with **uniform noise**, where a corrupted token is replaced by a random value instead of hidden.

**Derivation 1: the chance that a hidden token is revealed in a reverse step.** Going backwards from time t to an earlier time s, take a token that is hidden at t. The forward process hides it at some moment between 0 and t. It is visible at s if it was hidden after s. By Bayes' rule,

$$P(\text{visible at } s \mid \text{hidden at } t) = \frac{P(\text{visible at } s)\,P(\text{hidden at } t \mid \text{visible at } s)}{P(\text{hidden at } t)} = \frac{\beta(s)\,\big(1 - \beta(t)/\beta(s)\big)}{1 - \beta(t)} = \frac{\beta(s) - \beta(t)}{1 - \beta(t)}.$$

Example with $\beta(t) = 1 - t$: from t = 0.5 to s = 0.25 the chance is (0.75 − 0.5)/(1 − 0.5) = 0.5, so half of the hidden tokens are revealed in that step.

### 2.2 Removing noise (the reverse step)

A sampler goes from pure noise back to data in N steps. At each step the network sees the noisy state and predicts the clean data $\hat x_0$. The sampler then draws the next, less noisy state:

$$x_s \sim \mathcal N\big(a_{t,s}\, x_t + b_{t,s}\, \hat x_0,\ c^2_{t,s}\, I\big),$$

where $a$, $b$ and $c$ are fixed numbers from the schedule (E report §2.2). At the last step (s = 0), $c = 0$ and the step returns $\hat x_0$ itself. A hidden token that is revealed takes a value drawn from the network's predicted probabilities.

- **N** is the number of reverse steps. **NFE** (number of function evaluations), also called **calls**, counts network calls. Some samplers use two calls per step, so fair comparisons match calls, not steps.
- A **cascade** generates one kind of data fully, then the other. "C-first" (or discrete-first) means labels first; "X-first" means numbers first. **Parallel** updates both together.

### 2.3 Why the average step loses spread

**Derivation 2.** A network trained with squared error learns the **posterior mean**, $\hat x_0 = \mathbb E[x_0 \mid x_t]$: the average of all clean values that could have produced this noisy one. We call a sampler step that uses it the **average step** (in the reports: the mean step, or **B0**).

The true next state is uncertain for two reasons: the noise the step adds, and not knowing which clean value we came from. By the law of total covariance,

$$\mathrm{Cov}(x_s \mid x_t) = \underbrace{c_{t,s}^2\, I}_{\text{step noise}} \;+\; \underbrace{b_{t,s}^2\, \mathrm{Cov}(x_0 \mid x_t)}_{\text{uncertainty about } x_0}.$$

Plugging in the average keeps the first term and throws away the second. With one step (t = 1 to s = 0), $c = 0$ and $b = 1$, so the true spread is all in the second term and the average step returns a single point. With more, smaller steps, less is thrown away each time, but never nothing.

**How much is kept, in closed form.** For a Gaussian target with variance λ along some direction, the average step's output variance follows a one-number recursion. Start from v = 1 at t = 1; at each step

$$v \;\leftarrow\; \Big(a_{t,s} + b_{t,s}\, \frac{\alpha_t \lambda}{\alpha_t^2 \lambda + \sigma_t^2}\Big)^2 v + c_{t,s}^2.$$

An exact sampler would end at v = λ. The average step ends below it, and far below it when λ is small. A direction is only "seen" once the noise level $\sigma_t^2$ has fallen to about λ. With a few coarse steps that happens only at the last step, which adds no noise.

| Share of variance kept, our schedule <span class="preread">Pre-read</span> | N = 4 | N = 16 | N = 32 | N = 64 |
| --- | ---: | ---: | ---: | ---: |
| Average step, closed form for one unit-variance Gaussian | 0.436 | 0.774 | 0.872 | 0.931 |
| Average step, measured in Dataset B (exact average, β = 0; each block is Gaussian given its label, but not exactly unit-variance) | 0.430 | 0.774 | 0.880 | 0.940 |
| With the missing term added back (Analytic-DPM), closed form | 1.000 | 1.000 | 1.000 | 1.000 |

The same algebra explains why **small** directions suffer most. In E the object moves by only 0.005 per step against positions of order 1, so its step-to-step noise is a very small direction. At 4 steps the average step keeps about 5% of it.

This is known theory (Analytic-DPM, 2022). What this project adds is measuring it exactly in hybrid data, and showing what it does to the discrete tokens that read the continuous values.

### 2.4 The oracle ladder

Each dataset has exact oracles: "perfect networks" computed from the known law. They differ only in what they hand the sampler as $\hat x_0$.

| Name | What the step uses | What it tests |
| --- | --- | --- |
| **Mean oracle (B0)** | the exact posterior mean | the best a squared-error network can do |
| **Sampling oracle (B3)** | one exact draw from the posterior | whether sampler and metric code are right: the result must match the data at any N |
| **B1** | a draw from one Gaussian with the exact posterior mean and covariance | the best any Gaussian (mean + covariance) network head can do |
| **B2** | pick a mode (plan) by its exact weight, then use that mode's mean | whether getting the mode right is enough without the spread inside it |
| **B2c** | pick a mode (plan) by its exact weight, then draw from that mode's Gaussian | an exact mixture step |
| B1-diag, B1-iso, B1-adpm | B1 with its covariance replaced by its diagonal, by one number, or by Analytic-DPM's average | the shape of common variance fixes, at their best |

> End of part 1 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-2-of-8.md
