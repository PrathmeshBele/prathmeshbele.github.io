> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 1 of 7. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-2-of-7.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

# Hybrid Diffusion Research: Final Report on All Experiments

**Datasets A to F and the real robot data check (Phase 3.0)**

**Final version, 10 December 2026.** It replaces the discussion brief of 4 December, which is kept in [`archive/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-1-of-4.md). Every number is copied from the dataset reports and the research log named in "Sources" at the end, except two small worked examples (§2.1, §3.2), which were computed for this report. No new experiment was run for this report.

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
   - E: the tiny step-to-step motion noise of a robot arm is almost entirely lost (at most 45% kept even at 84 calls).
3. **Trained networks add little to the lost spread, once the right weights are scored.** An early "learned shrinkage" in B was an artefact of averaged weights (EMA without warm-up). With the raw weights, B's network (at β = 0, where an exact oracle exists) and C's network keep about as much spread as the perfect average predictor. Networks do make errors of their own elsewhere: small geometric errors near hard limits (C), and large errors when given only 1–2 calls per block (E).
4. **Small errors become large when a generated value is treated as exact** (Dataset C). Reading the graph off a generated shape while telling the network the shape is exact gives five times the oracle's graph error. Telling it the shape is slightly noisy cuts the error by four. A rule that sets this noise level from the network's own error, without tuning, closes 82% of the gap (§11).
5. **Order matters when motion prepares for a later decision** (Dataset E). If the motion that prepares for the next action is finished before that action is chosen, the average step puts 95% of rows on one plan, and even a perfect single-Gaussian step makes 52–70% of rows impossible. Choosing the action first, or using about 8 steps per block, avoids it.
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
- **For the thesis direction.** Two threads remain open:
  - **The "dispersion" thread:** do trained robot policies actually lose fine motion detail, and does it cost anything? This is Phase 3.1, a capped 3-week test on Can with Diffusion Policy, if its budget is approved. Its downstream test (GO 2: does the loss hurt decision calibration, coverage or task success?) decides, and if it fails the thread closes.
  - **The "anticipation" thread (Blueprint 1):** the oracle gate says ordering is enough whenever every hidden choice is a token and no information arrives late. Where timing is hidden in committed chunks, a single Gaussian per step cannot work, which motivates a learned mixture (distributional) denoiser; F's follow-ups show it would need many components (about 17 even for two possible lengths). The next step, after separate approval, is F's learned arms (not yet coded) plus a "late information" variant.

### 1.5 Results used in the thesis-direction pre-read

The thesis-direction pre-read (9 December) uses the results below. Each is marked in this report with a <span class="preread">Pre-read</span> tag where it appears, so it can be checked against its full context.

| Pre-read claim | Key number | Where in this report |
| --- | --- | --- |
| Independent draws in one step break the pairing while the parts look perfect (A) | 50.15% agreement at one step (four-seed mean 50.4%); learned 49.79% → 97.5% → 99.96% at 1 / 4 / 16 steps; W1 1.96 → 0.059 (floor 0.035) | §3.3, Table A1, Figure A2 |
| Column scores hide whole-row failure (B) | whole-row agreement 0.82% against 13.89% at equal column agreement | §4.5, Table B3 |
| The average step loses spread and the network copies it; an unwarmed EMA faked extra loss (B) | VR at 4 / 16 / 32 / 64 steps: exact mean 0.430 / 0.774 / 0.880 / 0.940, raw 0.424 / 0.761 / 0.861 / 0.922, EMA 0.369 / 0.542 / 0.545 / 0.510; closed-form average step for a unit Gaussian 0.436 / 0.774 / 0.872 / 0.931 (adding the missing term back, as Analytic-DPM does, keeps 1.000) | §2.3, §4.4, Table B2 |
| Averaging breaks shapes at few steps (C) | mean-oracle validity 0 at 1–2 steps, 0.07–0.64 at 4, 1.00 at 16; chord collapse | §5.3, Table C2 |
| The best order depends on the budget (C) | parallel best up to 32 calls (0.748 against 0.333 at 8); graph-first ahead at 64 and best at 128 (struct TV 0.017 against 0.038, 9 of 9 seed pairs) | §5.3, Table C3, Figure C5 |
| Reading the graph off a generated shape as exact magnifies error; a noise level repairs most of it (C) | struct TV 0.209 against 0.043 (oracle); 0.052 tuned, at 3.3 validity points; jittered shapes 0.243 / 0.316 → 0.008 / 0.014; one extra call 0.85 → 0.98, 0.49 → 0.93 | §5.5, Tables C5–C7, Figure C7 |
| A no-tuning rule for the noise level (Option 2 A1) | closes 82% of the gap (0.081), costs 1.1 validity points, level about 0.4 times the tuned one | §11, Table O1 |
| The average step loses the fine motion noise (E) | at most 0.452 kept up to 84 calls (block orders 0.18), rows 99–190 nats too smooth; B2c 0.996–1.005; network at most 0.48; variance fixes 8.9–339 times too noisy | §8.3, §8.6, Figures E2 and E4 |
| Drawing the preparation before the decision collapses the plan (E) | 95% on one plan (plan TV 0.94); exact B1 52–70% impossible rows at one step per block; network 81% on one plan; decide-first drifts (plan TV 0.51–0.52) | §8.4, Figures E5 and E6 |
| Limits of E's results | second-order solver keeps 94–99% at about 31 calls; choosing the action first (block_dec, plan_seq) or about 8 steps per block (44 calls) avoids the order error | §8.4, §8.8 |
| With exact draws every order is exact; the failure needs a mean or single-Gaussian step | E: the exact sampler recovers the law in every order; F: exact mixture draws at the floor | §8.4 (Figure E6), §10.1, §10.3 |
| Hidden timing breaks every committed order; exact joint draws do not (F) | excess +0.10 to +0.78 at 14–15 calls, none at the floor by 25; uncommitted +0.005 to +0.012; exact draws at the floor at 9 calls; closed form 97% against 96% measured | §10.3, Table F1, Figure F1 |
| F's barrier and caveats | information up to 3.4 nats per chunk; single-Gaussian TV bound 0.10–0.45 per chunk where lengths vary; revision's last chunk fails in 19% of rows; receding horizon gets an extra motion step; gate largest z 1.89 against 2.99, 3 of 36 single checks fail; 10 of 15 predictions held | §10.2, §10.3 |
| A mixture head needs about one component per mode (F) | 5–8 components in F-dur, about 17 in F-both | §10.4 |
| A warning signal: the one-Gaussian barrier ranks failures | F: 96% measured against 97% predicted; E: right ranking, under-predicted by up to 2.3 times | §10.3, §10.4 |
| Deployed robot samplers would lose fine motion detail (Robomimic, closed form) | 7 of 8 GO; DP keeps 29–38% (48–52% even at 100 calls), flow Euler 3–13%; abs E 0.40–0.45 (DP) and 0.07–0.17 (flow); delta E 0.76–0.93, phase-0 position 0.55–0.77 | §9.4, Table P1, Figures P1 and P2 |
| Much of DP's loss is the noise floor; lowering the floor alone is not a cheap fix | R₁₀₀ 0.48–0.52; few-step factor 0.62–0.74 | §9.4, Table P2 |
| In delta actions a better grid removes the excess | quadratic and Karras grids, E 0.92–1.06 | §9.5 |
| Gripper timing is uncertain; anticipation is a shift within one mode (Robomimic) | neighbour agreement 0.25–0.38; separation 0.33–0.72 (Can contact), 0.63–1.10 (Square contact); actions add 0.05–0.12 bits; gaps in at most 5.1% of queries (0–1.2% pooled) | §9.6, Figure P5 |

The pre-read rounds a few numbers; all match this report. Its B spread values (0.861 raw, 0.545 EMA, 0.880 exact mean at 32 steps) are the three-seed values of Table B2.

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

### 2.5 How results are scored

| Score | What it checks | How to read it |
| --- | --- | --- |
| **Agreement** | share of rows whose label matches the known rule (A, B) | match the clean data's value; higher than the data can mean too-sharp labels |
| **Whole-vector agreement** | all eight labels in a row match the rule at once (B) | catches row-level errors that column averages hide |
| **TV** (total variation) | half the summed absolute difference between two distributions of a discrete quantity (labels, plans, graph classes) | 0 = identical, 1 = no overlap; lower is better |
| **W1** (Wasserstein-1) | distance between two continuous distributions; "sliced" W1 averages it over random 1D projections | lower is better |
| **VR, CDR** (variance or spread ratio) | generated spread divided by true spread (B: within each label; C: of the pairwise distances) | target 1; below 1 means too little spread |
| **Motion noise** (E, F) | the hidden random draws behind each motion step, recovered exactly from a row, as a mean square | the law gives 1; below 1 = too smooth, above 1 = too jittery |
| **Out of support** (oos) | share of rows that are almost impossible under the true law | the law gives 0.1% by construction |
| **Calibration error** | do decisions happen as often as the law says they should, given the generated past? | 0 is perfect |

**Floors.** Every score is compared with its **floor**: the value that true data give against true data at the same sample size. A finite sample of perfect data never scores exactly 0. "At floor" means indistinguishable from true data.

**Which weights.** Training keeps two copies of the network: the **raw** weights and an **EMA** copy (an exponential moving average of past weights, usually smoother). EMA with decay 0.9999 and no warm-up still holds about 13.5% of its random starting weights after 20,000 steps (0.9999^20000), and about 3% after 35,000. That turned out to matter (§4).

**Dependence dial ρ** (A, B, C). With probability ρ a row keeps its correct pairing; otherwise its parts are paired at random. ρ changes the joint law but not each part's own distribution. It is not the probability that a label is right, because random pairs can agree by chance.

**Uncertainty.** "±" values are standard deviations across runs unless marked SE (standard error). Percentages in tables are percentages, and their ± values are in percentage points.

---

## 3. Dataset A: can correct parts hide a wrong pairing?

### 3.1 What we asked

Can a generator produce good positions and good labels and still pair them wrongly? If so, does the error come from the sampler's rule, from too few steps, or from the trained network?

### 3.2 How it works

**The data.** Each example has two coordinates and a binary label. The coordinates come from four equally likely Gaussian blobs centred at (±2, ±2), each with standard deviation 0.5. At ρ = 1 the label is the **parity** of the blob the point came from: 0 if the two signs of the blob centre are equal (top right, bottom left), 1 if they differ.

**Derivation 3: the best possible agreement is 99.9937%, not 100%.** A point can cross an axis because Gaussian tails are unbounded, and then its position says the wrong parity.
- One coordinate keeps its blob's sign with probability $p = \Phi(a/\sigma) = \Phi(4)$, where Φ is the standard normal distribution function.
- The parity read from the position is right if both coordinates keep their signs, or both flip: $p^2 + (1-p)^2$.
- Writing $\xi = \mathrm{erf}(a / (\sigma\sqrt 2))$, this simplifies to $(1 + \xi^2)/2$. With ρ < 1, the label is random with probability 1 − ρ, which gives

$$P(\text{label} = \text{parity of position}) = \frac{1 + \rho\, \mathrm{erf}\big(a/(\sigma\sqrt2)\big)^2}{2} = 0.999937 \text{ at } \rho = 1.$$

So about 6 points in 100,000 cross an axis. In a batch of 4,000 the expected number is 0.25, and 78% of batches have none, so exact data usually score 100.0%.

**Figure A1. Clean data at three values of ρ.** The blobs and the label shares stay the same; only the pairing changes. The printed percentages describe these illustrative samples. Source: A report, Figure 1 (file fig1).

![A ground truth under three dependence settings](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig1_clean_distribution_rho_sweep.png)

**Derivation 4: the exact posterior over blobs.** Given a noisy pair $(x_t, c_t)$, Bayes' rule weighs each blob k by how well it explains both parts:

$$P(K = k \mid x_t, c_t) \;\propto\; \mathcal N\big(x_t;\ \alpha_t \mu_k,\ (\alpha_t^2 \sigma^2 + \sigma_t^2) I\big)\; \times\; p(c_t \mid k),$$

with $p(c_t \mid k) = 1 - \beta(t)$ if the label is hidden (the same for every blob, so it carries no information), and $\beta(t)\,\big(\rho\, \mathbb I[c_t = \text{parity}(k)] + (1-\rho)/2\big)$ if it is visible. Here $\mathbb I[\cdot]$ is 1 when the statement inside is true and 0 otherwise.
- *Worked example* (t = 0.5, $x_t$ = (1.0, 0.5), ρ = 1; blobs in the order top right, top left, bottom left, bottom right): with the label hidden the weights are 89.6%, 1.0%, 0.1% and 9.3%. If the label 1 is visible, the blobs with parity 0 drop out, and the weights become 0%, 9.4%, 0% and 90.6%.

**Three exact samplers** isolate the sampler's rule:
- the **joint oracle** draws the next noisy (position, label) pair together, from their exact joint law;
- the **factorized oracle** draws the position and the label each from its own exact law, independently;
- the **sequential oracle** draws the label first, then the position given that label.

The **learned model** is a residual MLP (a fully connected network with skip connections) of about 1.26 million parameters, trained for 20,000 steps.

> End of part 1 of 7. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-2-of-7.md
