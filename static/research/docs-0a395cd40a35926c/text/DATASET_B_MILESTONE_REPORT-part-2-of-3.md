> Plain text version of "Dataset B: Nonlinear Mixed Tables", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT.html)

## 3. How we measure: and how metrics can fool you

All metric code is in `evaluation/tabular_metrics.py`. The per-run evaluation that calls it is `scripts/evaluate_dataset_b.py` (function `fidelity`).

**Agreement is a target, not a score to maximise.** For each generated row we compute the best label for its numbers (`compute_bayes_classifier_agreement`) and count how often the generated category matches. Real data reach 84.92% at ρ = 1 (the 5,000-row reference; about 85.1% with very many rows), because the clusters overlap. A generator that scores *higher* than that is not better: it usually means its numbers are bunched at cluster centres, far from any boundary, which makes labelling too easy. So agreement is read **two-sided**: distance from 84.92%, in either direction. For $n$ generated rows $(c_i, x_i)$, with $\mathbf{1}[\cdot]$ equal to 1 when the condition holds and 0 otherwise:

$$\text{Agreement} = \frac{1}{8n} \sum_{i=1}^{n} \sum_{g=1}^{8} \mathbf{1}\big[c_{i,g} = k^*_g(x_i)\big], \qquad \text{Whole-vector agreement} = \frac{1}{n} \sum_{i=1}^{n} \prod_{g=1}^{8} \mathbf{1}\big[c_{i,g} = k^*_g(x_i)\big].$$

**Whole-vector agreement catches what averages hide.** It asks whether all 8 categories in a row match at once (chance level 4⁻⁸, essentially zero). This matters at ρ = 0.5. Recall the single coin per row (§1.3). Each column, viewed alone, looks the same whether the columns share one coin or flip independently, so per-column agreement cannot tell them apart. Whole-vector agreement can. With the numbers held at their clean values (20,000 rows, β = 0.5, ρ = 0.5; `scripts/diagnostics/branch_vector_agreement.py`):

| How categories are drawn, given clean numbers | Per-column agreement | Whole-vector agreement |
| :--- | ---: | ---: |
| Real data | 55.21% | 13.53% |
| Correct row-level rule (one coin per row) | 55.01% | 13.89% |
| Wrong rule (each column on its own) | 54.99% | **0.82%** |

The wrong rule matches on the per-column score and is off by a factor of about 17 on the whole-row one. This is B's version of A's lesson: good marginal scores do not mean a good joint distribution.

**Sliced W1 measures the continuous cloud.** It projects the 32-number rows onto 100 fixed random directions, measures how far apart the generated and real values are along each, and averages (`compute_continuous_sliced_wasserstein`). With unit directions $\theta_1, \dots, \theta_{100}$ fixed by seed 42:

$$\mathrm{SW}_1 = \frac{1}{100} \sum_{j=1}^{100} W_1\big(\{\theta_j^\top x^{\text{gen}}_i\},\ \{\theta_j^\top x^{\text{ref}}_i\}\big),$$

where $W_1$ between two sets of numbers is the area between their cumulative distribution curves (the average distance points must move to turn one set into the other). Two genuine samples of 5,000 rows are not identical either, so each value is compared with a **floor**: the distance between two real samples of that size, 0.033 / 0.037 / 0.086 at β = 0 / 0.5 / 1.

**VR measures spread inside each category.** For each block $g$ and category value $k$, VR is the total variance of the generated block given $C_g = k$, divided by the same for real data:

$$\mathrm{VR}_{g,k} = \frac{\operatorname{tr} \operatorname{Cov}^{\text{gen}}\!\big(X_g \mid C_g = k\big)}{\operatorname{tr} \operatorname{Cov}^{\text{ref}}\!\big(X_g \mid C_g = k\big)}, \qquad \mathrm{VR} = \operatorname{median}_{g,k}\, \mathrm{VR}_{g,k}.$$

The median runs over the 32 (block, value) pairs (code: the `trace_ratio` in `fidelity`). 1 means the right spread. At β > 0 the warp mixes blocks, so this is a partial check: it detects missing spread, not every error in shape. VR also groups rows by their *generated* label. When many labels are wrong (as at β = 1, where agreement is about 57% against 85%), each group mixes rows from different clusters, and VR then overstates the true within-cluster spread. (A bookkeeping note: §4 and §5.1 report the median pooled over all 3 × 32 repeat ratios, while §5.3 onward averages the three per-repeat medians; this moves a few EMA values by 0.001–0.002.)

**What the ± values mean.** Unless a training-seed spread is named, ± is the standard deviation over **three evaluation repeats of one trained model** (seeds 11001 / 22002 / 33003, 5,000 rows each). It says how much the sampling randomness moves the number, not how much a different training run would.

---

## 4. The main experiment: the central setting

This section shows the central result **as it was first measured, with the EMA weights**, because the puzzle it raised drives the rest of the story. §5.3 gives the same table with raw weights.

**Setup.** β = 0.5, ρ = 1, one asymmetric-trained network, EMA weights, 32 network calls per row. Reference agreement 84.92% (5,000-row reference; 85.23% on 20,000 rows), whole-vector 27.22% (20,000-row estimate; 26.02% on the 5,000-row reference), sliced W1 floor 0.037.

| Sampler | N | Agreement (%) | Whole-vector (%) | Sliced W1 | VR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Parallel | 32 | 80.31 ± 0.28 | 16.85 ± 0.74 | 0.339 ± 0.003 | 0.528 |
| **Categories-first cascade** | 16 | **84.19 ± 0.18** | **24.65 ± 0.83** | **0.283 ± 0.004** | 0.541 |
| Interleaved | 16 | 81.46 ± 0.08 | 18.77 ± 0.34 | 0.333 ± 0.001 | 0.523 |
| Real data | — | 84.92 | 27.22 | floor 0.037 | 1.000 |

**Reading it (as it looked then).** At equal cost the cascade is closest to the real data on both agreement scores and has the lowest W1, and its wall time is the same as parallel's (about 9.4 ms per row on a T4 GPU). It looked like a clear improvement. With raw weights (§5.3), the cascade still pairs best and is still closest to the reference on agreement, but it sits 2–4 points below it rather than within one point (as with EMA at 32 calls, 0.7 below), and it no longer has the lowest W1.

**But the numbers are squeezed.** Every sampler keeps only about 53% of the real spread, and every W1 is 7–9 times the floor. Matching the labels did not mean matching the numbers. The extreme case makes the point: the cascade at **one** step reaches 96.75% agreement (far *above* the target) with VR 0.10. With almost no spread left, every point sits at a cluster centre and is easy to label.

**A check that the metrics can see this kind of error.** Two exact "clean" controls use no network at all:
- drawing C, then X given C, from the true distribution gives 85.02% agreement and W1 0.041 (agreement at the reference; W1 about 1.1 times the 0.037 floor);
- drawing C and X *independently* from their true marginals gives 24.97% agreement but still W1 0.042.

So W1 alone would call the independent version perfect. Joint metrics are essential.

![Figure 19: agreement, continuous error and spread against network calls at the central setting](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig19_dataset_b_three_seed_summary.png)

*Figure 19. Central setting, one training seed, EMA weights. Horizontal axis: network calls (NFE). Dashed curves: the old synchronous model; solid: the asymmetric one. The filename's "three_seed" means three evaluation seeds, not three training seeds.*

That left a puzzle: why would a model that gets the labels right squeeze the numbers so tightly? (Short answer, worked out in §5: partly the averaging step, mostly the EMA weights.)

---

## 5. The spread mystery, and how it was solved

### 5.1 Step one: what would a *perfect* network do?

To separate the sampler's faults from the network's, we need a perfect network to compare against. At **β = 0** we can build one. With no warp, each block is a plain Gaussian, so for any noisy row and known categories, the exact distribution of the clean row is also Gaussian, with a formula. We built two exact "oracle" denoisers from that formula (`ExactBeta0Oracle`) and passed each through the **unchanged** cascade code:

- **Mean oracle:** returns the exact *average* clean row given the noisy one. This is exactly what a squared-error network is trying to learn, done perfectly.
- **Sampling oracle:** returns one clean row *drawn* from the exact distribution, instead of its average.

**The formula.** At ρ = 1 with the categories $c$ known, block $g$ of the clean row is $X_{0,g} \sim \mathcal{N}(\mu, \Sigma)$ with $(\mu, \Sigma) = (\mu_{g,c_g}, \Sigma_{g,c_g})$. The noisy block is $X_{t,g} = \alpha X_{0,g} + \sigma \varepsilon$, where $\alpha = \alpha_{t_X}$, $\sigma = \sigma_{t_X}$, and $x_t$ (block $x_{t,g}$) is the observed noisy row. Both are jointly Gaussian, so standard Gaussian conditioning gives the exact answer:

$$X_{t,g} \mid c \;\sim\; \mathcal{N}\big(\alpha\mu,\ \alpha^2\Sigma + \sigma^2 I_4\big),$$

$$\mathbb{E}\big[X_{0,g} \mid x_{t,g}, c\big] = \mu + \alpha\, \Sigma\, \big(\alpha^2 \Sigma + \sigma^2 I_4\big)^{-1} \big(x_{t,g} - \alpha \mu\big),$$

$$\operatorname{Cov}\big[X_{0,g} \mid x_{t,g}, c\big] = \Sigma - \alpha^2\, \Sigma\, \big(\alpha^2\Sigma + \sigma^2 I_4\big)^{-1} \Sigma.$$

The mean oracle returns the first; the sampling oracle draws from a Gaussian with both. (At ρ = 0.5, the oracle also weighs the "paired" and "redrawn" branches by their likelihoods; same file.)

Results at β = 0, ρ = 1 (oracles: 3 seeds × 5,000 rows; learned: EMA weights; script `scripts/diagnostics/beta0_oracle_variance_test.py`, VR computed by `median_variance_ratio`):

| Steps N | Mean oracle VR | Learned cascade VR (EMA) | Sampling oracle VR |
| ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.000 | 1.007 |
| 4 | 0.430 | 0.369 | 1.004 |
| 16 | 0.774 | 0.542 | 1.010 |
| 32 | 0.880 | 0.543 | 1.009 |
| 64 | 0.940 | 0.510* | 1.011 |

*\*From a later control run (mean of 0.509 / 0.507 / 0.514); the original sweep capped the cascade at 64 network calls.*

Three things follow.

1. **The plumbing is sound for the cascade at β = 0, ρ = 1.** The sampling oracle keeps VR at 1.004–1.011 at every N tested (1, 4, 16, 32, 64), with agreement at the reference. The cascade sampler, the noise process and the metric code reproduce the true data when given a perfect *sampling* denoiser (the test used uniform category logits; the parallel and interleaved samplers were not run with an oracle).
2. **Predicting an average loses spread by itself.** The mean oracle, a flawless version of what the network learns, has zero spread at one step and recovers only slowly with more steps. Here is why. At each reverse step, the true next state is uncertain for two reasons: the noise the step adds, and our uncertainty about which clean row we came from. A step built on the *average* clean row keeps the first and throws away the second. At one step the second part is everything, so all spread is lost. More, smaller steps lose less, but never none.

   The formal version is the **law of total covariance**. Using the Gaussian step of §2.3, $X_s = a_{t,s}\, x_t + b_{t,s}\, X_0 + \sqrt{v_{t,s}}\, \varepsilon$:

   $$\operatorname{Cov}\big(X_s \mid x_t, c\big) = \underbrace{\mathbb{E}\big[\operatorname{Cov}(X_s \mid x_t, c, X_0) \,\big|\, x_t, c\big]}_{v_{t,s}\, I_{32} \ \text{(step noise)}} + \underbrace{\operatorname{Cov}\big(\mathbb{E}[X_s \mid x_t, c, X_0] \,\big|\, x_t, c\big)}_{b_{t,s}^2\, \operatorname{Cov}(X_0 \mid x_t, c)\ \text{(uncertainty about } X_0)}.$$

   A step that plugs in the average $\hat x_0 = \mathbb{E}[X_0 \mid x_t, c]$ keeps the first term and sets the second to zero. At N = 1 the only step goes to $s = 0$, where $v_{t,0} = 0$ and $b_{t,0} = 1$: the true spread is entirely the second term, and the averaging step returns a single point. With more steps the dropped term per step is smaller, so the loss shrinks, but it never vanishes.

   The same mechanism explains the agreement overshoot: the mean oracle scores 88.69% at N = 16 against the learned model's 88.58%, both above the 85.03% reference (the seed-3003 reference the oracle script uses; the learned grid below uses 84.92%), while the sampling oracle sits on the reference.
3. **But the learned model was much worse than the perfect averager at large N.** The mean oracle climbed to 0.94; the learned cascade stalled near 0.54 and even dropped at N = 64. Something in the trained model was removing more spread.

![B oracle decomposition: exact mean, learned cascade and exact sampling](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/b_oracle_variance_decomposition.png)

*The EMA weights (blue) do not approach the perfect mean oracle as N grows; the raw weights of the same checkpoint (purple, from the re-scoring in §5.3) do. Both learned curves come from the 29 November re-scoring (3 seeds × 5,000 rows each).*

That second gap was first read as a property of the learned network, called **W5** below: "the network under-disperses, and it gets worse with more steps". A retrain with standardised inputs (§7.3) was even run to try to fix it. It did not help.

### 5.2 Step two: the weights

The answer turned out to be the weights we were evaluating. The same final checkpoint holds both the raw and the EMA weights. We scored both, with nothing retrained, at β = 0, ρ = 1, cascade N = 32. Same sampling seed (11001), 1,024 generated rows, 5,000-row reference (`scripts/diagnostics/dataset_b_raw_ema_check.py`; log entry `EXP-20261117-B-RAWEMA`):

| What generated the rows | VR | Agreement (%) | Whole-vector (%) | Sliced W1 |
| :--- | ---: | ---: | ---: | ---: |
| Trained model, EMA weights | 0.531 | 87.32 | 31.45 | 0.230 |
| Trained model, **raw weights** | **0.838** | 87.29 | 33.01 | **0.068** |
| Mean oracle | 0.867 | 87.61 | 34.08 | 0.066 |
| Real data, same sizes | 1.020 | 84.85 | 24.41 | 0.055 |

The raw weights nearly match the perfect averager on every measure, and their W1 is a third of the EMA's. **Almost all of the "learned under-dispersion" was the EMA setting**: an average that still contained 3% random weights and many early, half-trained ones (§2.5). The EMA row agrees with the earlier sweep (0.531 against 0.543), so nothing else changed.

### 5.3 Step three: re-scoring everything with raw weights

One setting, one seed and 1,024 rows are not enough to rewrite a report. So on 29 November all 11 asymmetric and standardised checkpoints were scored again with **both** weight sets: the 9 asymmetric settings and the 2 standardised models of §7.3, with nothing retrained (log entries `PLAN-20261129-B-RAWEMA` and `EXP-20261129-B-RAWEMA`). The 7 older synchronous checkpoints were not re-scored.

**How it was done.** The job (`scripts/dataset_b_raw_vs_ema.py`, one cluster task per checkpoint via `scripts/submit_b_raw_vs_ema.sh`) reuses the original evaluator's loader, references, sampler and metrics, with the same seeds: 3 evaluation seeds × 5,000 rows per condition. Each sampler ran at 32 and 64 network calls. At β = 0 / ρ = 1 the cascade also ran at N = 1, 2, 4, 8, 16, 32 and 64, to compare with the exact mean oracle of §5.1. The only change between the two runs of a condition is which weights are loaded: `ema_state_dict` or `model_state_dict` from the same file.

**A built-in check.** Because the seeds are the same, the EMA run repeats the original evaluation exactly. It did: in all 11 checkpoints, every repeated condition matches the stored result to 4 decimals. So the two weight sets are compared under an identical protocol. The verdicts below come from a script written before the data (`scripts/dataset_b_raw_vs_ema_verdicts.py`).

**Four predictions were written down first; three held.**

| | Prediction | Result |
| :-- | :--- | :--- |
| P1 | At β = 0 / ρ = 1, raw cascade VR is within 0.05 of the exact mean oracle at N = 4, 16, 32, 64 (the oracle's step counts; N = 1 is trivially 0), and does not fall by more than 0.01 between successive N from 4 to 64 | **Holds** (gaps 0.006–0.019; VR rises steadily) |
| P2 | Raw beats EMA on spread and on sliced W1 in all 54 grid conditions | **Fails narrowly**: more spread in 54 of 54, lower W1 in 52 of 54 (the two exceptions are at β = 1, ρ = 0) |
| P3 | The β = 1 whole-row failure survives raw weights | **Survives**: raw whole-vector agreement is 1.21% against a 26.02% reference (EMA 2.11%) |
| P4 | Standardising the inputs does not change the network's spread | **No change** (VR differences −0.008 to −0.012; §7.3) |

**The network is the perfect averager at β = 0.** The cascade at β = 0 / ρ = 1, every step count:

| Steps N | Mean oracle VR | Network VR, raw | Network VR, EMA | Mean oracle agreement % | Network agreement %, raw |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.000 | 0.000 | 96.81 | 96.77 |
| 2 | — | 0.217 | 0.204 | — | 96.63 |
| 4 | 0.430 | 0.424 | 0.369 | 93.95 | 93.87 |
| 8 | — | 0.617 | 0.489 | — | 90.97 |
| 16 | 0.774 | 0.761 | 0.542 | 88.69 | 88.56 |
| 32 | 0.880 | 0.861 | 0.545 | 87.09 | 87.13 |
| 64 | 0.940 | 0.922 | 0.510 | 86.29 | 86.34 |

With raw weights, the network's spread follows the oracle's at every step count checked (N = 1, 4, 16, 32, 64), 1–2% below it, and its agreement matches the oracle's (overshoot included) to within 0.15 points. The EMA's stall at 0.54 and its decline at N = 64 are gone. So **W5, "the network loses extra spread", was almost entirely the EMA setting**, as far as β = 0 can show. What remains is a 1–2% shortfall, the same small residual Dataset C found with raw weights.

**The central setting, again** (β = 0.5, ρ = 1; raw, with EMA in brackets; reference 84.92% agreement, 26.02% whole-vector, W1 floor 0.037):

| Network calls | Sampler (N) | Agreement % | Whole-vector % | Sliced W1 | W1 / floor | VR |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 32 | Parallel (32) | 79.36 (80.31) | 15.41 (16.85) | **0.119** (0.339) | 3.2 (9.1) | **0.832** (0.529) |
| 32 | Cascade (16) | **82.91** (84.19) | **21.80** (24.65) | 0.130 (0.283) | 3.5 (7.6) | 0.739 (0.541) |
| 32 | Interleaved (16) | 81.18 (81.46) | 18.49 (18.77) | 0.170 (0.333) | 4.5 (8.9) | 0.734 (0.522) |
| 64 | Parallel (64) | 79.75 (81.19) | 15.73 (18.20) | **0.084** (0.356) | 2.3 (9.5) | **0.889** (0.505) |
| 64 | Cascade (32) | **81.10** (83.14) | **18.13** (22.17) | 0.091 (0.294) | 2.4 (7.9) | 0.840 (0.544) |
| 64 | Interleaved (32) | 80.18 (81.08) | 16.61 (17.95) | 0.110 (0.330) | 2.9 (8.8) | 0.830 (0.530) |

Three readings change:
- **The "W1 7.6 times the floor, 54% of the spread" headline was the EMA.** With raw weights, W1 is 2.3–4.5 times the floor and the network keeps 73–89% of the spread.
- **The cascade still pairs best, but it no longer looks right.** Its agreement is 2–4 points *below* the reference with raw weights, not within one point as with EMA at 32 calls (0.7 below; at 64 calls the EMA was already 1.8 below). The EMA's squeezing had pushed agreement up: points bunched at cluster centres are easier to label.
- **Parallel now has the lowest W1 and the most spread.** At equal network calls it takes twice as many steps for the numbers as the cascade does, and by §5.1 more steps means a smaller averaging cost. The cascade's advantage was never in the numbers, only in the pairing.

### 5.4 What is left, and how sure we are

What remains is the first cause: **the cost of predicting an average at each step.** It is a property of the reverse step, not of this network, and it shrinks only slowly with more steps. It matches known theory. Analytic-DPM (2022) works out how much extra randomness a reverse step must add, on top of the average, to keep the data's variance; with B's noise schedule, a unit Gaussian keeps 0.436 / 0.774 / 0.872 / 0.931 of its variance at N = 4 / 16 / 32 / 64 under a perfect averaging step, against the mean oracle's 0.430 / 0.774 / 0.880 / 0.940 here. Beyond that, the network itself adds a 1–2% spread shortfall at β = 0, and a larger error at β = 1 (§6); at β > 0 there is no exact oracle, so we cannot say how much of that error is the averaging step and how much is the network.

**How sure:** the re-scoring covers all 11 asymmetric and standardised checkpoints, with three evaluation seeds each and an exact match to the original evaluation. It still rests on **one training seed per setting**, and the older synchronous models remain EMA-only. And at β > 0 there is no exact oracle, so there the averaging cost and the network's own error cannot be separated.

---

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-3-of-3.md
