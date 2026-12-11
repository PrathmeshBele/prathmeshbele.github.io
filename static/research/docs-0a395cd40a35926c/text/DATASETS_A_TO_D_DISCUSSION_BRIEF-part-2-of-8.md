> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 2 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-1-of-8.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-3-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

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

**Derivation 4: the exact posterior over blobs.** <span class="preread">Pre-read</span> Given a noisy pair $(x_t, c_t)$, Bayes' rule weighs each blob k by how well it explains both parts:

$$P(K = k \mid x_t, c_t) \;\propto\; \mathcal N\big(x_t;\ \alpha_t \mu_k,\ (\alpha_t^2 \sigma^2 + \sigma_t^2) I\big)\; \times\; p(c_t \mid k),$$

with $p(c_t \mid k) = 1 - \beta(t)$ if the label is hidden (the same for every blob, so it carries no information), and $\beta(t)\,\big(\rho\, \mathbb I[c_t = \text{parity}(k)] + (1-\rho)/2\big)$ if it is visible. Here $\mathbb I[\cdot]$ is 1 when the statement inside is true and 0 otherwise.
- *Worked example* (t = 0.5, $x_t$ = (1.0, 0.5), ρ = 1; blobs in the order top right, top left, bottom left, bottom right): with the label hidden the weights are 89.6%, 1.0%, 0.1% and 9.3%. If the label 1 is visible, the blobs with parity 0 drop out, and the weights become 0%, 9.4%, 0% and 90.6%.

**Three exact samplers** isolate the sampler's rule:
- the **joint oracle** draws the next noisy (position, label) pair together, from their exact joint law;
- the **factorized oracle** draws the position and the label each from its own exact law, independently;
- the **sequential oracle** draws the label first, then the position given that label.

The **learned model** is a residual MLP (a fully connected network with skip connections) of about 1.26 million parameters, trained for 20,000 steps.

### 3.3 What we found

**Table A1. One reverse step separates the failure mechanisms (ρ = 1).** <span class="preread">Pre-read</span> Oracle values come from one sampling seed (4,000 samples). Over four sampling seeds, the joint and sequential oracles sit at the floor (joint TV 0.0145 and 0.013) and the factorized oracle gives 50.4% agreement and joint TV 0.496. The learned row is the raw-weight mean over 12 runs. Joint TV here is the error in the 2 × 4 table of (label, quadrant).

| Method at N = 1 | Agreement (%) | Joint TV | Coordinate W1 | What it shows |
| --- | ---: | ---: | ---: | --- |
| Exact joint oracle | 99.95 | 0.002 | 0.021 | correct joint sampling |
| Exact factorized oracle | 50.15 | 0.498 | 0.047 | good positions, broken pairing |
| Exact sequential oracle | 99.98 | 0.007 | 0.031 | deciding the label first restores the pairing |
| Learned model, raw weights | 49.79 ± 0.62 | 0.5021 ± 0.0062 | 1.9623 ± 0.0009 | positions collapse towards the centre |

**Two different one-step failures.**
- The factorized oracle's chance agreement is not a network problem: it uses exact distributions. Each part is right on its own; they are just not paired.
- The learned model fails differently. At t = 1 its input tells it nothing, so the best squared-error prediction is the average of all four blobs, which is the centre. With one step the sample lands there (coordinate W1 ≈ 1.96, about the per-axis distance of 2 from the centre to the blob centres). This is the average step of §2.3 in its most extreme form.

**Table A2. Learned results with more steps, against the floor.** <span class="preread">Pre-read</span> Raw weights; 12 runs per budget (3 trained models × 4 sampling seeds), each with 4,000 generated and 10,000 reference samples. Floors use 300 comparisons of exact data at the same sizes. Source: A report, "Phase 4 Multi-Seed Re-Evaluation".

| Steps N | Agreement (%) | Joint TV | Coordinate W1 | Sliced W1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 49.79 ± 0.62 | 0.5021 ± 0.0062 | 1.9623 ± 0.0009 | 1.7758 ± 0.0012 |
| 4 | 97.50 ± 0.30 | 0.0316 ± 0.0050 | 0.2823 ± 0.0056 | 0.2563 ± 0.0050 |
| 16 | 99.96 ± 0.02 | 0.0143 ± 0.0031 | 0.0854 ± 0.0069 | 0.0789 ± 0.0050 |
| 64 | 99.99 ± 0.01 | 0.0140 ± 0.0061 | 0.0591 ± 0.0068 | 0.0547 ± 0.0057 |
| Floor (exact data) | 99.99 | 0.0133 ± 0.0054 | 0.0345 ± 0.0118 | 0.0392 ± 0.0107 |

**Figure A2. The pairing recovers before the continuous error reaches the floor.** <span class="preread">Pre-read</span> Replotted from Table A2 and the oracle sweep. Error bars show the SD across runs; shading shows the floor mean ± one SD. Lines only connect the measured budgets.

![Corrected multi-seed A agreement and coordinate Wasserstein results](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/a_corrected_step_results.png)

**Figure A3. The two one-step failures look different.** The factorized sampler gives four clusters with mixed-up colours; the learned sampler collapses near the origin. With more steps the learned samples form clusters. These are archived illustrative runs from 1 November; their printed scores are not the averages of Table A2. Source: A report, Figure 10.

![A final sample distributions at several step budgets](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig10_final_distribution_scatter_comparison.png)

The three trained models share their training batches after step 2,000 (a seeding side effect in A's frozen code), so the spreads in Table A2 understate what fully independent training would give.

### 3.4 What it means

- **Established:** correct parts do not imply a correct joint distribution. Deciding the label first avoids the one-step pairing failure exactly. From 16 steps on, the learned model gets the pairing right to within the floor and covers all four blobs.
- **Not established:** that the whole joint density is recovered. At N = 64 the coordinate W1 is 0.0591 against a floor of 0.0345, and sliced W1 is 0.0547 against 0.0392. Nor does the oracle result show that a learned one-step cascade can sample correctly: given a label, two opposite blobs remain, and a squared-error network averages them to the centre at one step. The learned samples are also mildly too narrow inside each blob (SD about 0.445 at N = 16 and 0.467 at N = 64, against 0.50).
- **Lesson about weights:** the archived EMA weights (decay 0.9999, no warm-up) still held about 13.5% of their random start after 20,000 steps. Their continuous errors are much larger than the raw weights', even though their agreement is high (Appendix A). B used the same EMA setting, with the same effect (§4.4).

---

## 4. Dataset B: tables with eight labels and 32 numbers

### 4.1 What we asked

With more dimensions and a harder geometry, do the sampling order and the right training conditions keep three things right: the pairing between labels and numbers, whole-row structure, and the spread of the numbers? The key distinction is between a sampler that makes labels **look** right and one that reproduces the distribution.

### 4.2 How it works

**The data.** Each row has **eight labels, each with four values, and 32 numbers**. Each label picks a four-dimensional Gaussian block. A fixed invertible map then mixes the 32 numbers. The warp strength **β ∈ {0, 0.5, 1}** sets how curved this map is; β = 0 is no warp. Because the map is invertible, the label information is still all there; only the geometry gets harder. The map's largest stretching ratio grows from 1.0 at β = 0 to 11.9 at β = 0.5 and 363 at β = 1, and its inverse is exact to about 10⁻¹⁴.

The dependence dial **ρ ∈ {0, 0.5, 1}** acts on the **whole row** at once: a decoupled row gets its entire label vector redrawn. At ρ = 0.5 this creates links between columns that a product of one-column predictions cannot represent.

**Figure B1. Latent and observed geometry.** The map changes the continuous geometry as β grows. Each panel has its own projection and scale, so these are views, not aligned coordinates. Source: B report, Figure 11.

![B latent and observed geometry across transformation strengths](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig11_dataset_b_latent_vs_observed_geometry.png)

**The network.** A Transformer with 40 tokens (8 labels + 32 numbers) and 16.63 million parameters, trained for 35,000 steps with squared error on the numbers and cross-entropy on the labels.

**Three samplers:**

| Sampler | How a row is generated | Calls |
| --- | --- | ---: |
| Parallel | update labels and numbers together | N |
| Discrete-first cascade | generate all labels (numbers kept at full noise), then the numbers given the clean labels | 2N |
| Interleaved | alternate label and number updates within each step | 2N |

**Training must cover what the sampler asks.** "Synchronous" training uses the same noise time for both kinds of data. The cascade, however, asks the network about noisy numbers with clean labels, which synchronous training never shows it. The revised **asymmetric** training mixes in independent noise times and these clean-label cases. The cleanest comparison is between samplers using the **same asymmetric weights at the same number of calls**.

### 4.3 Result 1: the cascade pairs best; parallel keeps the numbers best

**Table B1. Central setting (β = 0.5, ρ = 1) at 32 calls.** One trained model; three evaluation seeds × 5,000 rows. Raw weights, EMA in brackets. VR is the median over the 32 (label, block) groups, averaged over seeds. Source: B report §5.3.

| Sampler | N | Agreement (%) | Whole-vector agreement (%) | Sliced W1 | VR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parallel | 32 | 79.36 (80.31) | 15.41 (16.85) | **0.119** (0.339) | **0.832** (0.529) |
| Discrete-first cascade | 16 | **82.91** (84.19) | **21.80** (24.65) | 0.130 (0.283) | 0.739 (0.541) |
| Interleaved | 16 | 81.18 (81.46) | 18.49 (18.77) | 0.170 (0.333) | 0.734 (0.522) |
| Clean data / W1 floor | — | 84.92 | 26.02 | 0.03743 | 1.000 |

- The cascade is closest to the data on both agreement scores, but 2 points short with raw weights (the EMA had suggested within one point).
- Parallel has the lowest W1 and the most spread. The likely reason is that at equal calls it gives the numbers twice as many steps, so it pays less of the average-step cost. This is an inference, not tested directly.
- With raw weights W1 is 3.2–4.5 times its floor here (EMA: 7.6–9.1 times).
- **Higher agreement can mean less spread.** At N = 1 the cascade reaches about 97% agreement with almost no spread (96.75% and VR 0.10 at β = 0.5 with EMA weights; 96.77% and VR 0.000 at β = 0 with raw weights).
- VR here compares each four-number block with its own label only. After the warp mixes blocks, this checks only part of the conditional structure: it detects missing spread, but not every error in the shape.

**Figure B2. Agreement, continuous error and spread must be read together (original EMA results).** The horizontal axis is calls. Dashed lines are synchronous training, solid lines asymmetric. All curves use training seed 42; error bars are SDs over evaluation repeats. The file name "three_seed" does not mean three training seeds. Source: B report, Figure 19.

![B central matched-NFE results and conditional variance retention](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig19_dataset_b_three_seed_summary.png)

### 4.4 Result 2: exact oracles separate the average-step cost from the effect of the weights

At β = 0 the exact posterior is available in closed form (Gaussian conditioning, §2.3). Passing the exact posterior **mean** through the same cascade shows what a perfect squared-error network can do. Passing an exact posterior **draw** shows whether drawing instead of averaging restores the target.

**Table B2. Spread (VR) at β = 0, ρ = 1, cascade.** <span class="preread">Pre-read</span> Oracles: 3 evaluation seeds × 5,000 rows. Learned: the same trained model scored with raw and with EMA weights, on the same seeds. Sources: B report §5.1 and §5.3.

| Steps N | Exact posterior mean | Learned, raw weights | Learned, EMA weights | Exact posterior draw |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.000 | 0.000 | 1.007 |
| 4 | 0.430 | 0.424 | 0.369 | 1.004 |
| 16 | 0.774 | 0.761 | 0.542 | 1.010 |
| 32 | 0.880 | 0.861 | 0.545 | 1.009 |
| 64 | 0.940 | 0.922 | 0.510 | 1.011 |

**Figure B3. With raw weights the trained model follows the exact-mean oracle; the EMA weights do not.** <span class="preread">Pre-read</span> Replotted from Table B2; both learned curves also include N = 2 and 8 from the same re-scoring.

![B exact posterior sampling versus exact mean and learned cascade variance](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/b_oracle_variance_decomposition.png)

- **The average step costs spread by itself.** The perfect average predictor loses all spread at one step and recovers slowly. The exact draw stays near 1 throughout. The numbers match the closed form of §2.3.
- **The raw-weight network adds only 1–2%.** It follows the oracle at every N checked (1, 4, 16, 32, 64), 1–2% below. It also matches the oracle's agreement within 0.15 points, including an overshoot above the data (87.13% against 87.09% at N = 32).
- **The EMA weights caused the rest.** They stall near 0.54 and fall at N = 64. Without warm-up, after 35,000 steps they still hold about 3% of the random starting weights and average in earlier, less-trained weights. So B's "learned shrinkage" was almost entirely the EMA.
- **How this was checked.** A first check on 17 November (one seed, 1,024 rows) found raw VR 0.838 against EMA 0.531 at N = 32. On 29 November all 11 asymmetric and standardised checkpoints were re-scored. The repeat of the original EMA evaluation matched to 4 decimals in every repeated condition. Of four predictions written beforehand, three held and one failed narrowly: raw weights had more spread in all 54 conditions but lower W1 in only 52 (the two exceptions are at β = 1, ρ = 0). Log: `EXP-20261129-B-RAWEMA`.

### 4.5 Result 3: column averages miss whole-row failures

**Table B3. An exact clean-data control shows the shared row-level link.** <span class="preread">Pre-read</span> β = 0.5, ρ = 0.5; 20,000 rows. Both rules see the clean numbers. Source: B report §3.

| How labels are drawn given clean numbers | Mean-column agreement (%) | Whole-vector agreement (%) |
| --- | ---: | ---: |
| Reference data | 55.21 | 13.53 |
| Correct joint row-level rule | 55.01 | 13.89 |
| Product of one-column rules | 54.99 | 0.82 |

Drawing each column on its own nearly matches the column score while destroying the whole-row score. This is A's warning again, one level up.

**Strong warping breaks whole rows, and this is real.** At β = 1, ρ = 1 with raw weights, cascade whole-vector agreement is **1.42% at 32 calls and 1.21% at 64, against 26.02% in the data** (EMA: 2.21% and 2.11%). Per-column agreement is 59.09% and 56.85% against 84.92%. Raw weights are slightly worse than EMA here, so the EMA is not the cause. The numbers suffer too: at 64 calls W1 is 4.2–6.4 times its floor at β = 1, against 1.6–2.2 times at β = 0, and generated rows are far less likely under the true density (parallel sampler: −97.6 against −46.6 nats per row with raw weights). Whether the network, the average step or both cause it is unknown, because β = 1 has no exact oracle. The full grid is in Appendix B.

**Figure B4. Full grid at 32 calls (original EMA results; raw-weight tables in Appendix B).** Top: signed agreement error. Bottom: W1 divided by its floor. Zero error and a ratio near 1 are the targets. One training seed per cell. Source: B report, Figure 20.

![B nine-cell grid showing agreement errors and continuous discrepancy](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig20_dataset_b_agreement_ablations.png)

### 4.6 What the extra controls showed

- **Training support (EMA weights).** At the central setting, cascade agreement went from 63.96% with synchronous training to 84.19% with asymmetric training. This fits better coverage of the cascade's questions, but other things changed at the same time (random-number handling, reference and checkpoint procedures).
- **Numbers-first order.** Generating the numbers first did poorly, but its training conditions were weakly covered, so this does not show that labels-first is better in general. Even an exact final label step cannot repair numbers that are already distorted (Appendix C).
- **Standardising the inputs.** With EMA weights, standardising looked harmful (cascade N = 32, VR from about 0.545 to about 0.47). With raw weights the difference almost vanishes (0.861 → 0.849). Standardising also changes the balance between the two losses, so B gives no real evidence for a loss-balance trade-off. C's direct test of the edge-loss weight was also inconclusive (§5.6).
- **Picking the best of M candidates (EMA weights).** Keeping the most likely of M proposals raises agreement from 84.43% (M = 1) to 89.42% (M = 8) but worsens W1 from 0.2820 to 0.3624. This favours dense cores and is not a calibrated correction: weighting a conditional proposal by its own density tends towards the density squared as M grows (Appendix C).

### 4.7 What it means

- The average step loses spread, and more steps reduce but never remove the loss. With raw weights the network adds only 1–2% to it at β = 0. At β ≤ 0.5 the raw-weight network keeps 82–94% of the spread at 64 calls (Appendix B). The larger gap in B's first results was the EMA, now confirmed on every asymmetric checkpoint.
- Order is a trade-off at fixed calls. The cascade pairs best, parallel keeps the numbers best, and no tested sampler gets pairing, whole-row structure and the numbers right together.
- The β = 1 failure is real. Information is not removed (the map is invertible), so curvature and conditioning are plausible causes, not tested.
- **Limits:** one training seed per cell for all asymmetric and standardised results, and the fixed 35,000-step budget is not proof of convergence.

---

## 5. Dataset C: graphs with 2D shapes

### 5.1 What we asked

Do A's and B's failures also appear when the **discrete part is a graph and the continuous part a shape that must obey geometric rules**? Does a generator keep the many valid shapes that one graph can take? And if generation fails, is the cause the average step, the order, the training, or the network? C is a controlled geometry test, not a molecule simulator.

> End of part 2 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-3-of-8.md
