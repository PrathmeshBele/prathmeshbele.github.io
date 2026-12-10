> Plain text version of "Hybrid Diffusion Research Discussion", part 1 of 4. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-2-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204.html)

# Hybrid Diffusion Research Discussion

**Results from Datasets A to E, and the plan for the next phase** (updated 23 November 2026; Dataset B results updated 29 November 2026 after a raw-weight re-scoring; Dataset E added 4 December 2026)  

## Main message

We are testing whether hybrid diffusion keeps discrete labels and continuous values correctly paired, **and keeps the right amount of spread** in the continuous values.
- **Dataset A** shows two ways this can fail: drawing labels and values independently breaks the pairing, and a model that predicts an average pulls samples toward the middle.
- **Dataset B** shows that labels can look right while the continuous values are too tightly bunched, that the bunching comes from the averaging step rather than the network, and that strong nonlinearity breaks whole-row structure.

B's missing spread looked like it had two sources; only one is real.
- **Predicting an average at each step.** Even a perfect average predictor loses some spread, and loses less as the number of steps grows. With raw weights, B's trained network follows the perfect average predictor at every step count (at β=0, its VR is within 0.02 of it).
- **Which weights were evaluated.** B's original results used averaged (EMA) weights without warm-up. Re-scoring all 11 asymmetric and standardised checkpoints with raw weights (29 November) showed that the EMA multiplied B's continuous error by 2–6 at β ≤ 0.5 and made the spread look stuck near 53%. With raw weights the network keeps 82–94% of the spread at 64 network calls (β ≤ 0.5).

**Dataset C confirms the first source on graphs and shapes, and finds a second kind of failure.**
- **The average step.** With a perfect average predictor, few-step sampling squashes every graph onto its centre and recovers only slowly as steps increase. Drawing from the full posterior instead removes the failure.
- **No extra shrinkage.** Scored with raw weights, the trained model keeps as much spread as the perfect average predictor.
- **Small errors, made large.** Its own errors are small: graphs that miss a spacing rule by about 0.01. They become large when a sampler treats its own generated shapes as exact. Reading the graph off a generated shape that way gives graph errors five times the oracle's. Telling the network the shape is slightly noisy cuts that error by a factor of four.
- **Dataset D** (closed after its exact-oracle phase) confirms the average-step failure in sequences: generated motion is too tightly bunched, and decisions that read it become miscalibrated by a predictable amount. Its binary outcomes could not test the coupling question the project cares most about, so it was closed and replaced by Dataset E.

**Dataset E tests the coupling question on robot-arm episodes with an exact law, and finds three failures.**
- **Missing fine motion noise.** At up to 84 network calls, wherever the plan is resolved, the exact average step keeps at most 0.452 of the law's step-to-step variance (the block orders at most 0.18), so generated rows are too smooth to be real. Trained networks reproduce this wherever they are accurate. Drawing the plan first and then from that plan's exact Gaussian restores it (0.996–1.005).
- **Order × anticipation.** When the arm's preparing motion is finished before the action it prepares for, the average step collapses onto one plan (95% of rows in the main setting), and even an exact single Gaussian makes 52–70% of rows impossible at one step per block. Drawing the action first, or about 8 steps per block, avoids it; the control without anticipation is clean.
- **Wrong-shaped variance fixes.** Diagonal and scalar variance fixes over-disperse the motion steps 9–339 times and make every row impossible while the diagonal fix's decision calibration looks fine, because positions add up the steps.
- The missing-noise result belongs to E's sampler configuration (stochastic steps on an even grid): a second-order sampler on a grid packed near the clean end keeps 94–99% of the motion noise at about 31 calls, although at about 16 calls no configuration tested keeps more than about two thirds. The order and variance-fix results do not depend on the sampler configuration. Masking actions or replacing them at random gives the same results except, mainly, when actions are revealed gradually with few steps.

**One working framing covers C's two results.** The few-step failure is a property of the average step itself, confirmed with exact oracles in every dataset, and it is the dominant error at low budgets. The readout failure can be seen as the same kind of mistake between the two data types. In both, a single best guess is used where the uncertainty should be passed on. The literature review (below) shows that both mechanisms are known within a single data type, and that the framing holds only if two cases are kept apart: genuine posterior width (the average step) and off-distribution generated inputs (the readout). Whether one explains the other was a hypothesis for D; D found the average step’s missing spread to be the dominant error in its sequences. C does not test changing the forward noise process; its main errors do not call for one.

| Dataset | Question | Current status |
| --- | --- | --- |
| A · parity mixture | Can correct marginals conceal incorrect pairings? | Completed; analytical oracles and a learned baseline |
| B · nonlinear mixed tables | Do sampling order and training support recover dependence and continuous spread? | Completed; all 11 asymmetric and standardised checkpoints re-scored with raw weights (29 Nov): the spread loss is the averaging step, the β=1 whole-row failure is real |
| C · graphs and coordinates | Can we preserve geometric validity and diversity for the same topology? | Completed and independently verified; 19 trained models, exact-for-bank oracles |
| D · trajectories and decisions | Can we preserve decision probabilities and their downstream effects over time? | Closed after the exact-oracle phase (no training): gate passed; variance law and miscalibration confirmed; branch blending only at 1–2 steps |
| E · action plans with anticipatory motion | Do samplers keep actions, amounts and anticipatory motion consistent when each depends on the other? | Completed: data, exact-oracle and learned phases, plus a full repeat with uniform action noise; a problem statement for the next phase awaits confirmation |

The main sections follow the discussion narrative. The appendices retain the full numerical grids, ablations, and supporting visual evidence.

## Reading the evidence

A, B and C all use a dependence control **ρ**: retain a correctly paired example with probability ρ; otherwise independently pair its modalities. This changes the joint law while preserving each modality’s full marginal law. It is not the probability that a label is correct: independent labels can agree by chance.

| Diagnostic | What it checks | How to interpret it |
| --- | --- | --- |
| Agreement | Whether categories match the known geometry-based decision rule | Match the clean reference. Excess agreement can mean overly sharp labels or concentrated coordinates. |
| Joint contingency TV in A | Error in the quadrant–category table | Lower is better; it does not determine the full continuous joint density. |
| Whole-vector agreement in B | Whether all eight categories match the rule in the same row | Reveals errors hidden by average per-column agreement; also a two-sided target. |
| Coordinate or sliced Wasserstein distance, W1 | Continuous-distribution discrepancy | Lower is better; compare with a target- and sample-size-matched reference-versus-reference floor. |
| Conditional variance ratio, VR | Generated conditional covariance trace divided by the reference trace | Target is 1. A value near 0.5 means about half the measured variance remains; it is not a complete calibration test. |

**Budget and uncertainty.** N counts reverse steps; NFE counts denoiser network evaluations. Matching NFE controls network-call budget, not exact wall-clock time. In B, a parallel step costs one call, while the cascade and interleaved settings below cost two per nominal N. A’s corrected neural uncertainties span three trained models and four sampling seeds; the three models share their training batches after step 2,000 (a reseeding side effect in A’s frozen code), so these spreads understate what independent training data would give. B’s asymmetric-grid uncertainties span three evaluation seeds for **one trained model per cell**; they do not establish robustness across training seeds. Percentages in tables are percentages; their ± values are standard deviations in percentage points. A finite-sample floor is an empirical comparison baseline, not a universal significance threshold.

**Which weights.** A’s learned results use raw weights. B’s learned results are reported with raw weights, EMA in brackets: all 11 asymmetric and standardised checkpoints were re-scored on 29 November. The original EMA weights (decay 0.9999, no warm-up) remain the only numbers for the synchronous models, the directional and candidate-selection extensions and the diagnostic plots in Appendix C, the one-step cascade at β = 0.5, and Figures B2 and B4. C scores both raw and EMA weights (EMA with warm-up) and reports raw weights. E reports both raw and EMA weights (EMA with warm-up); Figure E2 shows the network's EMA weights.

## Dataset A

### What we are checking

Can a generator produce plausible coordinates and plausible labels but pair them incorrectly? If it fails, does the error come from the reverse factorization, limited reverse steps, or the learned denoiser?

### The experiment and how it works

Each example has two coordinates and a binary label. Coordinates come from four equally weighted Gaussian clusters centered at (±2, ±2), each with standard deviation 0.5. At ρ=1, the label is the parity of the **latent cluster center**: same-sign versus opposite-sign centers. Gaussian tails can cross coordinate axes, so the geometry-based agreement ceiling is approximately 99.9937%, rather than exactly 100%.

**Figure A1. Clean data and controlled dependence.** Cluster locations and class frequencies stay fixed as ρ changes; the category-to-cluster pairing changes. The displayed empirical percentages describe these illustrative samples. Source: archived Dataset A Figure 1.

![A ground truth under three dependence settings](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig1_clean_distribution_rho_sweep.png)

Forward diffusion adds Gaussian noise to coordinates and progressively masks the category. Reverse generation starts from noise and a masked label. Three analytical samplers isolate the sampling rule: the joint oracle draws a coupled reverse state; the factorized oracle draws its exact continuous and categorical marginals independently; the sequential oracle first draws the category and then draws coordinates conditional on that realized category. A residual MLP of approximately 1.26 million parameters, trained for 20,000 steps, supplies the learned baseline.

### The results

**Table A1. One reverse step separates the failure mechanisms at ρ=1.** Oracle values are single-sampling-seed evaluations (4,000 samples); over four sampling seeds the joint and sequential oracles sit at the finite-sample floor (joint TV 0.0145 and 0.013) and the factorized oracle gives 50.4% agreement and joint TV 0.496. The neural row is the corrected raw-weight aggregate. Joint TV is rounded to three decimals for the oracles.

| Method at N=1 | Agreement (%) | Joint TV | Coordinate W1 | Interpretation |
| --- | ---: | ---: | ---: | --- |
| Exact joint oracle | 99.95 | 0.002 | 0.021 | Correct joint sampling |
| Exact factorized oracle | 50.15 | 0.498 | 0.047 | Good continuous marginal; broken pairing |
| Exact sequential oracle | 99.98 | 0.007 | 0.031 | Conditioning restores pairing |
| Learned model, raw weights | 49.79 ± 0.62 | 0.5021 ± 0.0062 | 1.9623 ± 0.0009 | Coordinate mean collapses toward the origin |

The factorized oracle’s approximately chance agreement is not caused by a poorly learned network: it uses exact marginals. The learned one-step failure is different. Under mean-squared-error training, an uninformative noisy input leads to a conditional mean across symmetric modes; the final coordinate update places samples near the center instead of drawing a mode.

**Table A2. Corrected learned results and the finite-sample floor.** Raw weights; 12 runs per budget, comprising three trained models × four sampling seeds. Each run uses 4,000 generated and 10,000 reference samples. Floors use 300 exact-data comparisons at the same sizes. Source: A milestone report, “Phase 4 Multi-Seed Re-Evaluation.”

| Reverse steps N | Agreement (%) | Joint TV | Coordinate W1 | Sliced W1 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 49.79 ± 0.62 | 0.5021 ± 0.0062 | 1.9623 ± 0.0009 | 1.7758 ± 0.0012 |
| 4 | 97.50 ± 0.30 | 0.0316 ± 0.0050 | 0.2823 ± 0.0056 | 0.2563 ± 0.0050 |
| 16 | 99.96 ± 0.02 | 0.0143 ± 0.0031 | 0.0854 ± 0.0069 | 0.0789 ± 0.0050 |
| 64 | 99.99 ± 0.01 | 0.0140 ± 0.0061 | 0.0591 ± 0.0068 | 0.0547 ± 0.0057 |
| Exact-data floor | 99.99 | 0.0133 ± 0.0054 | 0.0345 ± 0.0118 | 0.0392 ± 0.0107 |

**Figure A2. Pairing recovers before continuous error reaches the reference floor.** Replotted from Table A2 and the oracle sweep. Neural error bars show across-run SD; shading shows floor mean ± one SD. Lines connect reported budgets and do not add measurements between them.

![Corrected multi-seed A agreement and coordinate Wasserstein results](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/a_corrected_step_results.png)

**Figure A3. The two one-step failures are visually distinct.** The exact factorized sampler has four spatial clusters with mismatched colors; the learned sampler collapses near the origin. At larger budgets the learned samples resolve into clusters. These are archived illustrative runs, drawn on 1 November 2026 from an earlier evaluation and not regenerated; their printed scores are not the aggregate estimates in Table A2. Source: A Figure 10.

![A final sample distributions at several step budgets](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig10_final_distribution_scatter_comparison.png)

### What we infer

**Established:** correct modality marginals do not imply a correct joint distribution. Exact sequential conditioning avoids A’s one-step pairing failure. At N≥16 the learned raw-weight model recovers the measured parity structure close to its finite-sample floor and covers all four modes.

**Limit:** this does not establish recovery of the entire joint density. At N=64, coordinate W1 is 0.0591 versus a floor mean of 0.0345, and sliced W1 is 0.0547 versus 0.0392. Nor does the oracle result imply that a learned one-step cascade can sample a multimodal conditional correctly.

**Practical lesson:** evaluated weights matter. The archived EMA used decay 0.9999 without warmup and retained approximately 13.5% of its initialization after 20,000 steps. Its continuous errors are much larger than those of raw weights, despite high agreement; Appendix A records this comparison. B used the same EMA setting, with the same effect on every checkpoint (Result 2).

## Dataset B

### What we are checking

We increase dimensionality and nonlinear complexity to ask whether sampling order and appropriate training conditions preserve cross-modal dependence, whole-row structure, and continuous variation. The critical distinction is between a sampler that makes labels look correct and one that reproduces the distribution.

### The experiment and how it works

Each row has **eight four-way categorical variables and 32 continuous coordinates**. Latent categories select eight four-dimensional Gaussian blocks. A fixed invertible transformation maps their concatenation to observed coordinates. **β ∈ {0, 0.5, 1}** controls the transformation strength; β=0 is the identity. Invertibility preserves the underlying information about categories, while making the geometry harder for the model. The distribution remains full-dimensional.

The dependence switch **ρ ∈ {0, 0.5, 1} applies once to the entire row**. When a row is decoupled, its full category vector is independently redrawn. At intermediate ρ this creates conditional relationships across columns that a product of one-column posteriors cannot represent correctly.

**Figure B1. Latent and observed geometry.** The invertible flow changes continuous geometry as β rises. Each panel has its own fitted PCA projection and axis scale; these are illustrative views, not aligned coordinates or a measure of information loss. Source: B Figure 11.

![B latent and observed geometry across transformation strengths](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig11_dataset_b_latent_vs_observed_geometry.png)

The shared denoiser is a **16.63-million-parameter, 40-token Transformer**, trained for 35,000 steps using clean-coordinate MSE plus categorical cross entropy. Comparisons use the final raw weights, with the original EMA weights in brackets. Gaussian corruption acts on coordinates and absorbing masks on categories.

| Sampler | How generation proceeds | Network calls |
| --- | --- | ---: |
| Parallel | Update coordinates and categories together from the current noisy state | N |
| Discrete-first cascade | Complete category generation with coordinates at full noise; then generate coordinates with those categories held clean | 2N |
| Interleaved | Alternate categorical and continuous updates within each reverse-time interval | 2N |

Training must cover the states queried by a sampler. Synchronous training sees equal noise times for the two modalities. The revised asymmetric mixture also includes independent times and explicit conditions needed by the discrete-first cascade: noisy coordinates with partially masked categories, and noisy coordinates with clean categories. Comparisons between samplers using the **same asymmetric weights at matched NFE** are the cleanest central comparison. Before/after training-protocol comparisons have additional changes and are less diagnostic of cause.

### Result 1: The cascade pairs best; parallel keeps the numbers best

**Table B1. Central target β=0.5, ρ=1 at matched NFE=32.** One trained model, three evaluation seeds × 5,000 generated rows. Raw weights, EMA in brackets. VR is the mean over seeds of the median over 32 category/group subgroups. References are from the 5,000-row reference set. Source: B report §5.3.

| Sampler | N | Agreement (%) | Whole-vector agreement (%) | Sliced W1 | VR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Parallel | 32 | 79.36 (80.31) | 15.41 (16.85) | **0.119** (0.339) | **0.832** (0.529) |
| Discrete-first cascade | 16 | **82.91** (84.19) | **21.80** (24.65) | 0.130 (0.283) | 0.739 (0.541) |
| Interleaved | 16 | 81.18 (81.46) | 18.49 (18.77) | 0.170 (0.333) | 0.734 (0.522) |
| Clean reference / W1 floor | — | 84.92 | 26.02 | 0.03743 | 1.000 |

The cascade is closest to the reference on both agreement measures, though 2 points short of it with raw weights rather than within one point as the EMA suggested. Parallel has the lowest W1 and the most spread, most likely because at equal NFE it gives the numbers twice as many reverse steps, so it pays less of the averaging cost (an inference, not tested directly). With raw weights, W1 is 3.2–4.5× the floor here (EMA: 7.6–9.1×). At N=1 the cascade reaches about 97% agreement with almost no spread (96.75% and VR 0.10 at β=0.5 with EMA weights; 96.77% and VR 0.000 at β=0 with raw weights): higher agreement can mean stronger concentration.

Here VR conditions each observed four-coordinate block on its corresponding category, then compares covariance traces. After nonlinear cross-block mixing, this is a **partial-conditional** diagnostic, not the covariance given all eight categories. It detects missing spread but does not identify every error in covariance shape or the joint law.

**Figure B2. Agreement, continuous discrepancy, and variance must be read together (original EMA results).** The horizontal axis is NFE. Dashed synchronous curves and solid asymmetric curves also show the effect of the bundled training-protocol revision. All curves use training seed 42; error bars are evaluation-repeat SD. The historical filename “three_seed” does not mean three asymmetric training seeds. Source: corrected B Figure 19.

![B central matched-NFE results and conditional variance retention](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig19_dataset_b_three_seed_summary.png)

### Result 2: Exact oracles separate the cost of mean prediction from the effect of the weights

At **β=0**, the continuous noisy posterior is analytically available. Passing an exact posterior mean through the same cascade asks what a perfect MSE predictor can achieve. Drawing from the exact posterior instead tests whether sampling the missing uncertainty restores the target.

**Table B2. Conditional variance at β=0, ρ=1, cascade.** Oracles: 3 evaluation seeds × 5,000 rows. Learned: the same trained model with raw and with EMA weights, 3 seeds × 5,000 rows, same seeds for both. Sources: B report §5.1 and §5.3.

| Reverse steps N | Exact posterior mean | Learned, raw weights | Learned, EMA weights | Exact posterior sampling |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.000 | 0.000 | 0.000 | 1.007 |
| 4 | 0.430 | 0.424 | 0.369 | 1.004 |
| 16 | 0.774 | 0.761 | 0.542 | 1.010 |
| 32 | 0.880 | 0.861 | 0.545 | 1.009 |
| 64 | 0.940 | 0.922 | 0.510 | 1.011 |

**Figure B3. With raw weights, the trained model tracks the exact-mean oracle; the EMA weights do not.** Replotted from Table B2; both learned curves also include N=2 and 8 from the same re-scoring.

![B exact posterior sampling versus exact mean and learned cascade variance](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/b_oracle_variance_decomposition.png)

The table separates **the cost of predicting an average** from **the effect of the weights**. Even a perfect average predictor (the exact-mean oracle) loses spread when N is small and recovers most of it as N grows; exact posterior sampling, which draws instead of averaging, stays near 1 throughout. The trained network with raw weights follows the oracle at every N checked (1, 4, 16, 32, 64), 1–2% below it, and also matches its agreement to within 0.15 points, including the overshoot (e.g. 87.13% against 87.09% at N=32). The EMA weights stall near 0.54 and fall at N=64. So, as far as β=0 can show, B's "learned shrinkage" (W5) was almost entirely the unwarmed EMA, which still holds about 3% of its random starting weights after 35,000 steps (0.9999^35000 ≈ 0.030) and averages in earlier, less-trained weights.

A first check on 17 November (one seed, 1,024 rows) had found raw VR 0.838 against EMA 0.531 at N=32. The 29 November re-scoring repeated the original EMA evaluation exactly (all 11 checkpoints, every repeated condition identical to 4 decimals) and scored raw weights under the same protocol. Three pre-registered predictions held and one failed narrowly: raw weights had more spread in all 54 grid conditions but lower W1 in only 52 (the two exceptions are at β=1, ρ=0). Results: `outputs/dataset_b/raw_vs_ema_grid/`, from `scripts/dataset_b_raw_vs_ema.py`; log entry `EXP-20261129-B-RAWEMA`.

### Result 3: Average column scores miss whole-row failures

**Table B3. An exact clean-data control exposes the shared dependence branch.** β=0.5, ρ=0.5; 20,000 rows. Both categorical methods see clean X. Source: B report §3.

| Category sampling rule given clean X | Mean-column agreement (%) | Whole-vector agreement (%) |
| --- | ---: | ---: |
| Reference data | 55.21 | 13.53 |
| Correct joint row-level conditional | 55.01 | 13.89 |
| Product of per-column conditionals | 54.99 | 0.82 |

The incorrect factorization nearly matches mean-column agreement while destroying the whole-vector statistic. This is the higher-dimensional analogue of A’s warning about marginal metrics.

Strong nonlinearity creates a further difficulty, and it is a real failure that survives raw weights; whether the network, the averaging step or both cause it is unknown. At **β=1, ρ=1** with raw weights, cascade whole-vector agreement is **1.42% at NFE=32 and 1.21% at NFE=64, against a 26.02% reference** (EMA: 2.21% and 2.11%), and per-column agreement is 59.09% and 56.85% against 84.92%. Raw weights are slightly worse than EMA here, so the EMA is not the cause. The continuous values also suffer: at NFE=64 the W1 is 4.2–6.4× the floor at β=1, against 1.6–2.2× at β=0, and generated rows are far less likely under the true density. The full grid is in Appendix B.

**Figure B4. Full asymmetric grid at matched NFE=32 (original EMA results; raw-weight tables in Appendix B).** Top panels show signed agreement error; bottom panels show W1 divided by its matched floor. Zero signed error and a ratio near one are the desired reference behavior. A low agreement error alone is insufficient. Source: B Figure 20; one training seed per cell.

![B nine-cell grid showing agreement errors and continuous discrepancy](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig20_dataset_b_agreement_ablations.png)

> End of part 1 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-2-of-4.md
