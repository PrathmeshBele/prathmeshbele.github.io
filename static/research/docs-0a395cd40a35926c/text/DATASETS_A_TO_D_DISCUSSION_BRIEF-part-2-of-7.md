> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 2 of 7. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-1-of-7.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-3-of-7.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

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

**Table A2. Learned results with more steps, against the floor.** Raw weights; 12 runs per budget (3 trained models × 4 sampling seeds), each with 4,000 generated and 10,000 reference samples. Floors use 300 comparisons of exact data at the same sizes. Source: A report, "Phase 4 Multi-Seed Re-Evaluation".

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
- **How this was checked.** <span class="preread">Pre-read</span> A first check on 17 November (one seed, 1,024 rows) found raw VR 0.838 against EMA 0.531 at N = 32. On 29 November all 11 asymmetric and standardised checkpoints were re-scored. The repeat of the original EMA evaluation matched to 4 decimals in every repeated condition. Of four predictions written beforehand, three held and one failed narrowly: raw weights had more spread in all 54 conditions but lower W1 in only 52 (the two exceptions are at β = 1, ρ = 0). Log: `EXP-20261129-B-RAWEMA`.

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

### 5.2 How it works

**The data.** Each example has **five labelled nodes, a graph on the ten possible edges, and five 2D positions**. Graphs are paths, random trees, or graphs with cycles (5–6 edges).
- **Rules:** connected nodes sit at distance 1 ± 0.15; unconnected nodes are at least 0.60 apart.
- **Symmetry:** shapes are centred and free to rotate and reflect, so one graph has many valid shapes.
- **Dependence:** at ρ = 1 every graph comes with a matching shape; at ρ = 0 the shape is unrelated to the graph; ρ = 0.5 mixes the two. The share of valid rows in the data is 1.000, 0.515 and 0.031.

**Figure C1. A valid example.** This four-edge tree is connected, each edge has length 1, and all non-edges are far enough apart. The orange plus is the centre. It is a design illustration, not a generated sample.

![C graph geometry and evaluation design](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_geometry_design.png)

**Noise.** As before, coordinates get Gaussian noise and edges are masked. In C each kind of data has its own noise time, $t_X$ for coordinates and $t_C$ for edges, so the network can be asked to denoise one while the other is clean, noisy or fully masked.

**Figure C2. The three noising paths used in training.** Top: both kinds noised together ($t_X = t_C$), used by parallel, micro-cascade and interleaved sampling. Middle: coordinates first, then edges; a graph-first cascade runs this backwards. Bottom: edges first, then coordinates; a shape-first cascade runs this backwards. Grey dots: all nodes of 400 rows; the coloured graph is one example; dotted lines are masked edges. Source: C report, file fig37.

![C forward noising along the three paths used in training](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig37_dataset_c_forward_corruption.png)

**The network.** A 1.9-million-parameter Transformer that treats nodes symmetrically. It predicts clean coordinates and edge probabilities from the noisy state and both noise times. It is trained for 100,000 steps with squared error on coordinates plus a weighted edge cross-entropy. The noise times are a mixture: 40% equal times, plus independent times and the clean-or-masked cases the cascades need. Raw and EMA weights are both scored; **raw weights are reported**.

**Five samplers, compared at matched calls:**

| Sampler | How generation proceeds | Calls |
| --- | --- | ---: |
| Parallel | update graph and shape together | N |
| Graph-first (C-first) cascade | generate the graph fully, then the shape given the clean graph | 2N |
| Shape-first (X-first) cascade | generate the shape fully, then read the graph off the clean shape | 2N |
| Micro-cascade | within each step, update the graph, then the shape given the new graph | 2N |
| Interleaved | alternate shape and graph updates | 2N |

**Exact oracles.** C has no closed-form density, so the oracles are exact for a **bank** of 200,000 clean examples (with all rotations and reflections). Given a noisy state, each bank example is weighted by how well it explains the noisy coordinates and the visible edges.
- The **mean oracle** returns the weighted average: the perfect version of a squared-error network.
- The **sampling oracle** returns one bank example drawn by weight. It makes every sampler an exact sampler of the bank, so it tests the sampler, noise and metric code.

**The trust check (gate G0).** Before any learned result was read, the sampling oracle was run through all 5 samplers at 7 step counts (ρ = 1).
- The rule written in advance: at most 14 of 140 tests above the floor, and none above 1.5 times it.
- Result: 10 of 140 tests exceeded the floors used then, the largest by 19% (7 of 140 and 11% against the later 200-draw floors). Validity and chord collapse matched exactly in all 35 cells. It passed.
- At ρ < 1 no gate was written. Three-seed means pass the same rule, but one seed at ρ = 0.5 had four validity cells above 1.5 times the floor (likely sampling error of the bank, much smaller than the deficits below).

**So every deficit below belongs to the denoiser, mean or learned.**

**Tasks.** Task 1 is joint generation (5,000 rows per cell). Task 2 generates a shape for each of five fixed graphs: a path, a star, a 5-cycle, a Y-shaped tree, and the most common 6-edge graph ("top6"). Task 3 reads the graph off a given clean shape.

**Table C1. Dataset C scores.** Floors are the 95th percentile of the score's distance from the target over 200 independent clean-data draws of the same size (ρ = 1).

| Score | What it checks | How to read it |
| --- | --- | --- |
| Validity | share of rows whose graph meets every distance rule (disconnected graphs are caught by the class score) | match the data (1.000 at ρ = 1); floor 0 at ρ = 1 |
| Chord collapse | share of two-edge nodes whose two edges both fold too short | target 0; a sign that the shape was squashed to its centre |
| Struct-class TV | error in the mix of graph classes (path, branched tree, 5-edge, 6-edge, other) | lower is better; floor 0.015; the main graph score |
| Shape spread ratio, CDR | spread of the ten pairwise distances, generated over data | target 1; C's version of B's VR; main score on Task 2 |
| Bond-angle W1 | error in the angles between edges | lower is better; floor 0.010 |
| Edge–distance TV | whether edges sit at the right distances | lower is better; floor 0.0045 |

Learned values are means over **3 training seeds × 3 evaluation seeds** (the ρ = 0 run has one training seed); oracle values average 3 evaluation seeds. 19 networks were trained in all, in four run sets named C-E1 to C-E4 here (not to be confused with Dataset E): the main model (C-E1), edge-loss weights (C-E2), equal-times-only training (C-E3), and ρ = 0.5 and 0 (C-E4).

**Figure C3. Reverse denoising from the same starting noise, parallel sampler, N = 16.** Rows: learned model (raw weights), mean oracle, sampling oracle. The learned model and the mean oracle follow almost the same path, which is Result 2 in picture form. The sampling oracle draws a different but equally valid graph. Validity is over 400 rows, so these values are illustrative. Source: C report, file fig32.

![C reverse denoising trajectories for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig32_dataset_c_reverse_parallel.png)

### 5.3 Result 1: the average step squashes shapes; parallel is best at low cost

At full noise, the average of a shape that can rotate freely is its centre. So a one-step average predictor puts every node at the centre, whatever the data. What matters is how slowly it recovers as steps are added.

**Why averaging breaks shapes: chord collapse.** <span class="preread">Pre-read</span> A node with two edges can fold to either side of the line joining its two neighbours, and both folds are valid. Their average lies on that line, at the foot of the perpendicular. By Pythagoras, the distance from that point to each neighbour is shorter than the edge, so averaging two valid folds shortens *both* edges and can push other nodes into clashes. The mean oracle's chord collapse falls from 100% at one step to under 0.1% by 8 steps in the fixed-graph test.

**Table C2. Mean-oracle validity on Task 2, by number of steps** (ρ = 1). <span class="preread">Pre-read</span> The sampling oracle is 100% valid at every N.

| Fixed graph | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Path | 0 | 0 | 0.39 | 0.97 | 1.00 |
| Star | 0 | 0 | 0.64 | 0.99 | 1.00 |
| 5-cycle | 0 | 0 | 0.31 | 0.96 | 1.00 |
| Y-tree | 0 | 0 | 0.45 | 0.98 | 1.00 |
| top6 | 0 | 0 | 0.07 | 0.88 | 1.00 |

**Figure C4. Final samples against the number of steps, parallel sampler.** At N = 1 the learned model and the mean oracle put all nodes at one point; by N = 4 shapes appear but most break a rule. The sampling oracle is valid at every N. Source: C report, file fig33.

![C final samples against number of steps for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig33_dataset_c_final_samples_parallel.png)

**Table C3. Matched calls, Task 1, ρ = 1.** <span class="preread">Pre-read</span> Learned / mean oracle. Bold: the best learned value at each budget.

| Calls | Parallel validity | Parallel struct TV | C-first validity | C-first struct TV |
| ---: | ---: | ---: | ---: | ---: |
| 8 | **0.748** / 0.917 | **0.150** / 0.141 | 0.333 / 0.375 | 0.264 / 0.265 |
| 16 | **0.927** / 0.994 | **0.082** / 0.071 | 0.849 / 0.960 | 0.149 / 0.152 |
| 32 | **0.969** / 1.000 | **0.054** / 0.034 | 0.959 / 0.995 | 0.082 / 0.086 |
| 64 | 0.974 / 1.000 | 0.047 / 0.026 | **0.978** / 0.999 | **0.041** / 0.044 |
| 128 | 0.971 / 1.000 | 0.038 / 0.008 | **0.976** / 0.999 | **0.017** / 0.020 |

**Figure C5. Left: mean-oracle validity against steps, per graph. Right: learned validity against matched calls.** <span class="preread">Pre-read</span> Values from the C report §6.1 and §7.3.

![C exact mean oracle collapse and learned samplers at matched cost](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_results_exact_vs_learned.png)

- **The average step collapses the geometry.** No graph is valid at one or two steps, and the hardest graph needs about 16. Drawing instead of averaging removes the failure.
- **The cost is larger when the graph constrains the shape less** (ρ < 1), and for flexible graphs such as the star.
- **Validity alone can mislead the other way.** top6's spread (CDR) is about 1.02 at N = 4 while only 7% of its graphs are valid. So validity and chord collapse are the main readouts of this failure.
- **Matched cost changes the ranking.**
  - Up to 32 calls, parallel is best, for the learned model and the oracle. Below about 16 calls every sampler fails, because the average step fails.
  - At 64 calls the learned graph-first cascade is slightly ahead (validity 0.978 against 0.974; struct TV 0.041 against 0.047), though the mean oracle still prefers parallel.
  - At 128 calls, deciding the graph first is clearly best for the learned model: struct TV 0.017, near the 0.015 floor, better than parallel in all 9 seed pairs.

> End of part 2 of 7. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-3-of-7.md
