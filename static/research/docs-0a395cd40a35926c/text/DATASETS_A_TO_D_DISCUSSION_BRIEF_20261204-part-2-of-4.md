> Plain text version of "Hybrid Diffusion Research Discussion", part 2 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-1-of-4.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-3-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204.html)

### What the additional controls tell us

**Training support and direction (EMA weights).** At the central target, cascade agreement changes from 63.96% under the old synchronous protocol to 84.19% under the asymmetric protocol. This is consistent with better support for its conditioning states, but RNG handling and reference/checkpoint procedures also changed. Continuous-first generation performs poorly in the directional extension; its required conditions were weakly supported, so this does not establish an intrinsic superiority of the discrete-first order. Even an exact final category posterior cannot repair an already distorted continuous marginal.

**Standardization.** Scored with EMA weights, standardizing X looked harmful: at β=0, cascade N=32, VR fell from about 0.545 to about 0.47. Re-scored with raw weights, the difference almost vanishes (VR 0.861 → 0.849; differences of −0.008 to −0.012 at N=16–64, one training seed). Standardization also changes the balance between coordinate MSE and categorical loss, so B gives no real evidence for a loss-balance trade-off (W6); C's direct test of the edge-loss weight was also inconclusive.

**Candidate selection (EMA weights).** Selecting higher-density samples from M already-conditional proposals raises agreement from 84.43% at M=1 to 89.42% at M=8, while worsening W1 from 0.2820 to 0.3624. The extension’s reference agreement is 85.03%. This procedure favors high-density cores and is not a calibrated correction: weighting an exact conditional proposal by that same conditional density approaches a density-squared distribution as the candidate pool grows. Appendix C retains its full diagnostics and compute caveat.

### What we infer

Predicting an average at each step loses spread, and more steps reduce but do not remove that loss. This is B’s remaining dispersion problem, and with raw weights the trained network adds only 1–2% to it at β=0. The larger gap in B’s original results was the EMA weights, now confirmed on every asymmetric checkpoint. Sampling order is a trade-off at fixed NFE: the cascade pairs best, parallel keeps the numbers best, and no tested method solves agreement, whole-row structure and continuous fidelity together. The β=1 failure is real (it survives raw weights; its cause is unknown): whole-row structure collapses, and the continuous values are much worse than at β ≤ 0.5. Invertibility means it is not caused by information being removed from the target; curvature and conditioning are plausible contributors, not tested. All asymmetric and standardised B findings rest on one training seed per cell, and the fixed 35,000-step budget is not proof of convergence.

## Dataset C

### What we are checking

C asks whether the mechanisms found in A and B also appear when **discrete topology and continuous geometry must satisfy relational constraints**, and whether a generator keeps the many valid shapes one graph can take. If generation fails, is the cause the average step, the sampler order, the training support, or the learned network? C is a controlled geometry benchmark, not a molecular simulator.

### The experiment and how it works

Each example has **five labelled nodes, a graph on the ten possible edges and five 2D positions**. Graphs are paths, random spanning trees or cycle-rich graphs with 5–6 edges.
- **Constraints:** bonded nodes sit at distance 1 ± 0.15; unbonded nodes are at least 0.60 apart.
- **Symmetry:** shapes are centred, with full freedom to rotate and reflect, so one graph has many valid shapes.
- **Dependence:** at ρ = 1 every graph comes with a matching shape. At ρ = 0 the shape is unrelated to the graph, and ρ = 0.5 mixes the two. Reference validity is 1.000, 0.515 and 0.031 respectively.

**Figure C1. An admissible illustrative graph and its geometry.** This four-edge tree is connected, each active edge has length 1, and all non-edges satisfy the separation threshold. The orange plus marks the centroid. This is a design illustration, not a learned sample.

![C graph geometry and evaluation design](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_geometry_design.png)

**Noising.** As in A and B, the forward process adds Gaussian noise to the coordinates and masks edges. In C each data type has its own noise time, $t_X$ for coordinates and $t_C$ for edges, so a model can be asked to denoise one while the other is clean, noisy or fully masked.

**Figure C2. Forward noising used in training.** Top row: both data types are noised together ($t_X = t_C$), the path used by parallel, micro-cascade and interleaved sampling. Middle: coordinates are noised first, then edges are masked; a topology-first cascade reverses this path. Bottom: edges are masked first, then coordinates are noised; a geometry-first cascade reverses it. Grey dots are all nodes of 400 validation rows; the coloured graph is one example; dotted lines are masked edges. Source: C figure 37.

![C forward noising along the three paths used in training](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig37_dataset_c_forward_corruption.png)

**Model and training.** A **1.9-million-parameter relational Transformer**, which treats nodes symmetrically, predicts clean coordinates and edge probabilities from the noisy state and both noise times. It is trained for 100,000 steps with coordinate MSE plus a weighted edge cross-entropy. The noise times are drawn from a mixture: 40% equal times, plus independent times and the clean-or-masked conditions that the two cascades and the conditional tasks need. Raw and EMA weights are both scored; **raw weights are reported**.

**Samplers.** Five reverse samplers share one interface. Four cost two network calls per step, so samplers are compared at matched network calls (NFE).

| Sampler | How generation proceeds | Network calls |
| --- | --- | ---: |
| Parallel | Update topology and geometry together | N |
| Topology-first (C-first) cascade | Generate the graph fully, then the shape given the clean graph | 2N |
| Geometry-first (X-first) cascade | Generate the shape fully, then read the graph off the clean shape | 2N |
| Micro-cascade | Within each step, update the graph, then the shape given the new graph | 2N |
| Interleaved | Alternate shape and graph updates | 2N |

**Exact oracles.** C has no closed-form density, so the oracles are exact for a bank of 200,000 clean examples, symmetrised over rotations and reflections. Given a noisy state, the bank posterior weights each example by how well it explains the noisy coordinates and the unmasked edges.
- The **mean oracle** returns the posterior mean: the perfect version of what an MSE-trained network outputs, as in A and B.
- The **sampling oracle** returns one bank example drawn from the posterior. It turns every sampler into an exact sampler of the bank, so it tests the sampler, noise and metric code.

**Gate G0.** Before any learned result was read, the sampling oracle was passed through all 5 samplers at 7 step counts at ρ = 1. It reproduced the reference within the pre-declared pass rule (at most 14 of 140 tests above the floor, none above 1.5×): against the floors used at the time, 10 of 140 tests exceeded the finite-sample floor, the largest by 19%; against the later 200-draw floors it is 7 of 140 and 11%. Validity and chord collapse matched exactly in all 35 cells. At ρ < 1 no gate was written; three-seed means pass the same rule, but one seed at ρ = 0.5 had four validity cells above 1.5× the floor (likely bank sampling error, much smaller than the later deficits). Every deficit below is therefore a property of the denoiser, mean or learned.

**Tasks.** Task 1 is joint generation (5,000 rows per cell). Task 2 generates a shape for each of five fixed graphs: a path, a star, a 5-cycle, a Y-shaped tree and the most common 6-edge graph, called top6. Task 3 reads the graph off a given clean shape.

**Table C1. Dataset C diagnostics.** Floors are the 95th percentile of the metric's distance from the target over 200 independent clean-data draws of the same size, at ρ = 1.

| Diagnostic | What it checks | How to interpret it |
| --- | --- | --- |
| Validity | Share of rows whose graph meets every bond and spacing rule (disconnected graphs are caught by the class metric, not here) | Match the reference (1.000 at ρ = 1); two-sided at ρ < 1. Floor 0 at ρ = 1. |
| Chord collapse | Share of two-bond nodes whose bonds both fold too short | Target 0; a sign that the shape was squashed to its centre. |
| Struct-class TV | Error in the mix of graph classes: path, branched tree, 5-edge, 6-edge and other | Lower is better; floor 0.015. The main topology metric. |
| Shape dispersion ratio, CDR | Spread of the ten pairwise distances in generated rows over the reference spread | Target 1; the analogue of B's VR. Below 1 means too little spread. Primary on Task 2. |
| Bond-angle W1 | Error in the distribution of angles between bonds | Lower is better; floor 0.010. |
| Edge–distance contingency TV | Whether edges sit at the right distances | Lower is better; floor 0.0045. |

Learned values are means over **3 training seeds × 3 evaluation seeds** (the ρ = 0 run has one training seed); oracle values average 3 evaluation seeds. 19 models were trained in all: the main model (E1), edge-loss weights (E2), joint-only training (E3), and ρ = 0.5 and 0 (E4).

**Figure C3. Reverse denoising with the same starting noise, parallel sampler, N = 16.** Rows: learned model (raw weights), mean oracle, sampling oracle. The learned model and the mean oracle follow almost the same path from the same start, which is the visual form of Result 2. The sampling oracle draws a different but equally valid graph. Validity is over 400 rows, so these values are illustrative. Source: C figure 32.

![C reverse denoising trajectories for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig32_dataset_c_reverse_parallel.png)

### Result 1: The average step squashes shapes, and parallel sampling is best at low cost

At full noise, the average of a law that can be rotated freely is its centre, so a one-step mean predictor puts every node on the centroid, whatever the data. The evidence is how slowly it recovers as steps are added.

**Table C2. Mean-oracle validity on Task 2, by number of steps.** ρ = 1. The sampling oracle is 100% valid at every N.

| Fixed graph | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Path | 0 | 0 | 0.39 | 0.97 | 1.00 |
| Star | 0 | 0 | 0.64 | 0.99 | 1.00 |
| 5-cycle | 0 | 0 | 0.31 | 0.96 | 1.00 |
| Y-tree | 0 | 0 | 0.45 | 0.98 | 1.00 |
| top6 | 0 | 0 | 0.07 | 0.88 | 1.00 |

**Figure C4. Final samples against the number of steps, parallel sampler.** At N = 1 the learned model and the mean oracle put all nodes at one point; by N = 4 shapes appear but most break a rule. The sampling oracle is valid at every N. Source: C figure 33.

![C final samples against number of steps for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig33_dataset_c_final_samples_parallel.png)

**Table C3. Matched network calls, Task 1, ρ = 1.** Learned / mean oracle. Bold marks the best learned value at each budget.

| NFE | Parallel validity | Parallel struct TV | C-first validity | C-first struct TV |
| ---: | ---: | ---: | ---: | ---: |
| 8 | **0.748** / 0.917 | **0.150** / 0.141 | 0.333 / 0.375 | 0.264 / 0.265 |
| 16 | **0.927** / 0.994 | **0.082** / 0.071 | 0.849 / 0.960 | 0.149 / 0.152 |
| 32 | **0.969** / 1.000 | **0.054** / 0.034 | 0.959 / 0.995 | 0.082 / 0.086 |
| 64 | 0.974 / 1.000 | 0.047 / 0.026 | **0.978** / 0.999 | **0.041** / 0.044 |
| 128 | 0.971 / 1.000 | 0.038 / 0.008 | **0.976** / 0.999 | **0.017** / 0.020 |

**Figure C5. Left: mean-oracle validity against steps, per graph. Right: learned validity against matched network calls.** Values from the C report §6.1 and §7.3.

![C exact mean oracle collapse and learned samplers at matched cost](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_results_exact_vs_learned.png)

- **The average step collapses the geometry.** No graph is valid at one or two steps, and the hardest graph needs about 16 steps. The sampling oracle shows that drawing instead of averaging removes the failure.
- **The cost is larger when the graph constrains the shape less** (ρ < 1), and for flexible graphs such as the star.
- **Validity alone can be misleading in another way.** Shape spread (CDR) for top6 is about 1.02 at N = 4 while only 7% of graphs are valid, so validity and chord collapse are the primary readouts of this failure.
- **Matched cost changes the ranking.** Up to 32 calls, parallel sampling is best for both the learned model and the oracle; below about 16 calls every sampler fails because the average step fails. At 64 calls the learned graph-first cascade is already slightly ahead (validity 0.978 against 0.974, struct TV 0.041 against 0.047), although the mean oracle still prefers parallel. At 128 calls, deciding the graph first is clearly best for the learned model (struct TV 0.017, near the 0.015 floor, better than parallel in all 9 seed pairs).

### Result 2: The trained model keeps nearly as much spread as the perfect average predictor

**Table C4. Shape spread (CDR) on Task 2 at N = 64, parallel sampler.** Target 1; floors 0.008–0.029.

| | Path | Star | 5-cycle | Y-tree | top6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned, raw weights | 1.000 | 0.975 | 0.991 | 0.989 | 1.015 |
| Mean oracle | 0.995 | 0.975 | 0.998 | 1.013 | 1.011 |

- **No extra shrinkage.** The learned CDR is within 0.1 of the mean oracle's in all 10 Task-2 cells and 8 of 10 Task-1 cells at N ≥ 32. No cell is at or below 0.8× the oracle, the pre-registered threshold for an extra learned gap. B's apparent learned shrinkage (VR 0.53 against 0.87) was mostly an EMA effect, as B's later raw-weight re-scoring confirmed.
- **A small shortfall remains.** Spread measured per labelled graph is 1–7% below the oracle's.
- **Raw and EMA weights** differ by less than 0.1 in CDR from N = 8. Raw weights carry a little extra geometric noise, which EMA averaging removes.

### Result 3: Small geometric errors, made large by treating generated shapes as exact

**Table C5. Learned model against both oracles, Task 1 at N = 64, ρ = 1.** Learned ± SE over training seeds / mean oracle / sampling oracle.

| Sampler | Validity | Struct TV | Shape CDR |
| --- | ---: | ---: | ---: |
| Parallel | 0.974 ± 0.002 / 1.000 / 1.000 | 0.047 / 0.026 / 0.013 | 0.999 / 0.993 |
| C-first | 0.976 ± 0.001 / 0.999 / 1.000 | **0.017** / 0.020 / 0.007 | 0.997 / 1.009 |
| X-first | 0.962 ± 0.007 / 1.000 / 1.000 | **0.209** / 0.043 / 0.007 | 0.887 / 0.991 |
| Floor / target | 0 / 1.000 | 0.015 / 0 | 0.044 / 1 |

- **Near misses.** Learned validity plateaus at about 0.975. 75–91% of invalid graphs fail only on spacing (all five samplers; 75–88% for the three shown), typically two unbonded nodes about 0.01 too close. This holds even for C-first, which fixes the graph before any shape exists, so these are geometric errors.
- **The hardest graph shows it most.** top6 reaches 0.85–0.90 validity, against 1.00 for the oracle. The model gets its two shape modes and their weights right, but the spread within the rarer mode is ten times the data's.
- **The cause is mostly the network.** Given *true* shapes with a little noise, one denoising call puts 58% of bonds within 0.005 of length 1, against 83% in the data and 51% in generated samples (parallel sampler). About three quarters of the parallel sampler's precision gap appears even from true inputs.
- **The graph is written into fine detail of the shape.** The data generator relaxes each bond to almost exactly length 1, so 83% of bonds lie within 0.005 of it while unbonded pairs spread widely. The network uses this: from clean shapes it reads the exact true graph 98.5% of the time, as good as the true graphs on every metric.

**Figure C6. Geometry-first cascade, N = 16: eight examples per panel.** The shape is generated first (first two columns), then the graph is read off it (third column). The learned model and the mean oracle produce similar shapes, but the learned graph readout is told the shape is exact. Validity is over 400 rows. Source: C figure 32g.

![C geometry-first reverse trajectories for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig32g_dataset_c_reverse_cascade_x_first.png)

**Telling the network the shape is exact turns small errors into large ones.** The X-first cascade reads the graph off its own slightly imprecise shape while telling the network that shape is exact ($t_X = 0$). Its graph error is five times the oracle's (0.209 against 0.043). The same readout recovers when told an effective noise level instead.

**Table C6. Graph readout from imprecise shapes: told exact against told slightly noisy.** Struct TV, learned readout, $N = 64$.

| Shape that is read | Told exact ($t_X = 0$) | Told noisy |
| --- | ---: | ---: |
| True shape + jitter 0.02 | 0.243 | **0.008** ($t_X = 0.02$) |
| True shape + jitter 0.05 | 0.316 | **0.014** ($t_X = 0.05$) |
| Mean oracle's generated shape | 0.186 | **0.029** ($t_X = 0.01$) |
| Exact true shape | **0.010** | 0.034 ($t_X = 0.02$) |

**Table C7. The X-first cascade with a tuned noise level.** The level was chosen on a held-out split by a fixed rule (lowest graph error at $N = 64$), which picked $t_X = 0.03$, and was then reported once.

| X-first cascade, $N = 64$ | Told exact | Tuned, $t_X = 0.03$ |
| --- | ---: | ---: |
| Struct TV, $\rho = 1$ | 0.209 | **0.052** |
| Validity, $\rho = 1$ | **0.962** | 0.929 |
| Validity, ρ = 0.5 (reference 0.515) | 0.228 | **0.440** |
| Contingency TV, ρ = 0.5 | 0.099 | **0.026** |

**Figure C7. Left: graph error when a shape is read as exact against read as slightly noisy. Right: validity before and after one extra denoising call (exploratory).** Values from the C report §7.4 and §7.5.

![C reading generated geometry with an effective noise level, and one extra denoising call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_interface_fixes.png)

- **The fix costs some validity.** The graph error falls by a factor of four, at a cost of 3.3 points of validity, because the readout now accepts slightly imperfect bonds.
- **Re-noising and refining finished samples makes them worse** (parallel validity 0.974 → 0.957–0.975).
- **One extra call that treats a finished sample as slightly noisy** (t = 0.05, no noise added) raises validity to about 0.99 and top6 from 0.85 to 0.98. It keeps the graph fixed, so it fixes consistency, not the graph distribution. Its reading was not pre-registered, so it is exploratory.
- **A possible reading:** the network corrects errors up to the noise level it is told. At the last step its input carries larger errors than that, so it under-corrects. An alternative, that the call acts as a learned projection, is not ruled out.

### What the additional controls tell us

**Edge-loss weight (E2, B's trade-off).** A larger edge weight lowers validity and geometric precision without sharpening topology, so the sharpness side of B's trade-off does not reproduce; spread falls only weakly, for 2 of 5 graphs. Weights 0.1–0.3 are best of those tested. The verdict is inconclusive.

**Training support (E3).** Trained only on equal noise times, the cascades and graph-conditioned generation break. With the mixture, the parallel sampler loses about one point of validity and about 0.008 of struct TV (3–3.5 standard errors; “not confirmed” by the floor rule written in advance); its geometry and spread are unaffected.

**Dependence (E4, ρ = 0.5 and 0).** The trained model loses part of the mix of matched and unrelated rows, most for cyclic graphs; the oracles keep it. Given clean shapes at ρ = 0.5, the graph readout needs many steps (validity 0.30 at N = 1, 0.51 at N = 64, reference 0.52), because the posterior then spreads over many correlated graphs.

**Rare collapse (E5).** Learned chord collapse is at most 6 × 10⁻⁵ from N = 32 in Tasks 1 and 2 (at most 4.3 × 10⁻⁴ at N = 16, in top6), so the planned equivariant-network control was not triggered (under a rule fixed after one seed's data).

### What we infer

- **The average step is the main source of lost spread** in B and C, now including multimodal shapes, and it dominates at low budgets. With raw weights the trained model adds little to it.
- **The trained model's own errors are small geometric inaccuracies near hard limits,** mostly from its accuracy at very low noise.
- **Treating generated values as exact can turn those small errors into large ones.** Stating an effective noise level for the generated value is a cheap fix that removes most of the damage, at some cost in validity.
- **Sampler choice depends on budget.** Parallel is best at low cost; deciding the graph first is best at high cost, because it never reads edges off its own imprecise shape.

Two cautions: C's precision fingerprint is a property of how its data were generated, and the noise-level corrections are heuristics, not models of the error. Full results, verdicts and limitations are in the [C milestone report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md).

## What the literature review changed

Two deep literature reviews (22 November 2026; Claude, Neon) placed A–C against prior work. They agree on the main points.

| Our finding | What the literature says | What stays open |
| --- | --- | --- |
| The average step loses spread at few steps (A, B, C) | **Known theory.** The optimal reverse covariance (Analytic-DPM, 2022) predicts it. With our schedule, a unit Gaussian keeps 0.436 / 0.774 / 0.872 / 0.931 of its variance at N = 4 / 16 / 32 / 64 under a perfect average step, against B's 0.430 / 0.774 / 0.880 / 0.940. Adding the missing covariance term keeps 1.000 at every N | Few-step steps that keep validity when the posterior is branched or shaped by symmetry, over coupled label–value states |
| Independent label and value draws break the pairing (A); column scores hide whole-row errors (B) | **Known** for purely discrete diffusion and for tabular evaluation | A bound for coupled Gaussian × masked steps |
| EMA without warm-up shrinks spread (A, B) | **A known pitfall** (EDM2); reviewers will read it as a configuration error. In B it inflated continuous error 2–6× at β ≤ 0.5 and created two spurious findings (the learned shrinkage and the standardisation effect) | — |
| Treating a generated value as exact makes small errors large (C) | **Known within one data type:** conditioning augmentation in cascaded diffusion, shifted timesteps, Diffusion Forcing | The cross-modal version; a rule for the noise level; how it depends on decision sharpness; calibration of generated decisions |
| Parallel best at low cost, graph-first best at high cost (C) | **Not found** in prior work | A theory of which data type to generate first |
| Exact-oracle benchmark for mixed data | **Not found;** precedents exist only for purely discrete or purely continuous models | — |

**One idea, two mechanisms.** "A single best guess is used where uncertainty should be passed on" holds only if two cases are kept apart:
- **The average step:** the step uses the mean where the posterior is genuinely broad. This happens even with a perfect denoiser.
- **Exact conditioning:** a step treats a generated value as if it came from the data. If it did, exact conditioning would be correct. So this failure needs the generated value to be off-distribution.

The two meet when an average-step history is the off-distribution input. D tested that link (below).

**What this means for D.** Neither review found prior work on D's core questions: decision calibration against exact probabilities, branch blending against exact likelihoods, the dependence on decision sharpness, and joint against step-by-step generation at matched cost. D was the most clearly new part of the programme at the time; its results are below.

## Dataset D

### What this dataset checks

D asks whether mixed generation preserves **decision probabilities, decision-dependent motion, and uncertainty across a sequence**. It follows directly from C: does treating generated history as exact cause wrong decisions and accumulating errors over time?

Each example is a short pick-and-place story in 2D.
- A gripper moves towards an object, and a grasp succeeds or fails, with a probability that depends on how close it got.
- After a successful grasp the arm holds the object (heavier) and carries it to a deposit point.
- After a failure it recoils and tries again.
- A successful place releases the object and sends the arm back.

Motion and events alternate, and each depends on the other.

**Figure D1. Eight examples of the Dataset D data** (two events, three motion blocks). Circles are successes, crosses failures; dashed lines are the reach thresholds; titles give the outcomes and their true probabilities. Source: the D data report.

![Eight Dataset D examples](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig47_dataset_d_gallery.png)

### What the data are like

- **Every probability is known.** The generator is built so that every probability is known exactly: given the events, the motion is exactly Gaussian, and each event follows a known probit of the gripper's progress. Every example stores the true probability of each event. Models can therefore be scored against the truth, not only against other samples.
- **Events are genuinely uncertain.** About 55–65% are close calls (probability between 0.1 and 0.9), and both outcomes are common.
- **Events shape the motion clearly.** After a failure the arm recoils and retries; after a success it heads to the deposit. The two futures are well separated, so a model that blends them would be easy to detect.
- **Long sequences are stable,** so errors that grow over time will belong to the model.

**Figure D2. The motion after the first event, by outcome.** Thin lines are examples; thick lines the exact mean paths; the dotted line is their average, which is what predicting an average would aim for. Left to right: the real task, a version where only mass and recoil depend on the event, and a control where nothing does. Source: the D data report.

![D branches after the first event](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig42_dataset_d_feedback_branches.png)

> End of part 2 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-3-of-4.md
