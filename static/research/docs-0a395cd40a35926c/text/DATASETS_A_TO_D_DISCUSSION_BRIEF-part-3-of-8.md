> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 3 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-2-of-8.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-4-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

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

### 5.4 Result 2: the trained model keeps about as much spread as the perfect average predictor

**Table C4. Shape spread (CDR) on Task 2 at N = 64, parallel sampler.** Target 1; floors 0.008–0.029.

| | Path | Star | 5-cycle | Y-tree | top6 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Learned, raw weights | 1.000 | 0.975 | 0.991 | 0.989 | 1.015 |
| Mean oracle | 0.995 | 0.975 | 0.998 | 1.013 | 1.011 |

- **No extra shrinkage.** The learned CDR is within 0.1 of the mean oracle's in all 10 Task-2 cells and in 8 of 10 Task-1 cells at N ≥ 32. No cell is at or below 0.8 times the oracle, the threshold written in advance for an extra learned gap. B's apparent learned shrinkage (VR 0.53 against 0.87) was mostly the EMA, as B's raw-weight re-scoring later confirmed.
- **A small shortfall remains.** Spread measured per labelled graph is 1–7% below the oracle's.
- **Raw and EMA** differ by less than 0.1 in CDR from N = 8. Raw weights carry a little extra geometric noise, which EMA averaging removes.

### 5.5 Result 3: small geometric errors, made large by treating generated shapes as exact

**Table C5. Learned model against both oracles, Task 1 at N = 64, ρ = 1.** <span class="preread">Pre-read</span> Learned (± SE over training seeds) / mean oracle / sampling oracle.

| Sampler | Validity | Struct TV | Shape CDR |
| --- | ---: | ---: | ---: |
| Parallel | 0.974 ± 0.002 / 1.000 / 1.000 | 0.047 / 0.026 / 0.013 | 0.999 / 0.993 |
| C-first | 0.976 ± 0.001 / 0.999 / 1.000 | **0.017** / 0.020 / 0.007 | 0.997 / 1.009 |
| X-first | 0.962 ± 0.007 / 1.000 / 1.000 | **0.209** / 0.043 / 0.007 | 0.887 / 0.991 |
| Floor / target | 0 / 1.000 | 0.015 / 0 | 0.044 / 1 |

- **Near misses.** Learned validity levels off at about 0.975. 75–91% of the invalid graphs fail only on spacing (all five samplers; 75–88% for the three shown), typically two unconnected nodes about 0.01 too close. This holds even for C-first, which fixes the graph before any shape exists, so these are geometric errors.
- **The hardest graph shows it most.** top6 reaches 0.85–0.90 validity, against 1.00 for the oracle. The model gets its two shape modes and their weights right, but the spread within the rarer mode is ten times the data's.
- **The cause is mostly the network.** Given *true* shapes with a little noise, one network call puts 58% of edges within 0.005 of length 1, against 83% in the data and 51% in generated samples (parallel sampler). About three quarters of the parallel sampler's precision gap appears even from true inputs.
- **The graph is written into fine detail of the shape.** The data generator relaxes each edge to almost exactly length 1, so 83% of edges lie within 0.005 of it while unconnected pairs spread widely. The network uses this: from clean shapes it reads the exact true graph 98.5% of the time.

**Figure C6. Shape-first cascade, N = 16: eight examples per panel.** The shape is generated first (first two columns), then the graph is read off it (third column). The learned model and the mean oracle make similar shapes, but the learned graph readout is told the shape is exact. Validity is over 400 rows. Source: C report, file fig32g.

![C geometry-first reverse trajectories for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig32g_dataset_c_reverse_cascade_x_first.png)

**Telling the network the shape is exact turns small errors into large ones.** The X-first cascade reads the graph off its own slightly imprecise shape while telling the network the shape is exact ($t_X = 0$). Its graph error is five times the oracle's (0.209 against 0.043). The same readout recovers when told a small noise level instead.

**Table C6. Reading the graph off imprecise shapes: told exact, or told slightly noisy.** <span class="preread">Pre-read</span> Struct TV, learned readout, N = 64.

| Shape that is read | Told exact ($t_X = 0$) | Told noisy |
| --- | ---: | ---: |
| True shape + jitter 0.02 | 0.243 | **0.008** ($t_X = 0.02$) |
| True shape + jitter 0.05 | 0.316 | **0.014** ($t_X = 0.05$) |
| Mean oracle's generated shape | 0.186 | **0.029** ($t_X = 0.01$) |
| Exact true shape | **0.010** | 0.034 ($t_X = 0.02$) |

**Table C7. The X-first cascade with a tuned noise level.** <span class="preread">Pre-read</span> The level was chosen on a held-out split by a fixed rule (lowest graph error at N = 64), which picked $t_X = 0.03$; it was then reported once.

| X-first cascade, N = 64 | Told exact | Tuned, $t_X = 0.03$ |
| --- | ---: | ---: |
| Struct TV, ρ = 1 | 0.209 | **0.052** |
| Validity, ρ = 1 | **0.962** | 0.929 |
| Validity, ρ = 0.5 (data 0.515) | 0.228 | **0.440** |
| Edge–distance TV, ρ = 0.5 | 0.099 | **0.026** |

**Figure C7. Left: graph error when a shape is read as exact or as slightly noisy. Right: validity before and after one extra network call (exploratory).** <span class="preread">Pre-read</span> Values from the C report §7.4 and §7.5.

![C reading generated geometry with an effective noise level, and one extra denoising call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_interface_fixes.png)

- **The fix costs some validity.** The graph error falls four times, at a cost of 3.3 points of validity, because the readout now accepts slightly imperfect edges.
- **Re-noising and refining finished samples makes them worse** (parallel validity 0.974 → 0.957–0.975).
- <span class="preread">Pre-read</span> **One extra call that treats a finished sample as slightly noisy** (t = 0.05, no noise added) raises validity, as the table shows. It keeps the graph fixed, so it fixes consistency, not the graph distribution, and it slightly lowers spread (CDR 0.985 against 0.999). Its reading was not written in advance, so it is exploratory.

| Validity, N = 64 | Parallel | Graph first | Shape first | top6 | top6, rarer "far-hub" mode |
| --- | ---: | ---: | ---: | ---: | ---: |
| As generated | 0.976 | 0.977 | 0.962 | 0.849 | 0.49 |
| After one call at t = 0.05 | 0.987 | 0.987 | 0.993 | 0.976 | 0.93 |
- **A possible reading:** the network corrects errors up to the noise level it is told. At the last step its input carries larger errors than that, so it under-corrects. Another reading, that the call acts as a learned projection onto valid shapes, is not ruled out.
- **Can the level be predicted instead of tuned?** Yes, partly: see Option 2 A1 (§11).

### 5.6 What the extra controls showed

- **Edge-loss weight (C-E2; B's suspected trade-off).** A larger edge weight lowers validity and geometric precision without sharpening the graph, so the sharpness side of B's suspected trade-off does not reproduce. Spread falls only weakly, for 2 of 5 graphs. Weights 0.1–0.3 are best of those tried (the default 1 is not). Inconclusive.

| N = 64, raw weights | weight 0.1 | 0.3 | 1 | 3 |
| --- | ---: | ---: | ---: | ---: |
| Validity, parallel | 0.984 | 0.984 | 0.974 | 0.949 |
| Validity, top6 | 0.892 | 0.913 | 0.849 | 0.697 |
| Struct TV, shape first | 0.136 | 0.151 | 0.209 | 0.238 |
| 5-cycle edges within 0.005 of length 1 (data: 0.73) | 0.49–0.52 | 0.38–0.46 | 0.28–0.36 | 0.22–0.25 |

- **Training support (C-E3).** Trained only on equal noise times, the samplers that need other conditions break: shape-first validity falls from 0.962 to 0.003, graph-first struct TV rises from 0.017 to 0.065, and the path's bond-angle W1 from 0.026 to 0.137. With the full mixture, the parallel sampler loses about one point of validity (0.974 against 0.982) and about 0.008 of struct TV (3–3.5 standard errors; "not confirmed" by the floor rule written in advance); its geometry and spread are unaffected.
- **Dependence (C-E4, ρ = 0.5 and 0).** At ρ = 0 the network invents no dependence (validity 0.034–0.035, data 0.031). At ρ = 0.5 it loses part of the mix of matched and unrelated rows: validity 0.458–0.476 against 0.515 in the data, while both oracles keep it (0.509–0.525). The shortfall is largest for graphs with cycles (top6 0.31 against about 0.44 for the sampling oracle). Given clean shapes at ρ = 0.5, the graph readout needs many steps (validity 0.30 at N = 1, 0.51 at N = 64, data 0.52), because the posterior then spreads over many related graphs.
- **Rare collapse (C-E5).** Learned chord collapse is at most 6 × 10⁻⁵ from N = 32 in Tasks 1 and 2 (at most 4.3 × 10⁻⁴ at N = 16, in top6). So the planned control with a rotation-equivariant network was not triggered (under a rule fixed after one seed's data).

### 5.7 What it means

- **The average step is the main source of lost spread** in B and C, now including shapes with several modes, and it dominates at low budgets. With raw weights the trained model adds little to it.
- **The trained model's own errors are small geometric inaccuracies near hard limits,** mostly from its precision at very low noise.
- **Treating generated values as exact can turn small errors into large ones.** Telling the network an effective noise level is a cheap fix that removes most of the damage, at some cost in validity.
- **The best sampler depends on the budget.** Parallel is best at low cost. Deciding the graph first is best at high cost, because it never reads edges off its own imprecise shape.
- **Cautions:** C's precision fingerprint comes from how its data were generated, and the noise-level fixes are rules of thumb, not models of the error. Full results are in the [C report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md).

---

## 6. What the literature review changed (22 November)

Two deep literature reviews placed A–C against prior work (Claude, Neon). They agree on the main points.

| Our finding | What the literature says | What stays open |
| --- | --- | --- |
| The average step loses spread at few steps (A, B, C) | **Known theory.** The optimal reverse covariance (Analytic-DPM, 2022) predicts it, with the numbers in §2.3 | few-step steps that stay valid when the posterior has several modes or a symmetry, over coupled label–number states |
| Independent label and number draws break the pairing (A); column scores hide row errors (B) | **Known** for purely discrete diffusion and in table-data evaluation | a bound for coupled Gaussian × masked steps |
| EMA without warm-up shrinks spread (A, B) | **A known pitfall** (EDM2). In B it inflated the continuous error 2–6 times at β ≤ 0.5 and created two false findings (the learned shrinkage and the standardising effect) | — |
| Treating a generated value as exact magnifies small errors (C) | **Known within one data type:** noise augmentation of the conditioning in cascaded image diffusion, shifted timesteps, Diffusion Forcing | the cross-modal version; a rule for the level; how it depends on decision sharpness; calibration of generated decisions |
| Parallel best at low cost, graph-first at high cost (C) | **Not found** | a theory of which data type to generate first |
| Exact-oracle tests for mixed data | **Not found;** precedents exist only for purely discrete or purely continuous models | — |

**One idea, two mechanisms.** "A single best guess is used where uncertainty should be passed on" holds only if two cases are kept apart:
- **The average step** uses the mean where the posterior is genuinely broad. This happens even with a perfect network.
- **Exact conditioning** treats a generated value as if it came from the data. If it did, this would be correct. So this failure needs the generated value to be off the data distribution.

The two meet when an average-step history is the off-distribution input. D tested that link.

**What it meant for D.** Neither review found prior work on calibration of decisions against exact probabilities, on blending of futures against exact likelihoods, or on joint versus step-by-step generation at matched cost. So D was designed to test these.

---

## 7. Dataset D: trajectories with yes/no events (closed after its oracle phase)

### 7.1 What we asked

Does mixed generation keep **decision probabilities, decision-dependent motion, and uncertainty over a sequence**? It follows from C: does treating a generated history as exact cause wrong decisions and errors that build up over time?

### 7.2 How it works

Each row is a short pick-and-place story in 2D:
- a gripper moves towards an object, and a grasp succeeds or fails with a probability that depends on how close it got;
- after a success the arm holds the object (heavier, mass 1.6) and carries it to a deposit point;
- after a failure it recoils and tries again;
- a successful place releases the object and sends the arm back.

Motion blocks of 16 steps alternate with yes/no events. Given the events, the motion is exactly Gaussian (a damped spring towards a target, with Gaussian force noise). Each event follows a known probit of the gripper's progress, $P(\text{success}) = \Phi\big((\text{progress} - \text{threshold})/\tau\big)$, where τ sets how sharp the decision is. So every probability is known exactly, and every example stores the true probability of each event.

**Figure D1. Eight examples** (two events, three motion blocks). Circles are successes, crosses failures; dashed lines are the reach thresholds; titles give the outcomes and their true probabilities. Source: D data report, Figure D2 (file fig47).

![Eight Dataset D examples](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig47_dataset_d_gallery.png)

- **Events are genuinely uncertain:** about 55–65% are close calls (probability between 0.1 and 0.9).
- **Events shape the motion clearly:** after a failure the arm recoils and retries; after a success it heads to the deposit. A model that blends the two futures would be easy to spot.
- **Long sequences are stable,** so any error that grows over time belongs to the model.

**Figure D2. The motion after the first event, by outcome.** Thin lines are examples; thick lines the exact mean paths; the dotted line is their average, which an average step would aim for. Left to right: the real task, a version where only mass and recoil depend on the event, and a control where nothing does. Source: D data report, Figure D5 (file fig42).

![D branches after the first event](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig42_dataset_d_feedback_branches.png)

**What was run.** No network was trained. The oracles (rungs B0, B1, B2, B2c, a deliberately wrong B2c-f, and the exact sampler B3, with an exact probit tilt) were run through four samplers (joint, block by block, a causal "pyramid", decisions first) and ten ways of feeding the generated history back ("context arms"). The trust gate passed: the exact sampler matches the data through every sampler and step count (3.0% of 1,512 tests above the floor's 95th percentile, limit 10%; largest 3-seed deviation 1.08 times that percentile, below a calibrated limit of 1.30). A calibrated pass rule replaced one that would have failed perfect samples 96% of the time. About 21 cluster CPU-hours.

> End of part 3 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-4-of-8.md
