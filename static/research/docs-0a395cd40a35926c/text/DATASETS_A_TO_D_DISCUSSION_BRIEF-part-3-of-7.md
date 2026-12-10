> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 3 of 7. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-2-of-7.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-4-of-7.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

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

### 7.3 What we found

1. **The average step bunches the motion, exactly as derived.** The spread of the decision-relevant position keeps 0.384 / 0.567 / 0.724 / 0.823 of the truth at N = 4 / 8 / 16 / 32, against the closed form's 0.384 / 0.567 / 0.718 / 0.834 (within 0.011). At 4–16 steps, 92–98% of rows are more typical than the data's top 0.1% (mean log-density 204–213 against 167.3).
2. **Getting the branch weights right does not help; getting the spread right does.** The step that knows the exact branch weights but not the spread inside each branch (B2) is as bunched as the plain average. Adding the spread (B2c) matches the exact sampler at τ ≥ 0.25.
3. **Blending the two futures was not the main failure** (hypothesis H1 fails). The average step has *fewer* impossible rows than the data (0–0.0002 against 0.001). Extra impossible rows appear only at 1–2 steps in the joint and causal samplers (core joint N = 2: 0.0046; sharpest setting, joint N = 1: 0.52), and in the deliberately wrong rungs B1 and B2c-f at N ≤ 4. Success and failure lead to futures that are too similar and settle too early for averaging to show at realistic budgets.
4. **Bunched motion makes the decisions that read it over-confident, close to the predicted amount.** Calibration error above the floor at N = 4: 0.047 at τ = 0.05 (predicted 0.063) and 0.040 at τ = 0.1 (predicted 0.055). The order τ = 0.05 > 0.1 > 0.25 holds at N = 4, 8 and 16.
5. **Telling the decision step its input is noisy trades one error for another.** Reporting the generated block as noisy lowers the calibration error across the dataset (core N = 4: 0.033 → 0.020–0.024) and raises the per-row inconsistency between each decision and its own motion (0.014 → 0.032–0.041). With an exact history, no noise level helps, and every level of 0.05 or more raises the per-row error at τ ≤ 0.1. At N = 4 the best level was the top of the grid (0.2), so the optimum lies above it.
6. **Causal decisions barely react to the noise level** (0.0620 → 0.0612 over levels 0 → 0.2, against 0.0329 → 0.0234 block by block). The derivation covers block-by-block sampling only; the explanation for the pyramid is unconfirmed.
7. **At matched calls, joint generation gives the lowest calibration error** at every budget up to 32 in all settings. Deciding all events first with fewer steps than events breaks the sequence distribution (with H = 4 events and N = 2 steps: sequence TV 0.18 against a floor of 0.027).

**Predictions written in advance:** held: the variance law, the size and order of the miscalibration, the placement of the effect in the core setting, the over-concentration, B2c ≈ B3 at τ ≥ 0.25, the per-event readout, the decisions-first behaviour, no drift at H = 8; failed: H1 (blending), one context arm, B2c-f beyond N = 4, the τ ordering of blending, and the claim that block-by-block or decisions-first wins at high budgets; held partly: the context-noise derivation (block by block yes, causal no) and the level-matching part of the variance law (only where the effect is resolvable, N ≤ 8).

### 7.4 What it means, and why D was closed

- In sequences too, the average step's missing spread is the dominant error. It reaches the discrete tokens as miscalibration of a predictable size. Only a step with the right spread fixes both calibration and per-row consistency, the same lesson as A–C.
- **D could not test coupling.** Its decisions are outcomes of the motion; the motion never depends on a later decision; and the two futures are alike.
- **What we actually care about is choices:** several actions (reach, push, grasp, pull, place), each with continuous amounts, where the choice depends on the motion and the motion prepares for actions that come later. D's binary outcomes could not provide that. So D was closed on 23 November and replaced by Dataset E, which adds very different futures for different actions and motion that anticipates the next action, while keeping the law exactly solvable.

---

## 8. Dataset E: robot-arm plans with amounts and anticipating motion

### 8.1 What we asked

1. Does a few-step hybrid sampler keep the **fine motion noise** of robot-like episodes, or smooth it away?
2. Does the **order** of generating actions and motion matter, in particular when the motion prepares for an action that comes later?
3. Does a network trained the usual way behave like the exact average step, and do the standard **variance fixes** help?
4. Does it matter whether the data are generated forward in time (decide, then move) or jointly (plan and motion shape each other)?

> End of part 3 of 7. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-4-of-7.md
