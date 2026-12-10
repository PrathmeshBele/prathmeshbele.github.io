> Plain text version of "Hybrid Diffusion Research Discussion", part 3 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-2-of-4.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-4-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204.html)

### What the exact oracles showed

D was closed after its oracle phase (23 November 2026). No model was trained. The infrastructure check passed: the perfect sampler, run through every sampler and step count, matches the data. A calibrated pass rule replaced one that would have failed perfect samples 96% of the time. Numbers come from `docs/DATASET_D_MILESTONE_REPORT.md`.

- **The average step bunches the motion, exactly as derived.** The spread of the decision-relevant position is 38% of the truth at 4 steps and 82% at 32, matching the formula to within 0.011. At 4–16 steps, 92–98% of rows are more typical than the data's top 0.1%.
- **Getting the branch weights right does not help; getting the spread right does.** The step that knows the exact branch weights but not the spread inside each branch is as bunched as the plain average. Adding the spread recovers the data.
- **Bunched motion makes the decisions that read it too confident.** The calibration error has the predicted size: 0.047 measured against 0.063 predicted at the sharpest setting. It also has the predicted ordering over decision sharpness.
- **Telling the decision step that its input is noisy trades one error for another.** Calibration across the dataset improves (0.033 to 0.020–0.024 at 4 steps), and agreement between each decision and its own motion gets worse (0.014 to 0.032–0.041).
- **Blending the two futures was not the main failure.** It appeared only at 1–2 steps. Success and failure lead to futures that are too similar and settle too early for averaging to show at realistic budgets.

### What we infer

In sequences too, the average step's missing spread is the dominant error. It passes into the discrete tokens as miscalibration of a predictable size. Only a step with the correct spread fixes both calibration and consistency, the same lesson as A–C. D could not test coupling: its decisions are outcomes of the motion, the motion never depends on a later decision, and the two futures are alike.

### Why D was closed and what came next

The question we care about is about *choices*: several actions (reach, push, grasp, pull, place), each with continuous amounts (force, distance, location). The action choice depends on the motion, and the motion prepares for actions that come later. D's binary outcomes could not provide that, so D was replaced by Dataset E (below), which adds very different futures for different actions and motion that anticipates the next action, while keeping the law exactly solvable.

## Dataset E

### What we are checking

E asks whether a few-step hybrid sampler keeps the **fine motion noise** of robot-like trajectories, and whether the **order** in which actions and motion are generated matters when the motion anticipates the next action. It also asks whether a network trained the usual way behaves like the exact average step, and whether standard variance fixes help.

### The experiment and how it works

Each row is a short **robot-arm episode on a table**: a scene, an 8-step approach, then four actions (REACH, PUSH, PULL, GRASP, PLACE; a grammar allows 142 plans), each with two continuous amounts and 16 motion steps of the gripper and the object. That is 372 numbers and 4 action tokens. The last 6 steps of every segment move the arm to the **next** action's starting pose, so the motion carries the next action before its token.

**Figure E1. One episode.** Left: the gripper path (light to dark over time), the object (dashed) and the goal (yellow). Right: the gripper opening and relative position over 72 steps; blue shading marks the transitions, where the arm prepares for the next action. Source: E figure 50.

![One Dataset E episode](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig50_episode_J-core_PUSH-PULL-GRASP-PLACE.png)

- **Every probability is exact.** Given the plan, every continuous quantity is Gaussian, and each choice is a probit of the state. Law F decides and then moves; law J also lets the choice lean towards what the arm is already prepared for (sampled exactly by rejection).
- **Fine motion noise is tiny.** The object moves by 0.005 per step when untouched, against positions of order 1. This small, real randomness is what the results are about.
- **Settings:** J-core (main), F-core, and two controls: J-no-anticipation (transitions go to a neutral pose) and open-loop (actions ignore the state).
- **Five sampler orders,** compared at matched network calls: joint, plan_seq (actions first, one per call), plan_first, block_seg (each segment's transition is finished **before** the next action) and block_dec (each transition is drawn **after** its action).
- **Exact oracles:** B0 is the exact average step (what a squared-error network learns); B1 draws from one Gaussian with the exact posterior mean and covariance; B2c draws a plan and then from that plan's Gaussian; B3 is an exact sampler. Six networks were trained (three seeds in J-core), and six more for the repeat with uniform action noise.

### Result 1: The average step throws away the fine motion noise

At up to 84 network calls per row, no B0 cell with a resolved plan keeps more than **0.452** of the law's step-to-step variance, and the block orders keep at most 0.18. In cells with under 5% grammar violations every row is too smooth to be real (99–190 nats above the law). B2c restores it in all 40 of its cells (0.996–1.005). Trained networks reproduce B0 wherever they are accurate (at most 0.48 kept). With one or two calls per block their own error replaces the missing noise, but as wrong motion: up to 51% of rows impossible.

**Figure E2. How much motion noise each step keeps, J-core** (log scales; law = 1). Blue: exact average step; green: exact Gaussian draws; orange: trained network; pink and yellow: variance fixes. Source: E figure 74.

![E motion noise against calls](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig74_motion_noise.png)

### Result 2: Finishing the preparation before the decision collapses the plan

In block_seg with one step per block, the average step puts **95%** of J-core rows on one plan (plan TV 0.94). Even exact B1 makes **52–70%** of rows impossible at one step per block, because one Gaussian bridges the next-action modes. Drawing the action first (block_dec, plan_seq) or about 8 steps per block avoids it, and the control without anticipation is clean (0.1% impossible rows). Trained networks show the full effect at one step per block and 39–77% of it at two.

**Figure E3. Plan shares in J-core with one step per block.** The average step collapses onto one plan; B1 spreads rows onto the wrong plans; B2c matches the law. Source: E figure 77.

![E plan collapse](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig77_plan_collapse.png)

### Result 3: Per-coordinate variance fixes have the wrong shape

Diagonal and scalar variance fixes, modelled on published methods at their exact-mean optimum, over-disperse the motion steps **8.9–339 times** and make every row impossible, while the diagonal fix's decision calibration looks fine (within law noise). Positions add up the steps, so independent noise per coordinate is huge next to the 0.005-sized increments. Covariances in the plan's own basis, or local in time, give 1.00–1.04: the missing structure is local in time and plan-dependent (a diagnosis, not a method).

### What the additional checks tell us

- **Sampler configuration.** E's samplers are stochastic on an even grid, the worst configuration tested in closed form. A second-order sampler on a grid packed near the clean end keeps 94–99% of the motion noise at about 31 calls; at about 16 calls no configuration tested keeps more than about two thirds. The order and covariance-shape results do not depend on this.
- **Masking against uniform action noise.** E was repeated in full (oracle grid, six new networks) with actions replaced at random instead of masked: 0 differences in 1,118 oracle comparisons where the law is the same. They differ mainly when actions are revealed gradually with few steps; in plan_first a small difference remains at moderate step counts, whose sign depends on the setting (about 1 point in uniform noise's favour in two settings, 2–3 points against it in the other two).
- **Laws F and J.** Sampler consistency did not depend on the law, although many individual values differ between F-core and J-core.

### What we infer

The average step's missing spread transfers to trajectories, now as missing *fine* motion noise that marginal and decision-only metrics do not see. E also shows the coupling failure D could not: continuous tokens that anticipate a discrete choice must not be finished before that choice at coarse budgets. The literature review for E found the mechanism itself to be prior art; a within-mode measurement against held-out data, and calibration of decisions that read generated continuous data, were not found in a budget-stopped search. A problem statement for the next phase (measure on real robot data, then the downstream cost, and only then a method) awaits confirmation ([problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)).

## Decisions for discussion

1. **Confirm the problem statement for the next phase** ([v2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)), framed beyond robotics with robotics as the primary testbed: measure within-mode fine-variability loss at about 16 calls or fewer on real data, then its cost for the decisions that read it, and only then a method.
2. **Approve Phase 3.0,** which needs no training: a spectral precheck on candidate real datasets, a Robomimic replay audit and a second-domain feasibility audit.
3. **Confirm the real dataset and baselines** proposed in the problem statement (Robomimic Square and Can; HDP, Diffusion Policy, a same-weights ODE gate, a flow-matching policy, Consistency Policy, a coordinate-variance probe and a causal autoregressive policy), or change them.
4. **Potential next problems** to choose from: a real-data measurement and its downstream cost (above); a structured reverse step, local in time and mode-dependent, only if both hold; a rule for the effective noise level when one data type conditions on the other's generated values (C); a theory of which data type to generate first against budget and anticipation (B, C, E); and packaging the A–E exact oracles as a benchmark for mixed data, for which no precedent was found.
5. **Keep the process:** predictions written down before data, floors for every metric, one-sided tests for each predicted failure direction and two-sided targets where both directions are errors, tuning only on held-out data, all compute on the cluster.

## Appendix A: Additional evidence for Dataset A

### Full exact-oracle step sweep

Each cell is **agreement (%) / joint TV**. The oracle evaluations use 4,000 generated samples and a 10,000-row reference. Values are reported point estimates without a repeated-run uncertainty band; tiny differences among near-perfect oracles should not be ranked. Source: A milestone report, Phase 2.

| N | Exact joint | Exact factorized | Exact sequential |
| ---: | ---: | ---: | ---: |
| 1 | 99.95 / 0.002 | 50.15 / 0.498 | 99.98 / 0.007 |
| 2 | 99.98 / 0.002 | 95.10 / 0.049 | 100.00 / 0.009 |
| 4 | 100.00 / 0.007 | 99.10 / 0.009 | 100.00 / 0.015 |
| 8 | 100.00 / 0.009 | 99.85 / 0.007 | 100.00 / 0.008 |
| 16 | 100.00 / 0.012 | 100.00 / 0.022 | 100.00 / 0.012 |
| 32 | 99.98 / 0.015 | 100.00 / 0.008 | 100.00 / 0.015 |
| 64 | 100.00 / 0.012 | 100.00 / 0.011 | 100.00 / 0.009 |

At N=1, sliced W1 is 0.022 / 0.050 / 0.032 for joint / factorized / sequential oracles, respectively. Together with Table A1, this shows small continuous-marginal discrepancy despite the factorized oracle’s failed pairing.

### Raw and EMA weight comparison

Raw values average 12 runs; EMA values average one sampling seed for each of the three trained models. This is a weight diagnostic, not an equal-repeat uncertainty comparison. Source: A corrected Phase 4 re-evaluation.

| Weights | N | Agreement (%) | Joint TV | Coordinate W1 | Sliced W1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw | 16 | 99.96 | 0.0143 | 0.0854 | 0.0789 |
| EMA | 16 | 99.90 | 0.0205 | 0.4108 | 0.3926 |
| Raw | 64 | 99.99 | 0.0140 | 0.0591 | 0.0547 |
| EMA | 64 | 99.98 | 0.0253 | 0.5933 | 0.5527 |

**Figure A4. Reverse trajectories at N=16.** All three rows end in recognizable category-paired clusters. This figure illustrates multi-step recovery, not the N=1 failures shown in Figure A3. It is an archived illustrative run. Source: A Figure 8.

![A exact joint factorized and learned reverse dynamics at N16](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig8_three_way_reverse_dynamics.png)

## Appendix B: Full Dataset B result grid

All tables use **NFE=64**: parallel N=64, cascade and interleaved N=32. Raw weights, EMA in brackets. Each cell uses one trained model and three evaluation repeats. References come from the 5,000-row reference sets (a 20,000-row diagnostic gives 27.22% and 13.53% for the whole-vector references). Source: B report §6. The original EMA tables at NFE=32 are in the archived B report.

### Mean-column agreement

| β | ρ | Reference | Parallel N=64 | Cascade N=32 | Interleaved N=32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 25.24 | 24.90 (24.88) | 24.98 (25.01) | 25.15 (25.00) |
| 0 | 0.5 | 54.84 | 53.72 (54.59) | 56.94 (58.45) | 55.81 (56.43) |
| 0 | 1 | 84.92 | 85.36 (84.33) | 87.13 (87.39) | 86.23 (85.40) |
| 0.5 | 0 | 25.24 | 24.93 (24.91) | 24.92 (25.01) | 25.17 (24.98) |
| 0.5 | 0.5 | 54.84 | 51.00 (53.26) | 53.78 (56.41) | 52.14 (53.97) |
| 0.5 | 1 | 84.92 | 79.75 (81.19) | 81.10 (83.14) | 80.18 (81.08) |
| 1 | 0 | 25.24 | 25.01 (24.86) | 24.99 (24.78) | 25.00 (25.08) |
| 1 | 0.5 | 54.84 | 37.90 (35.87) | 38.89 (41.13) | 38.49 (36.21) |
| 1 | 1 | 84.92 | 55.58 (58.30) | 56.85 (60.81) | 56.55 (58.17) |

### Whole-vector agreement

| β | ρ | Reference | Parallel N=64 | Cascade N=32 | Interleaved N=32 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5 | 12.80 | 12.61 (11.19) | 14.91 (15.98) | 14.07 (12.47) |
| 0 | 1 | 26.02 | 27.19 (24.95) | 32.68 (33.76) | 30.60 (28.08) |
| 0.5 | 0.5 | 12.80 | 6.26 (6.57) | 7.02 (8.12) | 6.53 (6.33) |
| 0.5 | 1 | 26.02 | 15.73 (18.20) | 18.13 (22.17) | 16.61 (17.95) |
| 1 | 0.5 | 12.80 | 0.17 (0.05) | 0.13 (0.12) | 0.16 (0.03) |
| 1 | 1 | 26.02 | 0.95 (1.40) | 1.21 (2.11) | 0.91 (1.25) |

### Continuous fidelity: sliced W1 over its floor, and VR

Floors are 0.03282 at β=0, 0.03743 at β=0.5 and 0.08622 at β=1: descriptive baselines, not calibrated z-scores. At β=1 VR is inflated by wrong labels, which mix clusters inside each label's group.

| β | ρ | W1/floor: P | C | I | VR: P | C | I |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1.8 (9.5) | 2.2 (8.7) | 2.2 (8.8) | 0.94 (0.49) | 0.88 (0.52) | 0.88 (0.53) |
| 0 | 0.5 | 1.6 (10.1) | 2.0 (8.9) | 2.1 (9.2) | 0.94 (0.46) | 0.88 (0.48) | 0.88 (0.49) |
| 0 | 1 | 1.6 (8.3) | 1.8 (6.9) | 2.0 (7.5) | 0.93 (0.52) | 0.86 (0.54) | 0.87 (0.55) |
| 0.5 | 0 | 2.3 (10.0) | 3.3 (9.6) | 3.3 (9.6) | 0.91 (0.50) | 0.84 (0.52) | 0.84 (0.52) |
| 0.5 | 0.5 | 2.3 (9.8) | 3.1 (9.2) | 3.2 (9.4) | 0.91 (0.51) | 0.82 (0.52) | 0.83 (0.52) |
| 0.5 | 1 | 2.3 (9.5) | 2.4 (7.9) | 2.9 (8.8) | 0.89 (0.50) | 0.84 (0.54) | 0.83 (0.53) |
| 1 | 0 | 4.2 (4.0) | 6.4 (6.4) | 6.3 (6.4) | 0.81 (0.65) | 0.68 (0.57) | 0.69 (0.57) |
| 1 | 0.5 | 4.2 (6.4) | 6.1 (7.6) | 6.3 (8.3) | 0.80 (0.56) | 0.67 (0.48) | 0.67 (0.48) |
| 1 | 1 | 4.3 (7.1) | 4.7 (6.0) | 6.2 (8.5) | 0.80 (0.53) | 0.72 (0.54) | 0.68 (0.47) |

With raw weights, parallel has the lowest W1 and the highest VR in all 18 (setting, NFE) comparisons at NFE 32 and 64, and the cascade has the highest agreement in every dependent setting. Under the old synchronous protocol (EMA), parallel N=64 whole-vector agreement at β=1, ρ=1 was 1.13%, so the β=1 failure predates the asymmetric training change.

### The clean-marginal control

At β=0.5, ρ=1, sampling the exact clean conditional yields 85.02% agreement and W1 0.0415. Independently drawing exact terminal modality marginals yields 24.97% agreement and W1 0.0420. This directly demonstrates dependence loss with a good continuous marginal in B. It is a clean-terminal control, not an exact noisy-time oracle for β>0. Source: B report §4.

## Appendix C: Diagnostic extensions for Dataset B

### Directional factorization

β=0.5, ρ=1; **EMA weights** (not re-scored); three evaluation seeds × 5,000 rows. This extension uses its own 5,000-row reference: **85.03% mean-column agreement and 26.58% whole-vector agreement**. Its values should not be substituted into the primary-grid rows. Source: B report §7.1 (the full table with ± values is in the archived technical B report, §11.1).

| NFE | Sampler | Nominal N | Agreement | Whole-vector agreement | Sliced W1 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | Parallel joint | 16 | 79.73 ± 0.09% | 15.69 ± 0.62% | 0.3499 ± 0.0006 |
| 16 | Discrete-first, C → X | 8 | 86.75 ± 0.13% | 31.31 ± 0.61% | 0.2984 ± 0.0021 |
| 16 | Interleaved | 8 | 82.87 ± 0.07% | 21.96 ± 0.27% | 0.3800 ± 0.0002 |
| 16 | Continuous-first, learned X → C | 8 | 68.58 ± 0.16% | 4.70 ± 0.23% | 0.4374 ± 0.0040 |
| 16 | Continuous-first, exact p(C given X) | 16 | 77.23 ± 0.06% | 12.01 ± 0.28% | 0.3699 ± 0.0029 |
| 32 | Parallel joint | 32 | 80.55 ± 0.12% | 17.34 ± 0.64% | 0.3393 ± 0.0038 |
| 32 | Discrete-first, C → X | 16 | 84.36 ± 0.10% | 25.22 ± 0.17% | 0.2813 ± 0.0024 |
| 32 | Interleaved | 16 | 81.50 ± 0.21% | 18.74 ± 0.35% | 0.3360 ± 0.0033 |
| 32 | Continuous-first, learned X → C | 16 | 69.72 ± 0.19% | 5.57 ± 0.30% | 0.3699 ± 0.0029 |
| 32 | Continuous-first, exact p(C given X) | 32 | 77.19 ± 0.22% | 12.25 ± 0.72% | 0.3526 ± 0.0025 |

The two continuous-first rows at the same N share identical W1 values by construction: the exact p(C given X) control reuses the coordinates X generated by the learned continuous-first run and changes only how the categories are drawn. For the exact p(C given X) control, the continuous sampler costs N network calls and the final category draw is analytic. NFE excludes that analytic computation. Continuous-first learned generation uses two N-step stages. Its training support differs from the discrete-first cascade, so this is not an isolated ordering test.

**Figure B5. Directional diagnostics across nominal step budgets.** The horizontal axis is N, not matched NFE. Use the table for compute-matched comparisons; the figure additionally shows correlation and covariance discrepancy. Source: B Figure 29.

![B directional factorization agreement and continuous diagnostics](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig29_dataset_b_directional_factorizations.png)

### Density-weighted conditional candidate selection

β=0.5, ρ=1; **EMA weights** (not re-scored); one evaluation seed, so the values are point estimates. Reference agreement is **85.03% / 26.58%** for mean-column / whole-vector agreement. An independent clean control scores 84.92% / 26.02% with W1 0.0374; those are control-sample estimates, not a replacement reference. Source: B report §7.2 (correlation and covariance columns: archived technical B report, §11.2).

| Candidate count M | Agreement | Whole-vector agreement | Sliced W1 | Correlation Frobenius error | Covariance log-det gap |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 84.43% | 24.62% | 0.2820 | 0.945 | 18.60 |
| 2 | 86.42% | 30.30% | 0.3197 | 1.153 | 21.82 |
| 4 | 88.23% | 35.18% | 0.3385 | 1.267 | 23.66 |
| 8 | 89.42% | 39.26% | 0.3624 | 1.495 | 25.52 |

**Figure B6. More candidates sharpen agreement while worsening W1 and increasing cost.** The implementation uses 16M network evaluations per row (16 steps for each of M candidates), so M is not a matched-compute comparison. Effective sample size rises much more slowly than the candidate count. Reported times are specific to the recorded execution. Source: B Figure 30.

![B candidate selection agreement discrepancy effective sample size and runtime](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig30_dataset_b_candidate_resampling.png)

### Standardized-coordinate retraining

ρ=1 in both targets; each unstandardized/standardized cell has one training seed, final step 35,000 EMA, and three evaluation seeds. VR lists the individual repeat values unless marked pooled; the other metrics average repeats. The unstandardized β=0 cascade N=64 W1 was not supplied in the archived report table. Source: B report §7.3 (per-seed values: archived technical B report, §12).

| Cell / sampler | N | Unstandardized VR by evaluation seed | Standardized VR by evaluation seed |
| --- | ---: | --- | --- |
| β0 cascade | 16 | 0.538 / 0.549 / 0.540 | 0.486 / 0.494 / 0.492 |
| β0 cascade | 32 | 0.545 / 0.545 / 0.543 | **0.467 / 0.475 / 0.470** |
| β0 cascade | 64 | 0.509 / 0.507 / 0.514 | 0.426 / 0.429 / 0.427 |
| β0 parallel | 32 | 0.551 / 0.556 / 0.543 | 0.487 / 0.492 / 0.477 |
| β0 parallel | 64 | 0.514 / 0.513 / 0.518 | 0.436 / 0.436 / 0.439 |
| β0.5 cascade | 16 | 0.540 / 0.550 / 0.533 | 0.534 / 0.535 / 0.529 |
| β0.5 cascade | 32 | 0.547 / 0.542 / 0.541 | 0.525 / 0.525 / 0.533 |
| β0.5 parallel | 32 | 0.528 (pooled) | 0.524 / 0.538 / 0.521 |

| Cell / sampler | N | Agreement unstd. → std (%) | Whole-vector unstd. → std (%) | W1 unstd. → std |
| --- | ---: | ---: | ---: | ---: |
| β0 cascade | 16 | 88.58 → 89.94 | 37.32 → 42.11 | 0.2084 → 0.2357 |
| β0 cascade | 32 | 87.39 → 88.94 | 33.76 → 38.88 | 0.2264 → 0.2688 |
| β0 cascade | 64 | 86.4 → 88.02 | 30.9 → 36.05 | — → 0.3157 |
| β0 parallel | 32 | 84.43 → 85.92 | 25.57 → 29.37 | 0.2481 → 0.2873 |
| β0 parallel | 64 | 84.33 → 85.86 | 24.95 → 28.90 | 0.2730 → 0.3276 |
| β0.5 cascade | 16 | 84.19 → 85.91 | 24.65 → 29.05 | 0.2833 → 0.2840 |
| β0.5 cascade | 32 | 83.14 → 84.67 | 22.17 → 25.88 | 0.2939 → 0.3063 |
| β0.5 parallel | 32 | 80.31 → 82.33 | 16.85 → 20.55 | 0.3390 → 0.3320 |

The β=0 cascade N=32 standardized VR fails the pre-registered ≥0.80 success criterion and lies below the 0.60 failure threshold. Because feature rescaling changes the effective loss balance, the result does not isolate scale from loss weighting.

**Re-scored with raw weights (29 November).** β=0 cascade, raw weights with EMA in brackets; mean of 3 evaluation seeds. The failure above was an EMA effect.

| Cascade N | Unstandardized VR | Standardized VR | Unstandardized agreement (%) | Standardized agreement (%) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.761 (0.542) | 0.750 (0.491) | 88.56 (88.58) | 88.92 (89.94) |
| 32 | 0.861 (0.545) | 0.849 (0.471) | 87.13 (87.39) | 87.46 (88.94) |
| 64 | 0.922 (0.510) | 0.913 (0.427) | 86.34 (86.44) | 86.40 (88.02) |

### Synchronous versus asymmetric training

Parallel N=64, matched target and training seed 42; **EMA weights** (the synchronous models were not re-scored). Source: B report §6 (ratios; the W1 values are in the archived technical B report, §6). This comparison bundles training-support, RNG, and validation changes.

| β / ρ | Synchronous W1 | Asymmetric W1 | Asymmetric / synchronous |
| --- | ---: | ---: | ---: |
| 0 / 1 | 0.2460 | 0.2730 | 1.11 |
| 0.5 / 0 | 0.3991 | 0.3756 | 0.94 |
| 0.5 / 0.5 | 0.3182 | 0.3676 | 1.16 |
| 0.5 / 1 | 0.2998 | 0.3557 | 1.19 |
| 1 / 1 | 0.3566 | 0.6088 | 1.71 |

### Continuous correlations and reverse trajectories

**Figure B7. A single-condition correlation diagnostic (EMA weights).** Reference and generated 32×32 correlations at β=0.5, ρ=1; parallel N=16, evaluation seed 11001, final step-35,000 asymmetric checkpoint. This is not a seed or sampler average. Source: central asymmetric run, Figure 15.

![B continuous correlation matrices and absolute differences](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig15_dataset_b_correlation_comparison.png)

**Figure B8. Reverse trajectories in a two-coordinate projection (EMA weights).** Central target; parallel and discrete-first cascade, both at N=16. This means NFE=16 for parallel and 32 for cascade, so the figure is not compute matched. The cascade’s coordinates are generated after its categories have been sampled. A two-dimensional projection cannot establish full 32-dimensional fidelity. Source: B Figure 18.

![B projected reverse trajectories](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig18_dataset_b_reverse_trajectories.png)

> End of part 3 of 4. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF_20261204-part-4-of-4.md
