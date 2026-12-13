> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 7 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-6-of-8.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-8-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

### 11.2 What we found

- The measured error is 0.0110–0.0113 against a stated noise SD of 0.0141, so the rule's level is $t_X$ ≈ **0.0124** (0.0122–0.0126 over the three training runs).

**Table O1. X-first cascade, N = 64, means ± SE over 3 runs.** <span class="preread">Pre-read</span>

| Readout | Struct TV | Validity |
| --- | ---: | ---: |
| told exact ($t_X$ = 0) | 0.209 ± 0.025 | 0.962 ± 0.007 |
| **rule ($t_X$ ≈ 0.0124)** | **0.081 ± 0.005** | **0.951 ± 0.007** |
| tuned ($t_X$ = 0.03) | 0.052 ± 0.006 | 0.929 ± 0.008 |
| mean oracle | 0.043 ± 0.004 | 1.000 |

- **With no tuning, the rule removes most of the damage:** it closes (0.209 − 0.081) / (0.209 − 0.052) = **82%** of the gap, and it costs less validity (1.1 points, against 3.3 for the tuned level).
- **But it undershoots the tuned level by 2.4 times,** and its graph error is 0.028 worse (about 5 standard errors). The network denoises well locally (its one-call error is 0.78 times the noise). The tuned level is larger because the cascade's shape carries error built up over the whole run, not only the last call's.
- **"Without tuning" still rests on one fixed choice:** the error is measured at the last step's time. The rule's level tracks about 0.78 times the measuring time (0.023 if measured at t = 0.03).
- **Predictions:** three of the rule's predictions hold (level within 0.010–0.020; graph error within 0.060–0.085; validity between the tuned and told-exact values). "Lands within a factor of 2 of the tuned level" fails, and so does the older prediction (level within 0.015–0.06 and graph error within 0.02 of the tuned level's), on both parts.
- **Next candidate (not run):** a rule based on the generated shape's own distance to the exact posterior. The rest of Option 2 was drafted with open points (the decision label for T1, whether F's exact law may serve as a third testbed for T3, and 10–20 GPU-hours for T1 on Can). The pre-read of 11 December has since folded T3 into paper 2, with A and B as its toy checks, and the noise level into paper 3; it does not include T1, T2 or their GPU time.

---

## 12. Putting it together

### 12.1 The thread through every experiment

| Failure | Where it was shown | What fixes it (with exact oracles) | Learned networks |
| --- | --- | --- | --- |
| **Independent draws break pairing** | A (50% at one step), B (whole rows) | decide one kind first, then the other given it | A recovers by 16 steps; B's cascade pairs best |
| **The average step loses spread** | B, C, D, E with exact oracles (A: the learned one-step collapse); predicted on real demos (Phase 3.0) | draw from the posterior (B3, B2c), or a correctly shaped Gaussian (B1) | follow the perfect average step closely (B, C, E), once raw weights are scored |
| **Lost spread miscalibrates decisions** | D (close to the predicted size, predicted order), E (plans drift in block_dec) | a step with the right spread | E: block_dec plans drift (plan TV 0.51–0.52) |
| **Treating generated values as exact** | C (5 times the graph error), D (calibration against consistency) | tell the network an effective noise level (tuned, or by rule: 82% of the gap) | C: the main learned failure in the X-first cascade |
| **Order × anticipation** | E (collapse, bridging), F (two ahead) | decide first; or a mixture step | E: full effect at one step per block |
| **Hidden timing in committed chunks** | F | an exact mixture draw, equivalently deciding the timing first (a truncated mixture head needs 5–8 components in F-dur, about 17 in F-both); uncommitted generation also stays near the floor; no committed single-Gaussian order works | not yet tested |
| **Wrong-shaped variance fixes** | E (9–339 times too noisy) | covariance local in time and plan-dependent | E: 9–327 times too noisy |
| **Unwarmed EMA** | A, B | score raw weights, or warm up the EMA | — |

### 12.2 What is established, and what is not

**Established (exact oracles, several datasets):**
- correct parts do not imply a correct joint distribution;
- the average step loses spread at few steps, by an amount that matches the closed form;
- the lost spread belongs mostly to the step, not the network: where it could be checked (B at β = 0, C, E with enough calls), trained networks add little to it once raw weights are scored. Networks still add their own errors: geometric precision near hard limits (C) and large errors at 1–2 calls per block (E);
- motion that anticipates a choice must not be finished before the choice, at coarse budgets;
- per-coordinate variance fixes have the wrong shape for trajectories;
- on real Robomimic demos, a perfect-network closed form predicts that deployed samplers lose most of the fine motion detail in absolute actions.

**Not established:**
- that trained robot policies actually lose this detail (GO 1), or that it costs anything (GO 2);
- that revision beats the best cheap fix anywhere (F: never at matched calls, though it did beat the decide-first orders where lengths vary);
- that a trained joint (distributional) denoiser, or a learned mixture head, would fix the hidden-timing failure at an acceptable cost;
- that real tables and robot tasks show pairing gaps worth closing, or natural mismatches that per-part detectors miss (the pre-read's test before starting);
- a theory of which data type to generate first, or of the right readout noise level;
- why strong warping breaks whole rows in B.

### 12.3 Implications

**For anyone building hybrid generators:**
1. Score the joint distribution and whole rows, not only each part or each column.
2. Compare every score with its floor at the same sample size.
3. Say which weights were scored, and warm up the EMA.
4. Build exact oracles where possible; they separate sampler, order and network errors.
5. When one data type is read off another that was generated, test an effective noise level instead of telling the network the value is exact, and check what it costs (validity in C, per-row consistency in D).
6. Do not finish continuous pieces that prepare for a discrete choice before that choice, unless the step can draw a mixture.
7. Check a variance fix on the fine detail (step increments), not only on decision scores.
8. At few calls, the time grid and the smallest noise level matter as much as the number of steps.

**For the research direction** (the three papers of the pre-read, §1.4):
- **Paper 1, generate,** rests on oracle evidence: in A independent draws break the pairing; in C the best order depends on the budget; in E motion finished before the decision it prepares for collapses the plan; in F hidden segment timing breaks every committed order. In E and F exact draws (the exact sampler, exact mixture draws) avoid these failures. Whether real tables and robot tasks show a gap worth a new trained model is the test before starting's question.
- **Paper 2, check,** rests on A and B, where each part is at or close to its floor while the pairing is at chance. Whether natural mismatches exist, and whether strong per-part detectors already match the pair score at the operating point that matters, is its kill test.
- **Paper 3, track,** uses C's noise-level result (graph error 0.209 told exact, 0.052 tuned, 0.081 by the A1 rule) as one module; the belief over time on a robot is new work.
- **The Robomimic training** (Phase 3.1) runs alongside. The perfect-network closed form predicts part of its outcome: in absolute actions the deployed loss is large but mostly a schedule-floor effect, so a narrow, floor-dominated claim would pass GO 1 under reading (B), and a "few steps lose detail" claim would not, for Diffusion Policy. A trained network's own error can move this either way, and GO 2 decides whether any of it matters.
- **The exact-oracle datasets (A–F)** serve as short checks that separate sampler errors from network errors; no new toy datasets are planned after F.

---

## 13. Decisions for discussion

### 13.1 Thesis-level questions (from the pre-read of 11 December)

1. Does one theme with three papers (generate, check, track) fit where the lab is heading, including its programme on persistent representations? Or is a narrower thesis better, such as papers 1 and 3 only?
2. Where are the boundaries with ongoing lab work on nearby topics (uncertainty and navigation, streaming policies, reward guidance, pose tracking, and the lab's skill-switching work)? Should any part be joint work?
3. Should the test before starting decide the first paper, or is there already a preference?
4. Is narrowing to tables and robots right, with molecules in reserve and driving dropped?
5. What robot access is realistic: the Franka with touch sensing for paper 3, and a small sorting task for paper 1?
6. Can the plan have GPU time: a little for tables, a few days for HDP's tasks, and about 3 weeks for the Robomimic training (item 1 below)?

### 13.2 Project decisions still open

1. **Phase 3.1 budget** (the Robomimic training of question 6): approve 80 A100 GPU-hours, about 150 CPU-hours and about 3 weeks for Can with Diffusion Policy (abs and native, 3 seeds each)?
2. **Which loss is Phase 3.1 about?** (A) the few-step loss only, with GO 1 as written (predicted to fail); or (B, recommended) the loss Diffusion Policy has at deployment, with the few-step part reported beside it (predicted to pass in abs, fail in native). (B) changes GO 1 for 3.1 and needs approval; GO 2 is unchanged.
3. **Flow Euler on a quadratic grid** carries a binding warning on Can, but 3.1 is limited to Diffusion Policy. Recommended: leave it out, record it as a limit, and revisit only if GO 2 passes.
4. **Dataset F:**
   - which trust reading of the exact-draw gate to use (recommended: family-wise);
   - whether to run the diagnostic with two calls in revision's last chunk (recommended: no; report the sensitivity instead), and the optional rerun of the control at 24 calls with fresh seeds;
   - by the kill rule, Blueprint 1 shrank to a barrier-plus-ordering result, and the pre-read now uses F as paper 1's evidence and toy check, with revision dropped as the thesis centre; whether to keep the learned follow-up (F's learned arms plus a late-information variant), which needs code, GPU time and separate approval. The pre-read does not schedule it and asks no GPU time for it.
5. **Option 2:** the pre-read folds T3 into paper 2 (toy checks A and B) and the readout noise level into paper 3. It does not include T1 (gripper and phase readout on Robomimic) or T2 (bonds read off FlowMol3 geometry; molecules are kept in reserve only for paper 1), and asks no GPU time for them. Still open: whether to drop T1 and T2 formally, and whether the next A1 rule (based on the generated shape's own error) is worth running for paper 3's module.
6. **FlowMol3:** a reserve item now. The pre-read reconsiders molecules for paper 1 only if the test before starting finds both gaps small and paper 2 fails, and only after a discussion with the advisor. Until then: whether to submit the prepared smoke test (one CPU job: install, sample 20 molecules at 249 and 20 calls, record time and success); Option 2's step A3 (about 200 molecules and a check that a geometry-clamp hook runs, under 1 GPU-hour) would come after it.
7. **Keep the process:** predictions written before data, floors for every score, one-sided tests for each predicted failure direction, tuning only on held-out data, all compute on the cluster, and any method work only after separate approval.

---

## 14. Process lessons

- **Write predictions before data, and score them as written.** Many failed as written for understood reasons (E: all four learned hypotheses; Phase 3.0: 8 of 27), and the failures taught as much as the successes.
- **Exact oracles first.** Every main finding was first seen, or confirmed, with an oracle. They also check the code itself: an exact sampler must reproduce the data through every sampler (the trust gates in C, D, E and F).
- **Check the weights.** The unwarmed EMA produced two false findings in B.
- **Floors and calibrated gates.** A naive pass rule would have failed perfect samples 96% of the time in D, and about 84% of the time in F's exact-draw gate as written.
- **One change at a time.** B's training-protocol comparison changed several things at once and could not attribute its gain.
- **Independent review.** Gemini debates (and an independent Claude reviewer when Gemini was unavailable) found real problems in plans, code and readings before results were final.


---

**About the appendices.** Appendices A–C keep the full tables of the 4 December brief unchanged. A few words there differ from the main text: NFE means network calls; "nominal N" is the number of steps per stage; "categorical" means labels; "continuous discrepancy" means the error in the numbers; "correlation Frobenius error" is the size of the difference between the generated and true 32 × 32 correlation matrices; "covariance log-det gap" compares the overall volume (log-determinant) of the generated and true covariance matrices.

## Appendix A: Additional evidence for Dataset A

### Full exact-oracle step sweep

<span class="preread">Pre-read</span> Each cell is **agreement (%) / joint TV**. The oracle evaluations use 4,000 generated samples and a 10,000-row reference. Values are reported point estimates without a repeated-run uncertainty band; tiny differences among near-perfect oracles should not be ranked. Source: A milestone report, Phase 2.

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

<span class="preread">Pre-read</span> At β=0.5, ρ=1, sampling the exact clean conditional yields 85.02% agreement and W1 0.0415. Independently drawing exact terminal modality marginals yields 24.97% agreement and W1 0.0420. This directly demonstrates dependence loss with a good continuous marginal in B. It is a clean-terminal control, not an exact noisy-time oracle for β>0. Source: B report §4.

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

> End of part 7 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-8-of-8.md
