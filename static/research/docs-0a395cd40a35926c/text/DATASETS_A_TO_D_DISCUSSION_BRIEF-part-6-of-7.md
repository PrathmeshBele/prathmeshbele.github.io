> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 6 of 7. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-5-of-7.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-7-of-7.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

### 10.3 What we found (complete grid, 127 of 127 cells)

**Verdict: SHRINK under the frozen rule.** In all four variants, revision does not beat the best cheap fix at the same number of calls. In the user's words fixed before the run: *"Ordering suffices with exact Gaussian kernels; revision remains open for late-arriving information and for learned networks."* What the data support is narrower: **revision does not beat the best cheap fix at matched calls; "ordering suffices" does not hold where timing is hidden.**

**Figure F1. L minus its floor, by arm and setting, at the low budget.** <span class="preread">Pre-read</span> Source: F gate note.

![L minus floor by arm and setting at the low budget](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_gate_low.png)

**Table F1. Excess L over the floor at 14–15 calls per row** <span class="preread">Pre-read</span> (exact single-Gaussian B1 steps; the floor's 95th percentile is 0.008–0.009 at 4,000 rows and 0.011–0.012 at 2,000). Source: log `EXP-20261209-F-GRID`.

| Arm | F-ctrl | F-dur | F-two | F-both |
| --- | ---: | ---: | ---: | ---: |
| block_dec (decide each action before its chunk) | −0.001 | 0.688 | 0.158 | 0.775 |
| plan_seq (all actions first) | −0.001 | 0.477 | −0.003 | 0.477 |
| receding horizon | 0.120 | 0.121 | 0.032 | 0.100 |
| revision-dec | 0.005 | 0.239 | 0.009 | 0.244 |
| ReRoll-dec (re-noise motion only) | −0.000 | 0.407 | 0.088 | 0.326 |
| ReRoll, window version | 0.299 | 0.254 | 0.037 | 0.205 |
| HFM-style remasking (re-hide unsure actions only) | 0.148 | 0.142 | 0.073 | 0.122 |
| block_dec2 (also decide two ahead) | −0.002 | 0.467 | 0.007 | 0.553 |
| open loop, joint (nothing committed) | 0.003 | 0.012 | −0.000 | 0.005 |
| open loop, plan_seq (nothing committed) | 0.001 | 0.005 | 0.002 | 0.007 |
| exact mixture draw B2c via block_dec / plan_seq / RH | 0.009 / −0.004 / −0.003 | −0.011 / 0.012 / 0.002 | 0.006 / 0.006 / 0.004 | 0.000 / 0.005 / −0.003 |

**What happened at 14–15 calls per row:**
- **Control:** deciding each action before its chunk (block_dec, plan_seq) is exact, and so is revision. Receding horizon fails (+0.12): its joint window blends the actions it holds.
- **Two ahead:** block_dec fails (+0.16), because it commits motion before the choice that motion anticipates. Revision repairs most of it (+0.009). Deciding the whole plan first repairs all of it at the same cost (−0.003), as the design guarantees.
- <span class="preread">Pre-read</span> **Variable lengths (F-dur, F-both): every committed sampler fails.** Excesses: block_dec +0.69 / +0.78, plan_seq +0.48, revision +0.24, receding horizon +0.12 / +0.10. The same one-Gaussian sampler run on the whole row with nothing committed stays near the floor (+0.005 to +0.012), 10–100 times lower, and so do the exact mixture draws. **The cause is timing.** The closed form predicted that with one call per chunk 97% of rows fail in some chunk; measured, 96%.
- **At 9 calls,** the four exact mixture draws through block_dec are within the floor on L, plan TV and impossible rows, in every variant.
- **At 24–25 calls** the gaps shrink to 2–8 times the open-loop excess (F-dur / F-both: receding horizon 0.036 / 0.035, plan_seq 0.063 / 0.046, revision 0.052 / 0.053, block_dec 0.111 / 0.112; open loop 0.014 / 0.014 and 0.017 / −0.004), but no committed sampler reaches the floor in the two variable-length variants.
- **Revision against the decide-first orders.** Where lengths vary, revision did beat block_dec and plan_seq at 14–15 calls (L 0.310 / 0.315 against 0.548–0.846); only receding horizon matched it. Re-noising the motion alone (ReRoll) is clearly worse than revision there, so re-deciding the action from a noised chunk matters.

**Which fix matched** (✓ = within floor):

| Variant | 14–15 calls | 24–25 calls |
| --- | --- | --- |
| Control | block_dec ✓, plan_seq ✓ | block_dec, plan_seq ✓ |
| Variable lengths | receding horizon | plan_seq, receding horizon |
| Two ahead | plan_seq ✓ | plan_seq ✓ |
| Both | receding horizon | plan_seq, receding horizon |

No single fix matches everywhere.

**Cautions:** <span class="preread">Pre-read</span>
- **The variable-length "matches" come from receding horizon,** which does not decide first, gets the decisions wrong (its action TV is worse than revision's by more than the margin, 0.06 against 0.03), and at matched calls spends one more motion step per chunk with a two-chunk window. So its edge cannot be attributed to replanning.
- **Revision's score there is mostly one unrevised chunk.** As specified, revision re-opens only chunks 0–2 (it needs a later action to re-decide), and chunk 3 runs like block_dec with a single call. That chunk then fails in 19% of rows, against 3–5% in the revised chunks. With one more call there, the low-budget F-dur match would be borderline; F-both would still match.
- **The score hides a trade-off.** In F-dur at 14 calls, revision has plan TV 0.087, impossible rows 0.223 and worst action TV 0.028; receding horizon has 0.128, 0.064 and 0.061. L adds a decision error and a motion error one to one.
- **Trust check:** the exact-draw gate passes on the family-wise reading (largest z 1.89, limit 2.99); as written it fails 3 of 36 checks (z 1.7–1.9), and as written an exact sampler would fail about 84% of the time by chance. The family-wise reading is recommended; the user chooses. No grammar violations anywhere.
- **Predictions written before the run:** 10 of 15 held, including the most likely verdict (SHRINK, given 65%) and the closed form's one-call failure rates. Five failed:
  - in the control, the decide-first orders were expected at the floor at every budget; at 24 calls block_dec (+0.013) and block_dec2 (+0.012) sit just above it. Most likely chance: their motion diagnostics are at the null, and plan_seq, whose actions are exact by construction, also sits at +0.005 (a cheap rerun with fresh seeds would check it);
  - plan_seq was expected to reach the floor at 14 and 24 calls in F-dur; it never does;
  - re-noising the motion only (ReRoll) was expected to match revision; revision is better by 0.13–0.20;
  - discrete-only remasking (HFM) was expected not to lower impossible rows; in the control it does (0.076 → 0.033), at a cost of +0.10 in plan TV;
  - where receding horizon matches revision, its decision scores were expected to match too; they are worse by more than the margin.
- **The average step (B0), exploratory:** also SHRINK, matched everywhere by plan_seq; its rows are too typical everywhere (typ ≥ 0.96), so its missing motion noise shows in that score, not in L. Desk ranges: 20 of 36 held; 12 of the 16 misses are in the variable-length variants, where the desk assumed timing modes resolve by mid-schedule. They do not.
- **Scope:** the open law, two-ahead modes 7.5 SD apart, lengths of 4 or 8, stochastic steps on a power grid. The low-budget revision set has one arm, tuned on one variant; the window revision arm was hobbled by its frozen tuning rule and decides nothing. Not shown: that revision is useless; that ordering is enough when timing is hidden; anything about learned networks or late information.

### 10.4 Follow-ups (preliminary, 10 December; they change nothing in the verdict)

**How many mixture components would a network head need?** The exact posterior was cut to its K heaviest components and run through block_dec.
- **Any mixture draw removes the impossible-row failure** (0–0.15% of rows, against 54–99% with one moment-matched Gaussian). So the single Gaussian fails by blending.
- **What remains is wrong frequencies.** With K = 1 the segment lengths collapse (timing TV 0.53–0.61, against 0.01–0.03 for exact draws).
- <span class="preread">Pre-read</span> **F-dur needs between 5 and 8 components:** K = 4 still gets timing wrong (timing TV 0.04 at 14 calls); K = 8 is at the floor on every measure at both budgets. **F-both needs about 17**, the number of modes in its first chunk: K = 8 fails clearly; K = 16 sits at the edge of the floor (it drops one light mode, so P(first segment short) becomes 0.487 instead of 0.5). A keep-the-heaviest rule drains the short-segment branch first, because its modes are lighter: the long branch has 4 modes of 1/8, the short branch 12 of 1/32 plus one of 1/8.

| Excess L / timing TV (block_dec, K heaviest components) | K = 4 | K = 8 | K = 16 |
| --- | --- | --- | --- |
| F-dur, 9 calls | −0.006 / 0.10 | +0.000 / 0.016 | −0.000 / 0.022 |
| F-dur, 14 calls | −0.007 / 0.038 | −0.008 / 0.015 | −0.009 / 0.016 |
| F-both, 9 calls | +0.051 / 0.41 | +0.038 / 0.16 | −0.008 / 0.027 |
| F-both, 14 calls | +0.049 / 0.35 | +0.016 / 0.087 | +0.0093 / 0.030 |

The 9-call cells flatter every truncated head: each block gets one call at t = 1, where many modes weigh exactly the same, and a random tie-break rotates the winner from row to row. So the component counts rest on the 14-call cells, where F-both at K = 16 is just outside the floor (L out by 0.00002; timing z 2.8).
- **A structured head** (segment length and actions as separate factors). A first version handed the short branch's mass to the long one when truncating (P(first segment short) fell to 0.26–0.41), a flaw of the test, not the head. A branch-wise version, which keeps each branch's mass, removes the large timing failures (worst z 2.8, against up to 36 before). On decisions, only keeping all four action values is unbiased; keeping 2 passes the floor only just, and keeping 1 or 3 is clearly biased (z 30 and 7 at 14 calls). Why 3 is worse than 2: GRASP's mode sits at the centre of the other three actions, so it is never the one dropped and its share grows; with two of four the biases cancel to first order. No saving in components over the unstructured head is shown (up to 14 components per call).

**Does the barrier predict E's failures?** <span class="preread">Pre-read</span> Run on E's orders, it ranks them correctly (the order that commits a transition before its action fails; the first chunk fails most; J-core more than F-core), but under-predicts their size (up to about 2.3 times in later chunks), and its step-count estimate is one doubling short. A second measure (TV between each chunk's law and its moment-matched Gaussian, with the same mean and covariance) ranks the same way but over-predicts (1.3–3.1 times) and meets the ±0.05 / 30% rule in 6 of 15 F chunks against 9 of 15 for the barrier. So on laws it was not built for, the barrier is **a ranking tool, not a calibrated predictor.**

**The uncommitted samplers stay near the floor beyond the score** (timing 8 of 8, decisions 32 of 32 for exact draws), with one unexplained open-loop exception at the high budget in F-both.

### 10.5 What it means

- **The barrier is a one-Gaussian-per-step barrier.** With exact single-Gaussian steps (not just a mean) and no late-arriving information, choosing the order is enough wherever every hidden choice is a token (in F-two this needs the action two ahead decided first, by block_dec2 or by deciding the whole plan; deciding only the chunk's own action is not enough). Where timing is hidden in committed chunks, no order works, but an exact mixture draw does, even at 9 calls.
- **So the case for a learned mixture (distributional) denoiser stands for that regime:** committed chunks, hidden timing with separate modes, few calls. F's follow-ups show the cost: even two possible lengths need about 17 mixture components, and continuous timing or uncommitted generation may behave differently. On Robomimic the demos' timing anticipation is one broad mode (§9.6), so real tasks with branching choices are needed.
- **Next, as fixed before the run:** F's learned arms (1–4 calls per block; specified, not started) plus a late-information variant, after separate approval.

---

## 11. Option 2, step A1: can the readout noise level be set without tuning?

### 11.1 What we asked

**Option 2** is a draft side plan (not yet approved or reviewed) about how a model should read one data type off another that it generated itself, and when it should refuse ("abstain") a generated pair that does not belong together. Its legs: T1, gripper and phase decisions read off generated motion on Robomimic; T2, bonds read off generated FlowMol3 geometry; T3, pair abstention scored on exact laws. Each has a kill rule; for T3, if per-part scores already reach AUROC 0.95, the leg loses its point. Steps A1–A3 are cheap analyses; only A1 has run.

In C, telling the network that its generated shape is slightly noisy ($t_X$ = 0.03, tuned on held-out data) cut the graph error four times (§5.5). No rule predicted that level. **A1** asks whether a simple rule can set it without tuning, on C's saved networks (inference only).

**The rule.** Measure the network's own one-call denoising error on held-out rows at the last step's time (t = 1/64, edges masked), in data units, and pick the noise time whose stated noise level equals it.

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
- **Next candidate (not run):** a rule based on the generated shape's own distance to the exact posterior. The rest of Option 2 waits for approval; its open points are the decision label for T1, whether F's exact law may serve as a third testbed for T3, and a GPU budget of 10–20 GPU-hours for T1 on Can.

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
- that a learned mixture denoiser would fix the hidden-timing failure at an acceptable cost;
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

**For the research direction:**
- **The dispersion thread** now rests on Phase 3.1. The perfect-network closed form predicts part of the outcome: in absolute actions the deployed loss is large but mostly a schedule-floor effect, so a narrow, floor-dominated claim would pass GO 1 under reading (B), and a "few steps lose detail" claim would not, for Diffusion Policy. A trained network's own error can move this either way, and GO 2 decides whether any of it matters.
- **The anticipation thread** survives only in a narrowed form: one Gaussian per step cannot handle hidden, multi-mode timing in committed chunks, which motivates a learned mixture (distributional) denoiser, at a cost of many components. Whether a trained network shows this, and whether revision helps with late information, are the next questions.
- **A benchmark of exact oracles for mixed data** (A–F) has no precedent in the literature we found, and is a possible contribution on its own.

---

## 13. Decisions for discussion

1. **Phase 3.1 budget:** approve 80 A100 GPU-hours, about 150 CPU-hours and about 3 weeks for Can with Diffusion Policy (abs and native, 3 seeds each)?
2. **Which loss is Phase 3.1 about?** (A) the few-step loss only, with GO 1 as written (predicted to fail); or (B, recommended) the loss Diffusion Policy has at deployment, with the few-step part reported beside it (predicted to pass in abs, fail in native). (B) changes GO 1 for 3.1 and needs approval; GO 2 is unchanged.
3. **Flow Euler on a quadratic grid** carries a binding warning on Can, but 3.1 is limited to Diffusion Policy. Recommended: leave it out, record it as a limit, and revisit only if GO 2 passes.
4. **Dataset F:**
   - which trust reading of the exact-draw gate to use (recommended: family-wise);
   - whether to run the diagnostic with two calls in revision's last chunk (recommended: no; report the sensitivity instead), and the optional rerun of the control at 24 calls with fresh seeds;
   - by the kill rule, Blueprint 1 shrinks to a barrier-plus-ordering paper; whether to keep the learned mixture-denoiser follow-up (F's learned arms plus a late-information variant), which needs code, GPU time and separate approval.
5. **Option 2:** approve, change or drop the draft plan (T1 gripper and phase readout on Robomimic, T2 bonds from FlowMol3 geometry, T3 pair abstention); settle its open points (the T1 decision label, F's law as a T3 testbed, 10–20 GPU-hours for T1); and decide whether the next A1 rule (based on the generated shape's own error) is worth running.
6. **FlowMol3:** whether to submit the prepared smoke test (one CPU job: install, sample 20 molecules at 249 and 20 calls, record time and success). Option 2's step A3 (about 200 molecules and a check that a geometry-clamp hook runs, under 1 GPU-hour) would come after it.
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

> End of part 6 of 7. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-7-of-7.md
