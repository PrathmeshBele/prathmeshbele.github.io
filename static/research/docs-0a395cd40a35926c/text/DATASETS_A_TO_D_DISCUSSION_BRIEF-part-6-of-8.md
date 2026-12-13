> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 6 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-5-of-8.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-7-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

### 9.7 Predictions, a second domain, and what follows

**Predictions.** Of the 27 predictions written before any data, 18 hold and 8 fail; one splits (the closed-form check passed, the estimator check failed). For GO 0 alone, 6 of 11 hold. The failures include: native Square is UNCLEAR, not GO; solver/schedule warnings do fire; Consistency Policy's teacher sampler, as its pinned code runs it, does not over-disperse (Consistency Policy distils a diffusion policy into a few-step "student"; its "teacher" sampler should start from noise at σ_max = 80, but the pinned code starts from unit noise); Square does not keep less than Can; MH groups do not keep more than PH. The full table is in Appendix D.

**A second, non-robot domain** (desk audit). **FlowMol3**, a published generator of 3D molecules, trained on GEOM-Drugs (a public set of drug-like molecules with several 3D shapes each), passes all five criteria: public code and weights, open data, atom and bond tokens generated together with coordinates, a settable step count, and several shapes per molecule. Other molecule generators (MiDi, SemlaFlow, EQGAT-diff) fail on a locked step count, one shape per molecule or weights on request; the driving planners (nuPlan, NAVSIM) fail; the sports model JointDiff has no released code. A FlowMol3 smoke test (one CPU job: install at a fixed version and sample 20 molecules at 249 and 20 calls, recording only time and success) has been prepared but not submitted. The pre-read of 11 December keeps molecules in reserve and drops driving, so this audit and the smoke test are now reserve items.

**The Hybrid Diffusion Planner check** (the same HDP repository whose sampler is a Tier B arm; a likely baseline): its code is public (MIT licence, one commit, which we already pin), but no trained models or datasets are released, so every task's data would have to be regenerated with its scripted experts.

**What follows: branch (b).** By the rule fixed before any estimate was read, a Tier A GO on Can gives branch (b):
- **Phase 3.1** runs on **Can only**, with **Diffusion Policy only**, capped at **about 3 weeks**.
- **GO 1:** do trained policies at the deployed calls actually lose the detail?
- **GO 2:** does the loss cost anything downstream (decision calibration, coverage, success rate)? **GO 2 decides: if it fails, the thread closes.** In the pre-read this training runs alongside the test before starting and does not decide which thesis paper goes first.
- A solver/schedule check: Heun and DPM-Solver, plus the quadratic and Karras DDIM grids.

**The 3.1 budget request** asks for 80 A100 GPU-hours (estimates: training 30–60, sampling 2–4, rollouts 8–15) and about 150 CPU-hours:
- **Step 0 (days 1–2):** check DP's released Can checkpoints (action space and normaliser, from the config) and run a warmed-up 1,000-step benchmark, whose timings replace the estimates.
- **Models:** Diffusion Policy's low-dimensional U-Net, abs and native × 3 seeds, trained by us with a larger held-out split (DP's checkpoints hold out only 4 of 200 demos), at N ∈ {4, 5, 8, 10, 16, 32, 100}.
- **GO 1** (is there a within-mode deficit with learned weights?): the variance ratio of generated step increments ≤ 0.5 against both the PH data and the same model at 100 calls; or a spread-skill ratio ≤ 0.7 with the usual signs of under-dispersion.
- **GO 2** (does it cost anything?), at deployed N ≤ 16 against the same model at 100 calls: decision calibration (timing of the gripper-close command) or coverage worse by more than 2× its floor, or success lower by at least 5 points (150 episodes per cell).
- **Same-weights competitors:** the deployed DDIM, DDIM on a quadratic grid, DDIM on Karras grids (ρ 7 and 10), Heun and DPM-Solver++ (2M).
- **Stop rule:** if GO 2 fails, the thread closes as a write-up; if it passes, method work on this Robomimic line needs separate approval (the thesis papers' order is set by the test before starting, §1.4). **GO 0's closed form already predicts that GO 1 as written fails for DP in both action spaces**, because the few-step part alone never reaches 0.5:

| DP-DDIM-lead, Can, primary cell | total, against the data | few-step part, against 100 calls |
| --- | --- | --- |
| abs, N 8 / 10 / 16 | R 0.29 / 0.30 / 0.35 | F 0.62 / 0.63 / 0.74 |
| native, N 8 / 10 / 16 | R 0.63 / 0.66 / 0.77 | F 0.67 / 0.70 / 0.82 |

So the meeting must choose which loss 3.1 is about: **(A)** the few-step loss only (GO 1 as written, predicted to fail), or **(B, recommended)** the loss DP has at deployment, whatever its cause (GO 1 reads the total against the data; predicted to pass in abs and fail in native). (B) supports only a narrower claim: "DP's deployed sampler loses fine variability, mostly through its schedule floor." These predictions assume a perfect network; a trained network's own error can move them either way, which is what GO 1 measures.

### 9.8 What it means, and its limits

- **On real demonstrations, a perfect-network closed form predicts a large loss in absolute actions.** For DP it comes mostly from the schedule's noise floor; for flow Euler mostly from few steps. In delta actions the excess loss is small, and a better time grid removes it.
- **What GO 0 assumes:** a perfect network and a Gaussian conditional law. Trained networks have their own errors, which can add variance back (as in E's few-call cells) or remove more. Only GO 1 can say.
- **It predicts a loss, not a cost.** Some of the fine variability may be teleoperation jitter rather than useful motion; that is GO 2's question.
- **Other limits:** NO-GO evidence is weak; distilled or straightened samplers (Consistency Policy's student, reflow, shortcut models) are outside GO 0; two tasks with one plan each, so switches differ in timing, not choice; Square's phases are gripper segments.

---

## 10. Blueprint 1 and Dataset F: when output is frozen chunk by chunk

### 10.1 The claim under test

**Blueprint 1** was a candidate thesis direction ("anticipatory hybrid generation"), not adopted; in the pre-read of 11 December, F's results are evidence for paper 1 (§1.4). Its claim, narrowed after checking it against E:
- Some generators **commit** their output piece by piece (streaming, receding-horizon and block-causal samplers). A committed piece is frozen.
- In sequential hybrid data, a continuous piece can prepare for a discrete decision that comes after it. If that decision is still open when the piece is committed, the piece's true law is a **mixture** over the open choices.
- A sampler that takes a few single-mode (mean or Gaussian) steps per piece then averages the modes or collapses onto one. Either way the later decision no longer matches the motion that prepared for it.

E already shows simple escapes (choose first; plan first; more steps; a mixture step). So the claim is worth making only where they are unavailable or costly: (1) committed execution, (2) switches whose timing varies and does not line up with chunk ends, (3) motion that anticipates a choice two or more blocks ahead, (4) learned samplers at 1–4 calls per block. Dataset F builds (1)–(3) with an exact law; (4) is F's learned phase, not yet run.

**Two facts from desk analysis** shape the test:
1. <span class="preread">Pre-read</span> **Deciding first makes one Gaussian step exact.** If an order decides every discrete variable a piece depends on before committing it, that piece's law is a single Gaussian, so a perfect single-Gaussian step (B1) is exact there. A Gaussian "revision" step can then only match such an order, never beat it.
2. **A restart without new information is just a time grid.** In a stochastic sampler, the step from t = 1 to s draws $x_s = \alpha_s \hat x_0 + \sigma_s \varepsilon$, which is exactly re-noising the prediction to time s. So "re-noise and re-denoise" acts largely like a choice of time grid, unless a decision arrives in between.

So with perfect Gaussian steps, revision can win only where something cannot be decided first. In F that is **segment timing**, which is hidden (not a token), as in real demonstrations.

**Kill rule (the user's):** if, in every structural variant and at both budgets, some cheap fix (block_dec, plan_seq or receding-horizon replanning) matches revision (its L within δ = 0.02 of revision's; it need not be within its own floor), the verdict is **SHRINK**: Blueprint 1 shrinks to a "barrier-plus-ordering" paper. If revision wins in at least one variant at both budgets and is never worse, the verdict is SURVIVES; anything else is PARTIAL.

### 10.2 How F works

F reuses E's open-loop law (choices ignore the state, so the law is an exact Gaussian mixture), its grammar, dynamics and oracles. It adds three knobs, each with a control:

| Setting | Segment act lengths | Two-ahead offset κ | Mixture components | Role |
| --- | --- | --- | --- | --- |
| F-ctrl | 6 (fixed) | 0 | 142 | control |
| F-dur | 4 or 8, hidden | 0 | 1,136 | variable lengths alone |
| F-two | 6 | 0.125 | 142 | anticipation two ahead alone |
| F-both | 4 or 8, hidden | 0.125 | 1,136 | both |

- **Variable lengths:** each of the first three act phases lasts 4 or 8 steps with probability ½, independent of everything else, and is never a token. So switches drift away from the fixed chunk boundaries.
- **Two-ahead anticipation:** the transitions before actions 1–3 have their target shifted by κ times an offset that depends on the action **after** the next one (REACH up, PUSH left, PULL right, GRASP and PLACE none; the offsets are deliberately uneven, so a blend leans towards GRASP, as in E). κ = 0.125 puts those modes 7.5 SD apart, closer together than E's one-ahead modes (19.1 SD on the same measure).
- **Committed execution** (all main arms): the row's 82 steps are split into 5 fixed chunks. Chunks are executed in order and frozen once executed. The control is open-loop whole-row generation, where nothing is committed.

**Arms, at matched calls** (low budget 14–15 calls, high 24–25):
- **Cheap fixes:** block_dec (decide the chunk's own action, then the chunk), plan_seq (all actions first), RH (receding-horizon replanning over a two-chunk window).
- **Revision:** re-noise the chunk, re-decide the next action from the noised chunk, then re-denoise ("revision-dec"; a window version "revision-RH").
- **Single-kind ablations:** ReRoll (re-noise motion only) and HFM-style remasking (re-hide unsure actions only).
- **Exact reference:** B2c (an exact mixture draw) through block_dec (at 9 and 14 calls), plan_seq and RH; it also stands for "decide the timing first".

**Score:** $L$ = plan TV + share of impossible rows, against the exact law, compared with its floor at the same row count. Decision scores (action and action-pair TV) are reported but do not decide.

**A closed-form barrier, before the grid.** For each order and chunk: the information the chunk carries about what is still undecided ($I_c$), and a **lower bound on the error of any single-Gaussian call**, from the worst 1D projection (a projection cannot increase TV, and a projected Gaussian is a 1D Gaussian). Selected rows (full table: `outputs/dataset_f/barrier_table.md`):

| Setting, order | Chunk | $I_c$ (nats) | Single-Gaussian TV bound | One-call B1 impossible share |
| --- | ---: | ---: | ---: | ---: |
| F-ctrl, block_dec | 0–4 | 0 | 0 | 0 |
| F-ctrl, decide after the chunk (E's block_seg) | 0 | 1.386 | 0.650 | 1.000 |
| F-both, decide after the chunk | 0 | 3.410 | 0.519 | 1.000 |
| F-two, plan_seq | 0–4 | 0 | 0 | 0 |
| F-two, block_dec | 0 / 1 / 2 | 1.031 / 1.116 / 1.104 | 0.368 / 0.392 / 0.388 | 0.060 / 0.098 / 0.083 |
| F-dur, block_dec | 0 / 2 | 1.196 / 1.409 | 0.330 / 0.425 | 0.474 / 0.836 |
| F-dur, plan_seq | 0 / 2 | 0.685 / 0.867 | 0.353 / 0.436 | 0.579 / 0.828 |
| F-both, plan_seq | 0 / 2 | 0.686 / 0.863 | 0.368 / 0.450 | 0.580 / 0.826 |

<span class="preread">Pre-read</span> Where every hidden choice is a token, some order makes the barrier exactly zero. Where lengths vary, **no order** does, because no order can decide the timing first; for the decide-first orders the single-Gaussian TV bound there is 0.10–0.45 per chunk. (In F-two, block_dec carries information about the undecided action, but one-call B1 flags only 6–10% of rows per chunk as impossible (about a quarter of rows overall), because modes 7.5 SD apart blend into rows that the impossible-row test only half-detects at about 13 SD.)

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
- **F-dur needs between 5 and 8 components:** K = 4 still gets timing wrong (timing TV 0.04 at 14 calls); K = 8 is at the floor on every measure at both budgets. **F-both needs about 17**, the number of modes in its first chunk: K = 8 fails clearly; K = 16 sits at the edge of the floor (it drops one light mode, so P(first segment short) becomes 0.487 instead of 0.5). A keep-the-heaviest rule drains the short-segment branch first, because its modes are lighter: the long branch has 4 modes of 1/8, the short branch 12 of 1/32 plus one of 1/8.

| Excess L / timing TV (block_dec, K heaviest components) | K = 4 | K = 8 | K = 16 |
| --- | --- | --- | --- |
| F-dur, 9 calls | −0.006 / 0.10 | +0.000 / 0.016 | −0.000 / 0.022 |
| F-dur, 14 calls | −0.007 / 0.038 | −0.008 / 0.015 | −0.009 / 0.016 |
| F-both, 9 calls | +0.051 / 0.41 | +0.038 / 0.16 | −0.008 / 0.027 |
| F-both, 14 calls | +0.049 / 0.35 | +0.016 / 0.087 | +0.0093 / 0.030 |

The 9-call cells flatter every truncated head: each block gets one call at t = 1, where many modes weigh exactly the same, and a random tie-break rotates the winner from row to row. So the component counts rest on the 14-call cells, where F-both at K = 16 is just outside the floor (L out by 0.00002; timing z 2.8).
- **A structured head** (segment length and actions as separate factors). A first version handed the short branch's mass to the long one when truncating (P(first segment short) fell to 0.26–0.41), a flaw of the test, not the head. A branch-wise version, which keeps each branch's mass, removes the large timing failures (worst z 2.8, against up to 36 before). On decisions, only keeping all four action values is unbiased; keeping 2 passes the floor only just, and keeping 1 or 3 is clearly biased (z 30 and 7 at 14 calls). Why 3 is worse than 2: GRASP's mode sits at the centre of the other three actions, so it is never the one dropped and its share grows; with two of four the biases cancel to first order. No saving in components over the unstructured head is shown (up to 14 components per call).

**Does the barrier predict E's failures?** Run on E's orders, it ranks them correctly (the order that commits a transition before its action fails; the first chunk fails most; J-core more than F-core), but under-predicts their size (up to about 2.3 times in later chunks), and its step-count estimate is one doubling short. A second measure (TV between each chunk's law and its moment-matched Gaussian, with the same mean and covariance) ranks the same way but over-predicts (1.3–3.1 times) and meets the ±0.05 / 30% rule in 6 of 15 F chunks against 9 of 15 for the barrier. So on laws it was not built for, the barrier is **a ranking tool, not a calibrated predictor.**

**The uncommitted samplers stay near the floor beyond the score** (timing 8 of 8, decisions 32 of 32 for exact draws), with one unexplained open-loop exception at the high budget in F-both.

### 10.5 What it means

- **The barrier is a one-Gaussian-per-step barrier.** With exact single-Gaussian steps (not just a mean) and no late-arriving information, choosing the order is enough wherever every hidden choice is a token (in F-two this needs the action two ahead decided first, by block_dec2 or by deciding the whole plan; deciding only the chunk's own action is not enough). Where timing is hidden in committed chunks, no order works, but an exact mixture draw does, even at 9 calls.
- **So the case for a denoiser that draws coupled samples stands for that regime:** committed chunks, hidden timing with separate modes, few calls. This is paper 1's evidence in the pre-read. Its planned method is a joint distributional denoiser (a small head predicts the discrete part step by step, then an energy score rates the continuous part given it), with a shared mixture head only as a baseline: F's follow-ups show that a truncated mixture head is costly (even two possible lengths need about 17 components), and continuous timing or uncommitted generation may behave differently. On Robomimic the demos' timing anticipation is one broad mode (§9.6), so real tasks with branching choices are needed.
- **Next, as fixed before the run:** F's learned arms (1–4 calls per block; specified, not started) plus a late-information variant, after separate approval. The pre-read does not schedule them: it uses F as paper 1's toy check, drops revision as the thesis centre, and plans no new toy datasets.

---

## 11. Option 2, step A1: can the readout noise level be set without tuning?

### 11.1 What we asked

**Option 2** is a draft side plan (not yet approved or reviewed) about how a model should read one data type off another that it generated itself, and when it should refuse ("abstain") a generated pair that does not belong together. Its legs: T1, gripper and phase decisions read off generated motion on Robomimic; T2, bonds read off generated FlowMol3 geometry; T3, pair abstention scored on exact laws. Each has a kill rule; for T3, if per-part scores already reach AUROC 0.95, the leg loses its point. Steps A1–A3 are cheap analyses; only A1 has run. In the pre-read of 11 December, T3 grows into paper 2 (with a kill test: it stops if strong per-part detectors match the pair score at the operating point that matters; molecules dropped there), the readout noise level becomes paper 3's noise-level module, and T2's molecules are in reserve.

In C, telling the network that its generated shape is slightly noisy ($t_X$ = 0.03, tuned on held-out data) cut the graph error four times (§5.5). No rule predicted that level. **A1** asks whether a simple rule can set it without tuning, on C's saved networks (inference only).

**The rule.** Measure the network's own one-call denoising error on held-out rows at the last step's time (t = 1/64, edges masked), in data units, and pick the noise time whose stated noise level equals it.

> End of part 6 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-7-of-8.md
