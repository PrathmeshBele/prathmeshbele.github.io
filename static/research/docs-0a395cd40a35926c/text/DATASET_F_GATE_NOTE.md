> Plain text version of "Dataset F gate: result note", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_F_GATE_NOTE.html)

# Dataset F gate: result note

**Status (9 Dec 2026):** the sections under "Written before any run" were written before the grid and are unchanged. The Results section was added after the grid (job 1292514). Two preliminary follow-up sections (10 Dec) come after it; they change nothing in the verdict. A last section (11 Dec) shows what F looks like and how it differs from E, in figures. The binding rules are in [`DATASET_F_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-1-of-3.md) v2.2 (§9 metrics, §11 kill rule and predictions); the claim under test is in [`BLUEPRINT1_STATEMENT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/BLUEPRINT1_STATEMENT.md).

---

## Written before any run

### What the gate asks

Can a cheap fix to the order of generation match cross-modal revision when executed chunks are frozen? The order fixes are block_dec, plan_seq and receding-horizon replanning, run with exact single-Gaussian steps. The question is asked at the same number of denoiser calls, in each of the four structural variants of Dataset F:
- the control;
- segments of variable length;
- anticipation two decisions ahead;
- both together.

The score is plan TV plus the out-of-support share, against the exact law.

### What each verdict will mean

- **SHRINK** (in every variant, at least one fix matches revision, at both budgets) means, in the user's words fixed before any run:

  > **Ordering suffices with exact Gaussian kernels; revision remains open for late-arriving information and for learned networks.**

  The follow-up is **the learned arms** (1–4 calls per block; specified in the spec §13, not started) **plus a late-information variant.** A SHRINK verdict does not show that revision is useless.

  What it shows is narrower: with exact kernels and no late information, **revision does not beat the best cheap fix at matched calls.** A match does not require the fix to be within its floor, and the matching fix may be receding-horizon replanning, which does not decide first. No fix decides the segment timing first. For each variant and budget, this note will list which fix matched and whether that fix is within floor.
- **SURVIVES (oracle level)** means that revision wins in at least one variant at both budgets and is never worse than the best fix. If it wins only where segment timing is latent, the note says what survives is "revision when timing is not a token". Deciding the timing first (B2c) is exact.
- **PARTIAL** is anything else. It goes to the user with the cells.

The binding reading of the quantifier is "in every variant, at least one fix matches". The stricter reading, "one fix matches in every variant", is reported beside it.

### What F means for the thesis direction, whatever the verdict (the user's reading, fixed before any run)

- **Where the barrier comes from:** a step that uses a mean (B0) or a single Gaussian (B1). An exact coupled draw (B2c) needs no ordering.
- **What this note reports for that reason:**
  - the closed-form barrier table: per order and chunk, the information the chunk carries about what is still undecided (I_c), next to the lower bound on what any single Gaussian gets wrong;
  - the B2c cells, which include B2c through block_dec at one call per chunk.
- **Why:** together these are the motivation for a learned joint (distributional) denoiser. A SHRINK verdict does not change that reading. It says only that, with exact Gaussian steps, choosing the order is enough to avoid the barrier.

### What is reported but does not decide

- **The decision metrics:** TV of each action position's marginal (5 categories) and of each adjacent pair (25 categories), each with its floor. Any variant where a fix matches revision on the score but not on these metrics is listed here.
- **Also reported:**
  - the timing TV;
  - the per-chunk out-of-support and ambiguity shares;
  - the "too typical" share;
  - the B0 cells, labelled exploratory;
  - calls, commit delay and wall clock per row.

### Where the design itself favours the cheap fixes (stated before any run)

- **Anticipation two ahead alone:** deciding the whole plan first removes the two-ahead offset by construction. So this variant can only come out "matched", or block a SURVIVES verdict where revision is worse.
- **Both knobs together:** when segments run short, part of the offset motion falls into a chunk that is executed before any arm except plan-first has decided the action it depends on. Revision cannot repair those steps.
- **The cells where this happens are listed separately.**
- **The anticipation is milder than E's.** At the chosen strength (κ = 0.125), the two-ahead modes are 7.5 SD apart on F's metric. E's one-ahead modes are several times farther apart on the same metric.

### Review of the spec before code

The user asked for one review of the v2.1 changes before any code: the asymmetric two-ahead offsets, the cap of 0.20 on their strength κ, and the per-chunk ambiguity metric.

- **Reviewer:** Gemini was not available (quota exhausted), so the review was done by an independent Claude reviewer: a fresh agent that read the spec and E's code without seeing the author's reasoning. It is the same model family as the author, so it is not a fully independent check.
- **Outcome:** no blockers; 5 major and 5 minor findings, all checked and accepted before code. They are listed in the spec, §19, v2.3. The main ones:
  - the two-ahead strength comes out at κ = 0.125, not 0.18–0.20, because the desk estimate was wrong;
  - the ambiguity metric needed merged components and a context-matched null;
  - two closed-form desk numbers were corrected; the originals are kept and scored;
  - the report-only decision prediction was restated;
  - the design's lean towards the fixes is now disclosed (above).
- **Unchanged:** the binding rule and the frozen predictions P-F0–P-F11.

### Time limit

The hard stop is noon on 14 Dec. Whatever is verified by then is reported here, labelled **preliminary**. If the grid is incomplete, this note gives the spec and the predicted numbers only.

---

## Deliverable at noon on 14 Dec

- **The verdict,** labelled preliminary if incomplete.
- **One meeting figure:** L minus its floor, by arm and setting, at the low budget, with the floor band.
- **The closed-form barrier table.**
- **This note's results,** half a page.
- **If the grid is incomplete:** the spec, the predicted numbers, and whatever cells passed their tests.

## Results

### The short version

- **The verdict:** in all four variants, revision does not beat the best cheap fix at the same number of calls, so the frozen rule returns **SHRINK**.
- **Where only the actions matter** (the control, and anticipation two ahead): deciding each action before its motion is exact at 14 calls, and revision adds nothing.
- **Where segment lengths vary:** every committed sampler fails, whether it fixes the order, replans, or revises. When a segment ends is not a token, so no order can decide it first.
  - The same sampler with nothing committed stays near the floor.
  - An exact coupled draw is exact even at 9 calls.
- **Two cautions:**
  - The variable-length "matches" come from receding horizon, which does not decide first and gets the decisions wrong.
  - Revision's score there is dominated by the one chunk it does not revise. With one more call in that chunk, the F-dur match would be borderline.
- **So the verdict means** the order fixes are not beaten, not that ordering suffices.
- **For the thesis:** the barrier is a one-Gaussian-per-step barrier, so the case for a learned joint denoiser stands.
- **Next, as fixed before the run:** the learned arms plus a late-information variant.

### Details

**Verdict: SHRINK under the frozen rule** (complete grid: 127 of 127 cells, job 1292514, 9 Dec; every task first passed the 45 code tests).
- **In the user's words:** *ordering suffices with exact Gaussian kernels; revision remains open for late-arriving information and for learned networks.*
- **What the data support is narrower:** revision does not beat the best cheap fix at matched calls.
- **"Ordering suffices" does not hold where segment timing is latent.** In the two variable-length variants, no committed sampler reaches the floor at up to 25 calls. The only low-budget match there is receding horizon, which does not decide first.

![L minus floor by arm and setting at the low budget](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_gate_low.png)

**What happened at 14–15 calls per row:**
- **Control:** deciding each action before its block (block_dec, plan_seq) is exact, and so is revision. Receding horizon fails (+0.12): its joint window blends the actions it holds.
- **Anticipation two ahead:** block_dec fails (+0.16) because it commits motion before the choice that motion anticipates. Revision repairs most of that (+0.009). Deciding the whole plan first repairs all of it at the same cost (−0.003), as the design guarantees.
- **Variable segment lengths, and both knobs:** every committed sampler fails.
  - The excesses are block_dec +0.69 / +0.78, plan_seq +0.48, revision +0.24, receding horizon +0.12 / +0.10.
  - The same one-Gaussian-per-call sampler, run on the whole row with nothing committed, stays near the floor (+0.005 to +0.012), 10–100 times below the committed arms. So do the exact coupled draws.
  - **The cause is timing:** when a segment ends is not a token, so no order can decide it first. The closed form predicted this before the grid: with one call per chunk, 97% of rows fail in some chunk; measured, 96%.
- **At 24–25 calls** the gaps shrink to 2–8 times the open-loop excess, but no committed sampler reaches the floor in these two variants.

**Two caveats on the variable-length cells:**
- **Revision's score there is mostly one unrevised chunk.** As specified, revision revises chunks 0–2 only and runs chunk 3 with a single call. Chunk 3 then fails in 19% of rows, against 3–5% in the chunks it revises. On those chunks, revision is about as good as receding horizon on support and better on decisions.
  - So the flags that call revision "worse than the best fix" are not robust.
  - With one more call in chunk 3 (an estimate from rates measured elsewhere in the grid), the low-budget F-dur match would be borderline; F-both would still match.
- **Receding horizon's edge over the decide-first orders is confounded.** At matched calls it spends one more step per chunk on motion and sees two chunks at a time. The grid cannot attribute its edge to replanning.

**Which fix matched** (✓ = within floor):

| Variant | 14–15 calls | 24–25 calls |
|:--|:--|:--|
| Control | block_dec ✓, plan_seq ✓ | block_dec, plan_seq ✓ |
| Variable lengths | receding horizon | plan_seq, receding horizon |
| Two ahead | plan_seq ✓ | plan_seq ✓ |
| Both | receding horizon | plan_seq, receding horizon |

No single fix matches everywhere (the stricter reading fails for all three).

**A trade-off the score hides (report-only):** where receding horizon matches revision, its action marginals are worse than revision's by more than the margin (0.06 against 0.03). The score adds plan TV and the out-of-support share, so a decision error and a motion error count alike.

**For the thesis direction:**
- An exact coupled draw through block_dec is at the floor at 9 calls in all four variants.
- Where lengths vary, the single-Gaussian TV bound is 0.11–0.45 per chunk.
- With the timing failure above, this is the case for a learned joint (distributional) denoiser.

**Trust and predictions:**
- **Exact-draw gate:**
  - The family-wise reading passes (largest z 1.89, limit 2.99).
  - As written it fails 3 of its 36 checks, all in variable lengths (z 1.7–1.9). The 12 checks on the 9-call exact draws all pass.
  - **The user chooses which reading gates trust.** The recommendation is the family-wise reading: as written, an exact sampler fails about 84% of the time by chance.
  - No grammar violations anywhere.
- **Held:** P-F2, P-F2b, P-F3, P-F4, P-F5, P-F6 (all three), P-F7 (SHRINK, the 65% call), P-F8, P-F10, P-F11.
- **Failed:**
  - P-F1: block_dec and block_dec2 at 24 calls in the control, just above q95. Most likely chance: their motion is at the null.
  - P-F3b: plan_seq never reaches the floor where lengths vary.
  - P-F9: ReRoll and revision differ.
  - P-F9b: HFM remasking lowers out-of-support rows in the control.
  - P-F12: the trade-off above.
- **Desk calibration:** 20 of 36 ranges hold. 12 of the 16 misses are in the variable-length variants, where the desk assumed that timing modes resolve by mid-schedule. They do not.

**Scope and limits:**
- The result holds for the open law, two-ahead modes 7.5 SD apart, binary {4, 8} segment lengths, and stochastic DDPM steps on a power grid.
- The low-budget revision set has one arm, tuned on one variant.
- The other revision arm (receding-horizon revision) was hobbled by its frozen tuning rule. It decides nothing here.
- **Not shown:** that revision is useless; that ordering is enough when timing is latent; anything about learned networks or late information.

**Follow-up, as fixed before the run:** the learned arms plus a late-information variant. Full numbers: `EXP-20261209-F-GRID` and `REVIEW-20261209-F-VERDICT` in the research log. Barrier table: `outputs/dataset_f/barrier_table.md`.

## Two follow-ups after the verdict (preliminary, 10 Dec; they change nothing above)

**How many components would a mixture head need?** The exact posterior was truncated to its k heaviest components (k = 1, 2, 4) and run through block_dec in the two variable-length variants.
- **Any mixture draw removes the out-of-support failure:** 0–0.15% of rows, against 54–99% with one moment-matched Gaussian. So the single Gaussian's failure is blending.
- **What remains is wrong frequencies.**
  - With one component, the sampler picks the heaviest mode (ties broken at random), so the segment lengths collapse: timing TV 0.53–0.61, against 0.01–0.03 for exact draws.
  - With four components, F-dur gets support and decisions right but timing is still off (0.04 at 14 calls, 0.10 at 9). F-both keeps support but gets neither the decisions (score +0.05, all from plan TV) nor the timing (0.35–0.41) right.
- **Counting the modes in the first chunk:** 5 distinct modes for each non-GRASP action in F-dur (2 for GRASP), and 17 in F-both. An unstructured mixture head needs about as many components as there are combinations of segment length and upcoming action in a chunk. A head that factorises the two would need far fewer (not tested).

**Does the barrier table predict Dataset E's failures?** The closed-form code was run on E's orders, using two Gaussian stand-ins for E's law.
- **It ranks them correctly:**
  - the order that commits a transition before the action it prepares (block_seg) fails, and the others do not (predicted 0.67–0.79 against ≤ 0.004);
  - the first chunk fails most;
  - J-core fails more than F-core.
- **It under-predicts their size:** the prediction is below the measurement in 15 of 16 chunk × stand-in pairs, by up to about 2.3× in later chunks.
- **Its step count N* (2 steps per block) is one doubling short:** E is near-clean at 4 steps per block, not 2.
- **Agreement within ±0.05 or ±30%:** 4 of 8 chunks with the better stand-in when 30% is of the measured value (as pre-registered here), 3 of 8 under P-F4's own rule (30% of the prediction).
- **So,** on laws it was not built for, it is a ranking tool, not a calibrated predictor.

**The learned arm was skipped:** its code (spec §13) does not exist yet.

Numbers: `EXP-20261210-F-PREMEETING` in the research log.

## Second round of follow-ups (preliminary, 10 Dec; they change nothing above)

**How many components does a mixture head need? (top-K at K = 8 and 16)**
- **F-dur needs between 5 and 8.** K = 8 is at the floor on all four measures (score, timing, both decision TVs) at both budgets, and drops essentially nothing (2–4 × 10⁻⁵ of the posterior per call). K = 4 still gets timing wrong.
- **F-both needs about 17, the number of modes in its first chunk.**
  - K = 8 fails clearly on all four measures.
  - K = 16 is at the floor at 9 calls. At 14 calls timing is just outside it (z 2.8), and the score sits on the line.
  - K = 16 drops one light short-segment mode, so P(first segment short) becomes 0.487 instead of 0.5. That small bias is real, but at 4,000 rows the test barely has the power to see it: an exact sampler also reached z 2.5–3.2 in these tables. So K = 16 sits at the edge of the floor rather than clearly outside it.
- **Read the 14-call cells.** At 9 calls each block gets one call, at t = 1, where many modes weigh exactly the same, and the random tie-break rotates the winner from row to row. A learned head that picks the same winner every time would not get that help.
- **Why an unstructured head loses timing first:** in F-both's first chunk the long-segment branch has 4 modes of 1/8 each, while the short branch has 12 modes of 1/32 (plus one of 1/8). Keeping "the k heaviest" therefore drains the short branch first.

**Do the uncommitted samplers stay near the floor beyond the score? Mostly yes.**
- The exact draws are at the floor on timing in 8 of 8 checks, and on decisions in 32 of 32.
- The open loop is at the floor on timing in 8 of 8 checks and on both decision measures in 13 of 16 cells. The one clear exception is F-both's joint open loop at the high budget, whose action TV is 3.5 SD above the floor. The same sampler at the lower budget is clean, and the cause is not established (one seed).

**Does a non-Gaussianity measure predict better than the barrier's information measure?** No. The measure is the distance (TV) between each chunk's exact law and the moment-matched Gaussian.
- **Under E's choice tilt it predicts a cost that is not there:** 0.10–0.12 in block_dec's first block, where the sampler is exact. The cause is the Gaussian stand-in for the tilted law: the true law of that block is one Gaussian, but the stand-in's mixture is not.
- **It ranks E's failures like the earlier readout:** the same order fails, the first chunk fails most, and the later chunks come in the same (partly wrong) order. It loses one detail the earlier readout got right: F-core's first chunk fails slightly more than J-core's.
- **It over-predicts their size:** 8 of 8 chunks, by 1.3–3.1×, where the earlier readout under-predicted by up to 2.3×.
- **On F:**
  - It keeps the 97% against 96% cell only by saturating (99.9% against 95.6%).
  - It fails the control with close modes (93% predicted, 25% measured).
  - Per chunk it meets the ±0.05 / 30% rule in 6 of 15 chunks, against 9 of 15 for the earlier readout.
- **Why:** it counts every mismatch with the Gaussian, including blends close to the modes that the out-of-support test does not flag. So it is an upper bound, not a calibrated prediction. The earlier readout (b1_fail) stays the better one.

**A structured head (segment length and actions as separate factors)**
- **First try (B1S):** it needed all action values to reach the floor. That result measures a flaw in the rung, not the head's needs.
  - When actions are truncated inside the short-segment branch, renormalising all kept weights together hands that branch's mass to the long one: P(first segment short) drops to 0.26–0.41.
  - Ranking the next-but-one action across all branches lets the single-child GRASP → PLACE mode win a slot, which biases the decisions.
- **Branch-wise version (B1T):** each factor is truncated inside its branch, and the branch keeps its mass, as an autoregressive head would. Both segment-length values are kept; ka action values are kept per node.
  - The large timing failures are gone: the worst is z 2.8, against up to 36 before.
  - **Decisions do not improve steadily with ka.**
    - Keeping 1 or 3 action values is clearly biased (at 14 calls, z 30 and z 7).
    - Keeping 2 passes the floor, but only just: inside by less than one row's worth.
    - Keeping all 4 is the exact sampler.
  - **Why 3 is worse than 2 (Gemini's geometric argument, checked against a one-call measurement):** GRASP's mode sits at the centre of the other three actions, so it can never be the least likely one. Dropping one value of four therefore always keeps GRASP, and its share grows. With two of four, the biases cancel to first order, which leaves a small real bias (A₂ TV 0.014 at the second call).
  - **What is dropped matters more than how much.** Only keeping every action value is unbiased; whether two values reliably reach the floor needs more rows or seeds than one 4,000-row cell. No saving in components over the unstructured head is shown: the branch-wise head with two values keeps up to 14 components in a call.

Numbers: `EXP-20261210-F-PREMEETING-2` and `EXP-20261210-F-STRUCTURED-BRANCH` in the research log.

---

## What F looks like, and how it differs from E (figures, 11 Dec)

These figures explain the dataset; they add no result. They are drawn from the generator and from closed-form Gaussian conditioning, except the call-by-call figure, which records real oracle runs.

### How F differs from E

![How Dataset F differs from Dataset E](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_vs_e.png)

*F keeps E's actions, grammar (142 plans), dynamics, targets and amounts, under E's open law (choices uniform, so the law is an exact Gaussian mixture). It changes three things, each with a control:*
- **Hidden timing (F-dur).** In E every act lasts 6 steps, so each switch falls exactly on a chunk boundary. In F, acts 1–3 last 4 or 8 steps at random. The length is never a token, so a switch can fall inside a chunk at a time the sampler has to infer (left: the same plan and noise with acts of 6, 4 and 8 steps).
- **Anticipation two ahead (F-two).** In E the transition before an action aims at that action. In F it also leans towards the action after it: its target shifts by 0.125 in a direction set by that action (middle: the four possible last actions shift the end of the transition before action 3 by about 0.12; in E the four paths coincide).
- **Committed execution.** E's samplers generate the whole row before any of it is used. F executes fixed chunks in order and never changes an executed chunk, like a robot executing action chunks. The open loop (whole row, nothing committed) stays as the control.
- The time line has 82 steps (E: 72; the last transition is longer), cut into 5 fixed chunks. In the control, F-ctrl, every component equals E's open law exactly (a test).

### One row

![What a Dataset F row looks like](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_rows.png)

*(a) Five time lines against the fixed chunks. In the control (E's time line) each chunk ends exactly where an act ends; with acts of 4 or 8 steps the ends move. (b) One plan and one noise draw under all eight act-length rows: the motion is the same, shifted in time. (c) One row in the plane, coloured by phase.*

### Noising

![Forward noising of one F-both row](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_noising.png)

*The continuous tokens are noised with the cosine schedule and the actions are masked with probability t, as in E. The act lengths are not tokens, so nothing noises them: the denoiser has to read them from the motion.*

### What each sampler shows the denoiser

![Noise time of every token at every call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_schedules.png)

*At the low budget (14–15 calls per row). Plan-first decides all four actions, then generates each chunk in two calls; decide-per-block decides the next action just before its chunk; the receding horizon generates two chunks and keeps the first; the open loop denoises the whole row together. In the three committed arms a finished chunk is executed and never noised again.*

### Why one Gaussian per call fails when timing is hidden

![One chunk's exact law against one moment-matched Gaussian](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_one_chunk.png)

*The first call on chunk 1 of one F-both row, with chunk 0 executed and the whole plan known. Chunk 0 already shows that act 1 lasted 4 steps; whether act 2 lasts 4 or 8 steps is still open, so the chunk's exact law has two branches of 1/2 each (left). One moment-matched Gaussian, the cheap fixes' step, blends them: 90% of its draws are out of support, against 0.07% of exact draws (right). In E and F's control this chunk has one branch, and one Gaussian is exact there. The real oracle gives the same law. At this F-both context (job 1304711, 4,000 copies) its mean estimate equals the closed form to 4e-9; its one-Gaussian draws match the closed-form mean and covariance (largest mean gap 0.03 SD, covariance gap 3%) and 91.2% fall out of support (closed form 91.4%); its exact draws match the same moments and 0.2% fall out of support.*

### How a row is denoised

![Committed and open-loop runs, call by call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig_f_denoising.png)

*Real oracle runs on F-both at the low budget (14 calls per row), all from the same start noise (job 1304711). In the committed runs the actions come first (plan-first: all four in calls 1–4; decide-per-block: each just before its chunk), then each chunk takes two calls and is executed; executed steps (black) never change. The open loop denoises the whole row together and uses none of it until the end. The rows were chosen by outcome, as the figure says: of the 4 traced rows, 3 of plan-first's and 2 of decide-per-block's one-Gaussian rows end out of support, and none of the exact-draw or open-loop rows do (the grid's rates: 48%, 66%, 0.2% and 0.4%). A single row shows the process rather than the failure; the failure itself is the blend in the one-chunk figure above.*

> End of the document.
