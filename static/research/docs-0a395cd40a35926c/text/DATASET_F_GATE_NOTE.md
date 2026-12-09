> Plain text version of "Dataset F gate: result note", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_F_GATE_NOTE.html)

# Dataset F gate: result note

**Status (9 Dec 2026):** the sections under "Written before any run" were written before the grid and are unchanged. The Results section was added after the grid (job 1292514). The binding rules are in [`DATASET_F_SPEC.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-1-of-3.md) v2.2 (§9 metrics, §11 kill rule and predictions); the claim under test is in [`BLUEPRINT1_STATEMENT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/BLUEPRINT1_STATEMENT.md).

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

> End of the document.
