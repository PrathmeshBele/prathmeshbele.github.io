> Plain text version of "Advisor meeting, 16 Dec: three figures and the GO 0 status", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/MEETING_FIGURES_DEC16.html)

# Advisor meeting, 16 Dec: three figures and the GO 0 status

Three results so far, one figure each, and where the real-data check (GO 0) stands. Every number below is copied from the dataset reports named under each figure; nothing is new.

---

## Dataset A: deciding the category before the position fixes the one-step failure

![A: pairing agreement and coordinate error against reverse steps](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/a_corrected_step_results.png)

**What it shows:**
- With one reverse step, drawing the category and the position independently gives chance agreement (about 50%), even with exact marginals.
- With four or more steps, both the exact factorized sampler and the learned model recover the pairing. The learned model reaches 97.5% at 4 steps and 99.96% at 16.
- Deciding the category first (the chain rule) is exact at one step (A report).

**What it does not show:** recovery of the whole joint density. At 64 steps the learned model's coordinate error is 0.059, against an exact-data floor of 0.035 (right panel).

**Source:**
- Figure: [`docs/DATASET_A_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md), raw weights, 12 runs per budget.
- Table: the discussion brief, Table A2.

---

## Dataset C: the averaged step collapses the geometry; at matched cost, the order of generation decides the ranking

![C: exact mean-step validity against steps, and learned validity at matched network calls](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_results_exact_vs_learned.png)

**What it shows:**
- **Left, exact mean step:** no graph is valid at one or two steps, and the hardest graph needs about 16. Drawing from the exact posterior instead of averaging is valid at every step count. So the failure is the averaged step, not the network.
- **Right, learned model at the same number of network calls:**
  - Up to 32 calls, parallel sampling is best.
  - At 64 calls, graph-first is slightly ahead: validity 0.978 against 0.974.
  - At 128 calls, deciding the graph first is clearly best. Its structure TV is 0.017, near the 0.015 floor, and it beats parallel in all 9 seed pairs.

**Source:** [`docs/DATASET_C_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md) §6.1 and §7.3.

---

## Dataset E: one step per block, with the transition drawn before the next action, collapses the plans

![E: plan shares in J-core with one step per block](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig77_plan_collapse.png)

**What it shows** (J-core, one denoiser step per block):
- The law spreads its rows over many plans.
- **The exact mean step (B0)** puts 95% of rows on one plan when each transition is drawn before the action it prepares for (block_seg). Its plan TV is 0.94.
- **One exact Gaussian per call (B1)** spreads the rows, but onto the wrong plans.
- **Drawing the plan before the motion (B2c)** matches the law.
- **The trained network:**
  - In block_seg it collapses the same way: 81% of rows on one plan, plan TV 0.89–0.92 over three seeds.
  - When each transition follows its action (block_dec), it does not collapse. Its plans still drift from the law's (plan TV 0.51–0.52), because one step per block gives motion too smooth to decide from.

**Source:** [`docs/DATASET_E_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md), Figure E8 and §5.2–§5.3.

**The thread that runs through A, C and E:**
- A few-step sampler that averages fails where a decision and the continuous values depend on each other.
- Deciding first, or drawing instead of averaging, removes the failure in the exact oracles.
- Dataset F (the Blueprint 1 gate, in progress) asks whether that is still enough when executed chunks are frozen, segment switches fall inside chunks, and motion anticipates a choice two blocks ahead.

---

## GO 0 status (real robot data, Robomimic Can and Square)

*Status as of the evening of 9 Dec, from the research log. The full story is in [`docs/PHASE3_0_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-1-of-2.md).*

**What GO 0 asks.** Before any policy is trained, GO 0 asks one question of the closed-form theory: do the deployed few-step samplers lose clearly more of the real demonstrations' fine motion variability than they would lose on unstructured motion at the same scale? The samplers are Diffusion Policy's DDIM at 8, 10 and 16 calls, and flow Euler at 4 and 10.
- If no main arm crosses that line on either task, the dispersion thread closes as a write-up.
- If one does on Can, a capped follow-up on Can runs, with real policies (GO 1 and GO 2). Its downstream-cost test decides.

These branches were fixed before any GO 0 number was read.

**How it was run:**
- **Data and replay audit:** Can gets subtask tokens. Square falls back to gripper open/close segments, because its subtask labels were unreliable.
- **Estimator: waived, with a stated cost.** The estimator failed its recovery test on synthetic demonstrations, so the test was waived with a one-sided reading:
  - a GO verdict can be trusted;
  - a NO-GO verdict is weak, and binds only with at least 100 demonstrations and no bias flags.
- **Compute:** GPUs. Two card types (A100 80 GB and H100 NVL) agree at the level of every verdict.
- **Production:** all 16 runs finished (8 data sets × 2 builds) and were checksum-verified. The verdict rules were frozen before any production number was opened.

**Result: GO. 7 of the 8 binding verdicts are GO; the eighth (Square, delta actions, DP's DDIM) is UNCLEAR.**
- **Absolute actions (DP's own action space): a large, consistent loss.**
  - At its deployed 8–16 calls, DP's DDIM keeps 29–38% of the demonstrations' step-to-step variance. That is 40–45% of what it keeps of structure-free noise at the data's own scale (excess ratio E 0.40–0.45; E = 1 means no excess loss). Flow Euler at 4 and 10 calls keeps 3–13% (E 0.07–0.17).
  - This repeats in all 6 mixed-quality demonstration groups (report-only).
  - **Caveat:** most of DDIM's loss is not about few steps. It keeps only 48–52% even at 100 calls, because its smallest noise level is larger than the tiny step-to-step changes of absolute targets. Flow Euler's loss is mostly a few-step loss.
- **Delta actions: a small loss.** The GOs rest on one or two phase-0 position cells near the line. With z-score normalisation instead of DP's (report-only), DDIM's delta verdict becomes NO-GO on both tasks.
- **Can a cheaper fix avoid it?** For delta actions, a different time grid alone removes the loss. For absolute actions, no schedule or solver tested removes it. Heun "passes" only by inflating the variance, which the rule as written counts as no loss.
- **Robustness:** keeping each demonstration's first chunk changes no binding verdict. The clean build is the cautious one.

**What follows (fixed before GO 0 was read): branch (b).**
- A capped follow-up on Can with Diffusion Policy: train real policies (GO 1), then test the downstream cost (GO 2), plus a Heun/DPM-Solver gate. In delta actions it must include the time-grid competitors.
- The cap is about 3 weeks. **GO 2 decides: if it fails, the thread closes.** The method stage needs separate approval.

**Review:** the verdicts are mechanical outputs of the frozen script. Two attempts at a Gemini debate on the reading failed (a timeout, then a network error).

---

**Sources:** for the A, C and E figures, the reports named above. For the GO 0 status, the research log entries:
- `DEC-20261207-P3-G0EST-GATE` (the waiver);
- `PLAN-20261209-P3-VERDICTS` FINAL (the frozen verdict rules);
- `EXP-20261209-P3-GO0-VERDICTS` and its update (the verdicts, warnings, MH groups);
- `EXP-20261209-P3-BUILD-COMPARISON` (first-chunk build);
- `DOC-20261209-P3-REPORT` (the report, with the noise-floor reading);
- `PREREG-20261209-AFTER-GO0` (the branches).

> End of the document.
