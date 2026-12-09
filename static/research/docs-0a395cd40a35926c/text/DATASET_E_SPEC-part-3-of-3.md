> Plain text version of "Dataset E Specification: Action Plans with Amounts and Anticipatory Motion", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_SPEC.html)

## 15. Amendments after Phase 2 (each logged in `RESEARCH_LOG.md`)

- **2026-11-26, `DEC-20261126-E-PHASE2C`** (after an external review; before any oracle-phase data):
  - **§7:** a sequential plan-first sampler (`plan_seq`) is the main plan-first. It spends H calls with motion unobserved, one action per call in order, then N continuous steps (NFE = H + N). The N + N plan-first stays as a secondary row.
  - **§7 and §10, P-E4:** methods are compared at matched calls per row, with every method on its natural grid. Headline comparisons are at block-AR's budgets (H + 1) N + H, and joint also runs at low budgets. The budget list is fixed with the Phase-3 predictions after the §11 N* analysis. P-E4's grid {4, …, 64} and its partial-cascade clause are superseded.
  - **§4 (lean set):** open-loop is added as the control where actions ignore the state.
  - **§6:** B2c is built (P-E5 needs it); B1 and B2c-f are not. B2c is a moment-matched rung, exact only without the choice tilt, so it is tested but not gated.
  - **§8 gate:** new code paths are gated as their own families; the passing 2b cells are not re-run.
  - **§11:** items 1–2 run first, with N* from a two-mode Gaussian surrogate of segment-aligned block-AR's B0 block (a stated approximation). Items 3–5 follow before the predictions.
- **2026-11-26, `PLAN-20261126-E-ORACLE`** (FINAL before any oracle-phase data): replaces §10's oracle-phase predictions (P-E1 to P-E7 and the exactness check X). Verdicts: `EXP-20261126-E-ORACLE`.
- **2026-11-26, `DEC-20261126-E-PHASE4`:** Phase 4 with a covariance head as a main arm (option b); step 4.0 builds B1 (§6) and structured approximations before any GPU time. Superseded by the next entry.
- **2026-11-28, `DEC-20261128-E-SCOPE`** (Phase 4 re-scoped to diagnosis):
  - **§9:** no covariance head is designed as a main arm. The learned phase trains the mean model (MSE + CE) and reads two existing fixes from it: the Analytic-DPM scalar (no extra training) and one stop-gradient diagonal residual-variance head. Both are labelled by their targets, not as reproductions (`LIT-20261128-E-VARIANCE`).
  - **§10:** H-E1 is restated in E's metrics before any learned data; H-E2 and H-E4 are kept; H-E3 is dropped (no τ variation or context-noise arms in the lean scope; block_dec calibration is exact by construction for exact oracles).
  - **§6:** B1 is built. Drawn variants: B1, B1-iso, B1-diag, B1-lr<r>, B1-act and B1-adpm (Analytic-DPM generalised to per-token noise times). Closed-form-only shapes: inc, law, blk, prec, plan and the autoregressive ar<b>[a]. Step-4.0b predictions: `PLAN-20261128-E-STEP4B`.
  - Corrections to earlier entries: `FIX-20261128-E-LOG`.
- **2026-11-28, `EXP-20261128-E-STEP4B` and `DEC-20261128-E-STAGE3`:**
  - **Stage 1 done:** all seven predictions hold.
  - **Stage-3 arms confirmed:** mean, Analytic-DPM from the network, and the stop-gradient diagonal head, all from one network per setting.
  - **Samplers:** block_seg is added to the learned phase's samplers.
  - **Spec updates:**
    - §6 lists the B1 family;
    - §9 is rewritten to the stage-3 code (`IMPL-20261128-E-PROFILE`);
    - §10's learned-phase hypotheses are restated in directions; numbers come with the stage-3 plan;
    - §12 status.
  - **Oracle-phase report:** [`DATASET_E_ORACLE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md).
- **2026-11-28, `DEC-20261128-E-LEARNED-CHOICES` … `AMEND-20261128-E-LEARNED-EVAL`** (stage 3; amendment written after the main runs were submitted, before any learned sampling):
  - **§10:** the binding learned-phase rules and their departures from §10's text are listed under §10 and in the amendment.
  - **§10, H-E2:** matched-n contrast on both mean arms; thresholds re-derived from oracle B0's matched contrast (`EXP-20261128-E-H2-B0`).
  - **§10, existing-fix arms:** a testability rule for the calibration clause.
  - **Report-only:** a training-adequacy flag.
- **2026-11-30 to 12-01, uniform action noise (`PLAN-20261130-E-UNIFORM`, `PLAN-20261130-E-UNIFORM-FULL`, `AMEND-20261201-E-UNIFORM-NA`, `EXP-20261201-E-UNIFORM-FULL`):**
  - **Extension:** a second discrete kernel, `kernel="uniform"`, in the oracle, the samplers, training and the learned adapter, beside the default masking ("absorbing") kernel. A corrupted action becomes a random action, with $q(a_t \mid a_0) = (1-p)\mathbf 1[a_t = a_0] + p/5$ and $p = 1 - (1-t)^\gamma$. The network gets $p$ per action. The masking code paths and their random streams are unchanged (tested bitwise).
  - **Run:** the full oracle grid and six retrained networks under uniform noise, compared cell by cell with a pre-registered equivalence rule.
  - **Result:** E's findings hold under both kernels. They differ only for joint and plan_first at N up to about 12. Details: [milestone report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) §9, [oracle report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) §9, [learned report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md) §11.
- **2026-12-02, `PLAN-20261201-E-UNIFORM-CONFIRM` (+ `-R1`, `-R2`) and `EXP-20261202-E-UNIFORM-CONFIRM`:**
  - **Run:** a confirmation of the one borderline kernel effect, with 10,000 fresh rows per plan_first oracle cell, all four settings, N = 4–22.
  - **Result:** the uniform advantage at moderate N is real but small (J-no-anticipation 1.3 points, F-core 0.6) and reversed in J-core and open-loop.
  - **Code:** opt-in `DatasetEOracle(unobserved_chunk=...)` (the default is unchanged), used only by that run.

> End of the document.
