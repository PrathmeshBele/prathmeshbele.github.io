> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 8 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-7-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

### Continuous correlations and reverse trajectories

**Figure B7. A single-condition correlation diagnostic (EMA weights).** Reference and generated 32×32 correlations at β=0.5, ρ=1; parallel N=16, evaluation seed 11001, final step-35,000 asymmetric checkpoint. This is not a seed or sampler average. Source: central asymmetric run, Figure 15.

![B continuous correlation matrices and absolute differences](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig15_dataset_b_correlation_comparison.png)

**Figure B8. Reverse trajectories in a two-coordinate projection (EMA weights).** Central target; parallel and discrete-first cascade, both at N=16. This means NFE=16 for parallel and 32 for cascade, so the figure is not compute matched. The cascade’s coordinates are generated after its categories have been sampled. A two-dimensional projection cannot establish full 32-dimensional fidelity. Source: B Figure 18.

![B projected reverse trajectories](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig18_dataset_b_reverse_trajectories.png)


---

## Appendix D: Phase 3.0 predictions

The GO 0 predictions were written on 5 December, before any data was read; their scoring rules were fixed on 9 December, before any estimate was read. Source: Phase 3.0 report §9.

| Id | Prediction (shortened) | Result |
| --- | --- | --- |
| P-G0-1 | DP-DDIM-lead abs keeps < 0.8 at N = 100 on both tasks | **holds** (0.48, 0.52) |
| P-G0-2 | its primary cell is UNDER at 8, 10 and 16 on both tasks | **holds** |
| P-G0-3 | FM-Euler-u abs is GO on both tasks | **holds** |
| P-G0-4 | native keeps more than abs at N 16, and native is GO, on both tasks | **fails**: native keeps more (0.77 against 0.35 and 0.38), but Square native is UNCLEAR |
| P-G0-5 | z-scores keep more than DP's normaliser in all 4 action spaces, both tasks | **holds** (8 of 8) |
| P-G0-6 | step increments under z-scores keep ≥ 0.8 at N 16 on at least one task | **holds** (0.84, 0.85) |
| P-G0-7 | no solver/schedule warning fires | **fails** (§9.5) |
| P-G0-8 | Consistency Policy's teacher sampler over-disperses at some N in 8–16 | **fails**: R is 0.0008–0.005 (abs); its pinned code starts from unit noise instead of noise at σ_max = 80 |
| P-G0-9 | Square keeps less than Can (abs, N 16) | **fails** (0.38 against 0.35) |
| P-G0-10 | each MH group keeps more than its task's PH set | **fails** (1 of 6) |
| P-G0-11 | at least one Tier A GO on each task | **holds** |
| P-REP-0 | the one-step simulator check raises no mismatch flag | **holds** (rerun) |

**The other Phase 3.0 predictions.** Hold: P-ENV-1 and 2 (pinned code and environments), P-DATA-1 and 2 (demo counts and lengths), P-REP-1 and 2 (fresh observations; open-loop replay succeeds in at least 80% of PH demos), P-TOK-3 and 4 (MH regrasps more than PH; timing uncertainty in at least 10% of steps), P-D2-1 to 3 (second-domain audit). Fail: P-REP-3 (DP's first absolute action), P-TOK-1 and 2 (Square's subtask labels). Split: P-G0-0 (closed-form check passed, estimator check failed).

---

## Sources

Every number in this report comes from the documents below or from the research log entries they name.

- **Dataset A:** [A report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md): oracle sweep, derivations, and the corrected multi-seed raw/EMA evaluation (Table A2, Figure A2). The older archived Figure 9 shows different numbers and is not used.
- **Dataset B:** [B report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) (rewritten 29 November; the β = 1 values at 32 calls come from `outputs/dataset_b/raw_vs_ema_grid/asym_beta_1.0_rho_1.0/results.json`), with its [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-1-of-2.md). The raw-weight numbers come from an inference-only re-scoring of the saved checkpoints (`scripts/dataset_b_raw_vs_ema.py`; log `EXP-20261129-B-RAWEMA`). The earlier technical version is in `docs/archive/`.
- **Dataset C:** [C report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md): every C number except the floors in Table C4, which come from the archived technical version (`docs/archive/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22.md`). Figures C5 and C7 were replotted from that version's tables (C7 shows the parallel sampler's validity as 0.974, where the current report prints 0.976). Figures C2, C3, C4 and C6 are its Figures 37, 32, 33 and 32g. The C report's appendix describes the audits and the independent verification.
- **Literature (A–C):** Claude deep research and Neon deep research. The variance numbers in §2.3 come from a closed-form calculation with this project's schedule (B report §5.4); the "missing term added back" row comes from the [D plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md).
- **Dataset D:** [D report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_MILESTONE_REPORT.md) (all oracle-phase numbers), [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md), [data report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_DATA_REPORT.md) (Figures D1 and D2 are its Figures D2 and D5) and [plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md).
- **Dataset E:** [E report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) (every E number unless marked; Figures E1–E9 are its Figures E1, E6, E12, E14, E8, E16, E10, E11 and E20), with the [data](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_DATA_REPORT.md), [oracle-phase](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md) and [learned-phase](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md) reports, the [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md), the [problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md), the literature review and the [rollout gallery](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ROLLOUT_GALLERY-part-1-of-2.md) (Animations E-A and E-C are its J-core row 0 of kinds A and E).
- **Phase 3.0:** [Phase 3.0 report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-1-of-2.md) (verdicts, method, competitors, anticipation, predictions; Figures P3 and P4 are its Figures 4 and 5), the [meeting pack](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_MEETING_PACK.md) (Figures P1, P2 and P5 are its Figures 1, 2 and 3; Table P2; the lower-floor table, log `EXP-20261209-P3-FLOOR-EXPLORATORY`; the HDP check), the [3.1 budget request](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_1_BUDGET_REQUEST.md) and the [plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_PLAN-part-1-of-3.md). Log: `EXP-20261209-P3-GO0-VERDICTS`, `EXP-20261209-P3-BUILD-COMPARISON`, `EXP-20261209-P3-REPLAY-FRESH`.
- **Blueprint 1 and Dataset F:** [statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/BLUEPRINT1_STATEMENT.md), [F spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-1-of-3.md), [F gate note](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_GATE_NOTE.md) (verdict, cells, follow-ups; Figure F1), the barrier table `outputs/dataset_f/barrier_table.md`, and Table F1 from the log. Log: `EXP-20261209-F-GRID`, `REVIEW-20261209-F-VERDICT`, `EXP-20261210-F-PREMEETING`, `EXP-20261210-F-PREMEETING-2`, `EXP-20261210-F-STRUCTURED-BRANCH`.
- **Option 2:** [plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/OPTION2_PLAN.md) and log `EXP-20261210-OPT2-A1` (Table O1).
- **Meeting figures:** [16 December figures](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/MEETING_FIGURES_DEC16.md).

Figures keep their original numbers inside the images. This report uses A1–A4, B1–B8, C1–C7, D1–D2, E1–E9, P1–P5 and F1 for their role here. Figures in `assets/` were redrawn from reported numbers or illustrate the design; no figure shows a new experiment.

> End of the document.
