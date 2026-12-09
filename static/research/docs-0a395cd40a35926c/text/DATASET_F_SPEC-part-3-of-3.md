> Plain text version of "Dataset F Specification: committed chunked generation with misaligned switches and two-ahead anticipation", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_F_SPEC.html)

## 15. Limits

- **Open law only.** There is no state-dependent choice and no law-J tilt, so the dispersion-to-decision drift (`FINDING-20261209-E-BRIDGE`) cannot appear at the oracle level here. It belongs to the learned arms or to a later F-J variant (GHK across 1,136 components; about 5–10× the cost per call).
- **Timing is stylised:** two act lengths per segment, independent of the plan. A continuum of timings would make the timing mixture closer to unimodal.
- **The two-ahead coupling is one mechanism:** an additive, asymmetric approach-side offset, with κ\* = 0.125 by the closed-form rule and capped at 0.20.
  - Its closest pair of modes is 7.5 SD apart on the whole-chunk conditional metric. E's one-ahead pairs measure several times that on the same metric (about 47 for REACH–PUSH). So F's two-ahead anticipation is milder than E's one-ahead.
  - Its blends sit below the χ² flags' power (Δ ≈ 13 per chunk). They show in plan_tv, the decision metrics, amb and maha_excess, not in oos (§9).
  - The design also favours the fixes in F-two and F-both (§11, review R5).
- **No late-arriving information** (deferred by the user). With it, no order could decide first, and the right answer may be a hedging mixture.
- **Narrow method families:** one window size (W = 2) for receding-horizon replanning; one grid family (ρ ∈ {0.5, 1, 2}); stochastic DDPM only (E's convention). E's caveat about deterministic solvers applies.
- **Plan TV at 142 plans** has a detection limit of about 0.07 at n = 4,000 (§9). Smaller plan distortions count as matches. The report-only decision metrics (§9) see distortions of about 0.01–0.02 in the position and pair marginals, so the verdict note can say when a match on L hides a decision-level gap.
- **Oracle level only:** a SHRINK verdict here does not rule out revision for learned networks, whose plan heads and motion are not exact.

## 16. Open points (settled by the user, 9 Dec)

1. **K3's control:** open-loop whole-row generation (E's whole-row samplers), as written.
2. **The kill rule's quantifier:** binding = "in every variant, at least one of block_dec, plan_seq-C and RH matches revision". The stricter "one fix matches in every variant" is reported.
3. **plan_seq and timing:** plan_seq decides the actions only. B2c, which decides plan and timing first, is the timing-first reference.

## 17. Code plan (after approval; new files only)

- `configs/dataset_f_config.py`: settings, κ grid, act lengths, time and chunk grid, seeds.
- `datasets/dataset_f.py`: the rollout with variable act lengths and the two-ahead offset, reusing E's target and dynamics helpers by import (E's module-private helpers are imported with a lint exemption; no E file changes); affine maps, the component table, Mahalanobis scoring, pools.
- `samplers/oracle_samplers_f.py`: F's layout, `DatasetFOracle` with the vectorised B1.
- `samplers/sequence_samplers_f.py`: the committed protocol, receding windows, grammar-masked unmasking and every §7 arm, as a subclass of `SequenceSamplerE`.
- `evaluation/sequence_metrics_f.py`: L, the χ² criteria, floors, d_null, delta-method SEs.
- `evaluation/closed_form_f.py`: §10.
- `scripts/run_dataset_f_setup.py`, `run_dataset_f_barrier.py`, `run_dataset_f_grid.py` (pilot and main grid), `scripts/dataset_f_verdicts.py` (torch-free, local), the `scripts/submit_f_*.sh` job scripts, and `scripts/soc_push_dataset_f.sh` / `soc_pull_dataset_f.sh` (the push includes E's imported files).
- `tests/test_dataset_f.py`, `tests/test_oracle_f.py`, `tests/test_samplers_f.py`, `tests/test_metrics_f.py`.

## 18. Schedule (the user's order of work)

1. Spec and predictions: approved by the user on 9 Dec (v2.2). One review of the v2.1/v2.2 changes before any code.
2. The three meeting figures (A, C, E) and the GO 0 status paragraph: by 11 Dec.
3. F code and tests, with a Gemini code review: 11–12 Dec.
4. Jobs 1–3 (setup, barrier, pilot): 12 Dec. Job 4 (grid): 12–13 Dec.
5. Verdict (Gemini debate) and a short story-style result note: 14 Dec, **hard stop at noon**. Whatever is verified is reported as preliminary; if the grid is incomplete, the spec and predicted numbers are reported alone.

## 19. Changes in v2 (Gemini round 1, all 14 findings accepted)

| Finding | Change |
|:--|:--|
| F1 revision-dec could not condition the chunk on the re-drawn action at M = 1 | revision is a sweep: re-noise, decide from the noised chunk, re-denoise given the decision; only chunks 0–2 (those followed by a decision) are revised |
| F2 RH's action commitment and window undefined; grammar violations | receding window defined; A_{c+1} committed with chunk c; grammar-masked unmasking in every joint step; revision-RH re-decides window actions one at a time |
| F3 κ rule measured (p − q, w) (blind while holding; swamped by REACH's amount noise) | separation on the whole chunk with its amounts; κ capped at 0.15 (raised to 0.20 in v2.1) |
| F4 row bootstrap inflates plan_tv | delta-method SEs; decisive cells at 4,000 rows; detection limit stated |
| F5 HFM's "current probability" of a revealed token is always 1 | confidence = the probability the token was drawn with |
| F6 oos_chunk underspecified; pooled and per-context quantiles mixed | χ² criteria with an exact null rate for rows and chunks, used in §9 and §10 alike |
| F7 the restart identity was over-applied | restricted to restarts without new information; commit delay reported |
| F8 time line arithmetic | corrected (§3) |
| F9 P-F10 ignored stopped rows; RH ranges too low | typ_row over valid rows; RH predicted higher; P-F11 added |
| F10 ranges too wide | point estimates, narrower ranges and a calibration readout |
| F11 compute and cell counts | pools reduced (no pool A needed); pilot made explicit (37 configurations); 9-call block_dec2 added; B2c budget stated; whole-row cells sharded |
| F12 barrier gaps | identical components merged; draws per context fixed; numerical, not analytic |
| F13 rule asymmetries and seeds | point and interval estimates named; one seed per cell |
| F14 statement precision | fixed in the statement |

**v2.1 (Claude, after the round-2 Gemini call failed on quota):** the two-ahead offsets became asymmetric (o(GRASP) = 0), because symmetric offsets would place a Gaussian blend at the centre and leave plan frequencies untouched; the κ grid and cap went to 0.20 with a desk estimate; the χ² criteria's power limit is stated; and a per-chunk ambiguity metric was added (report-only).

**v2.2 (the user's approval, 9 Dec, with three changes):**
1. Report-only decision metrics with their floors (§9): act_tv per position (5 categories) and pair_tv per adjacent pair (25 categories), with desk floors under π and the report-only prediction P-F12. L stays binding.
2. The v2.1 changes (asymmetric offsets, κ cap 0.20, ambiguity metric) are reviewed once before any code. If no reviewer is available, the result note says so.
3. The meaning of SHRINK and its follow-up are fixed before any run (§11) and copied into the verdict note ([`DATASET_F_GATE_NOTE.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_GATE_NOTE.md)).

The open points were settled as written (§16).

**v2.3: the one review before code (9 Dec).**
- **Reviewer:** Gemini's quota was exhausted (exit 3), so the review came from an independent Claude reviewer: a fresh subagent that was read-only and did not see the author's reasoning. It is the same model family, so it is not fully independent.
- **Result:** no blockers; 5 major and 5 minor findings. All were checked against the code and by small calculations, and all were accepted:

| Finding | Change |
|:--|:--|
| R1 (major) the κ desk estimate (42κ) was wrong; κ\* sat on a knife-edge; 7.5 is E's end-state metric, not F's | closed form √n·k·m·κ/σ_f; κ\* = 0.125; computed in F-two with a 10⁻⁶ tolerance; not reaching 7.5 at 0.20 is a code error; a §12 test; E's pairs reported on F's metric; §15 says F's two-ahead modes are closer than E's one-ahead |
| R2 (major) two closed-form desk numbers impossible or false | corrected before any data (I_c ≈ 1.386; ≤ 1.04 in one F-dur chunk); the frozen values are kept and scored |
| R3 (major) amb degenerate (prior split over irrelevant later actions) | posterior over merged components (distinct chunk laws) |
| R4 (major) P-F12 compared exact samples (plan_seq-C) and was two-sided | one-sided; restricted to block_dec and RH; plan_seq-C's decision metrics are a bug check; 65% |
| R5 (major) the design favours the fixes in F-two and F-both | disclosed in §11, §15 and the verdict note; veto cells listed separately; I_c by source in §10 |
| R6 (minor) amb gameable; its null not context-matched | context-matched null from exact draws; binomial SE; shown next to oos_chunk; maha_excess added (report-only) |
| R7 (minor) the verdict note overclaimed what SHRINK shows | gloss replaced; per variant, the matching fix and whether it is within floor |
| R8 (minor) power numbers off | chunk dimensions 96/82/82/82/80; 50% detection at Δ ≈ 13 (chunk) and 20 (row) |
| R9 (minor) three frozen P-Fs in tension with the predicted-values table | noted; both left frozen; the readout says which was right |
| R10 (minor) wording | offsets in C₀ and segments 1–2 only; review scope aligned |

- **Unchanged:** the binding rule (L, match/win, quantifier) and P-F0–P-F11.

> End of the document.
