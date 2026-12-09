> Plain text version of "Dataset F Specification: committed chunked generation with misaligned switches and two-ahead anticipation", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_F_SPEC.html)

## 9. Metrics

All scoring is against the exact law. Rows are in data units.
- **plan_tv:** ½ Σ_a |f̂(a) − π(a)| over valid rows, against the exact plan probabilities π (§5).
- **oos_row:** a row is out of support if it is stopped, or if its smallest Mahalanobis distance to the components of its own plan, min_k (x − μ_k)ᵀ Σ_k⁻¹ (x − μ_k), exceeds the 99.9% quantile of χ² with 422 degrees of freedom.
  - A law row exceeds that quantile for its own component with probability 0.001 exactly, so the null rate is at most 0.1% in every context. No reference pool is needed.
  - The criterion flags rows that lie between components (blends) and rows far from all of them.
  - E's pooled log-density version (below the 0.1% quantile of law rows' log densities) is reported too, for continuity with E.
  - **Power, stated before any data:** a blend between two modes Δ SD apart raises a chunk's Mahalanobis distance by about (Δ/2)².
    - The chunk dimensions are d_c = 96, 82, 82, 82 and 80: chunk 0 holds S and U₁; chunk 4 has no amount.
    - The 99.9% χ² threshold sits 44.8–48.6 above d_c for a chunk and 95.5 above 422 for the row.
    - So a blend is flagged half the time only when Δ ≈ 13 (one chunk) or Δ ≈ 20 (whole row). Blends with smaller Δ are rarely flagged on their own. Such blends count in L through plan_tv when they move decisions, and they appear in the ambiguity metric below. E's one-ahead modes are 7.5–22 SD apart, and K1's timing modes (a 4-step shift of a 0.3–1.25 move) are far apart, so those blends are flagged.
- **Primary: L = plan_tv + oos_row.**
- **Reported, not decisive:**
  - typ_row: the share of valid rows whose smallest Mahalanobis distance is below the 0.1% quantile of χ²₄₂₂ (too typical, as with B0's missing motion noise);
  - **oos_chunk(c):** take the chunk's coordinates, with the amounts committed with it. Condition on the executed past (S, chunks before c, the amounts committed before) and on the row's actions A₁ … A_{c+1}. The chunk's law is then a mixture over the consistent components (later actions × act lengths; weights above 10⁻¹²). The chunk is out of support if its smallest conditional Mahalanobis distance to those components exceeds χ²_{d_c, 0.999}, where d_c is the chunk's dimension. The null rate is at most 0.1% per chunk. It is reported per chunk and as "any chunk", and §10 uses the same criterion;
  - **amb(c):** the share of committed chunks whose posterior over their **merged** components has its largest weight below 0.9. The posterior is taken given the chunk and its past, as in oos_chunk. Merged components are the distinct chunk laws: components that differ only in actions or act lengths the chunk does not depend on are merged, as in §10. Without merging, the prior split over irrelevant later actions would make amb = 1 for every row.
    - **Null:** it is context-matched. One exact draw of the chunk from each committed context's mixture gives the share expected with the arm's own pasts. amb is reported as the arm's share minus that null share, with a binomial SE.
    - amb is always shown next to oos_chunk, because a chunk far from every mode (for example B0's blend mean) can still get a confident posterior.
  - **maha_excess(c)** (report-only): the mean over committed chunks of the smallest conditional Mahalanobis distance, minus the same mean for the context-matched exact draws. Its SD is about √(2 d_c / n) ≈ 0.2 at n = 4,000, so it sees blends whose χ² flag does not fire;
  - viol (zero by construction with grammar-masked unmasking; reported as a check);
  - **decision metrics** (added at the user's approval; report-only, L stays binding). Both are taken over the cell's valid rows and scored against the exact law's marginals, which follow from π:
    - **act_tv(h):** for each action position h = 1–4, ½ Σ_k |f̂_h(k) − π_h(k)| over the 5 action categories. Also reported as act_tv max, the largest of the four;
    - **pair_tv(h, h+1):** for each adjacent pair h = 1–3, ½ Σ |f̂ − π| over the 25 ordered pairs (A_h, A_{h+1}). Grammar-impossible pairs have π = 0; with grammar-masked unmasking they also have f̂ = 0. Also reported as pair_tv max;
    - **floors:** the same procedure as L's, from pool B at the cell's n (L₀ = median, q95, d_null; below). An arm is within floor on a decision metric if its excess is at most q95. A fix and a revision arm are compared on each decision metric one-sidedly: the fix's gap is fix − revision, against the margin max(d_null of that metric, 0.01). plan_seq-C draws its plan from the exact prior before any motion, so its decision metrics are exact by construction and serve as a bug check (within q95). None of this enters the verdict;
    - **desk floors under π** (multinomial simulation of exact plan frequencies, 4,000 draws). The law's position marginals are (¼, ¼, ¼, ¼, 0) at h = 1, then PLACE 0.25, 0.1875 and 0.2031 at h = 2–4, with the other four actions equal. Adjacent pairs have 13, 17 and 17 possible categories:

      | Metric | Median at n = 2,000 | q95 | d_null | Median at n = 4,000 | q95 | d_null |
      |:--|:--|:--|:--|:--|:--|:--|
      | plan_tv | 0.099 | 0.011 | 0.018 | 0.070 | 0.008 | 0.013 |
      | act_tv(h), h = 1 / 2–4 | 0.015 / 0.017 | 0.012 | 0.018 | 0.011 / 0.012 | 0.009 | 0.013 |
      | act_tv max | 0.023 | 0.011 | 0.016 | 0.017 | 0.008 | 0.012 |
      | pair_tv, h = 1 / 2–3 | 0.030 / 0.035 | 0.012 | 0.018 | 0.021 / 0.024 | 0.008 | 0.013 |
      | pair_tv max | 0.038 | 0.010 | 0.016 | 0.027 | 0.007 | 0.012 |

    - **Why:** they see plan distortions of a few percent that plan_tv's detection limit of about 0.07 hides (below). A match on L with a decision-metric gap is listed in the verdict note.
  - timing TV: TV of the posterior-mode act lengths against π(d);
  - calls per row, commit delay and wall clock per row.
- **Rows per cell:** 4,000 for the decisive cells (the kill set and both revision arms, every setting, both budgets); 2,000 for the others.
- **Pool B** (per setting, F's own seed stream, never shared with E): 100,000 law rows for floors, nulls and checks of the null rates. A stats stream of 100,000 rows sets the standardiser.
- **Floors at the cell's n:**
  - L₀ = the median of L over 200 subsamples of pool B;
  - q95 = the 95th percentile of L − L₀;
  - d_null = the 95th percentile of |L(B_i) − L(B_j)| over 200 pairs of disjoint subsamples.
  - Desk estimate under π: plan_tv of exact rows ≈ 0.099 (SD ≈ 0.007) at n = 2,000 and ≈ 0.070 (SD ≈ 0.005) at n = 4,000. So d_null ≈ 0.019 and 0.013, and δ = 0.02 at both.
- **Standard error of L for one cell:** SE² = SE_plan² + oos_row (1 − oos_row) / n. SE_plan is the delta-method SD of plan_tv on the cell's own frequencies, ½ √((1 − (Σ_a s_a f̂_a)²) / n) with s_a = sign(f̂_a − π_a), and is never below pool B's null SD at the same n. Near the law this SD is conservative (about 0.011 at n = 2,000, against the true 0.007).
  - A row bootstrap is not used: resampling rows adds a second multinomial draw to f̂ and inflates plan_tv by about √2 when the arm is spread across plans.
- **Detection limit, stated before any data:** at n = 4,000, exact rows already have plan_tv ≈ 0.07. A true plan deviation below about 0.07 in TV can hide in that noise. This biases the gate towards "match", that is, against the thesis surviving: a SURVIVES verdict cannot come from this bias, but a SHRINK verdict can be partly caused by it.

## 10. Closed-form barrier (before the grid)

Computed from the closed-form law per setting, for the orders lookahead-0 (A_{c+1} decided after chunk c; E's block_seg analogue and the positive control), block_dec, block_dec2 and plan_seq-C:
- **Contexts:** 2,000 law rows from a barrier stream. The context of chunk c is everything the order has fixed before it: S, the executed chunks, committed amounts and decided actions, taken from the row (prefixes of law rows are exact draws of the context).
- **The chunk's law given its context** is a Gaussian mixture over the *unresolved set*: the undecided actions it depends on and the act lengths that its clean past does not fix. Each component is exact, by Gaussian conditioning on the past; the weights are π × evidence. Components that give the chunk the same law are merged.
- **Quantities per order and chunk:**
  1. the share of contexts with more than one distinct live component (weight above 10⁻⁶);
  2. I_c = I(chunk; component | context) in nats (Monte Carlo, 64 draws per context, exact densities). I_c = 0 means one Gaussian per call is exact for that chunk;
  3. one-call B1 (N = 1): the share of 200 draws per context, from the moment-matched Gaussian, that fail the oos_chunk criterion (§9);
  4. **a lower bound for any single-Gaussian call**, whatever its mean and covariance: TV ≥ max over projections v of min over 1-D Gaussians g of TV(v·p, g). The projections are the Fisher directions of the component pairs with weight above 1% and distinct means. The bound uses 1-D quadrature and a 2-parameter search. It holds because a projection cannot increase TV, and a projected Gaussian is a 1-D Gaussian;
  5. the closest-pair Mahalanobis separation, and t*: the noise time at which a two-mode surrogate's posterior on the true component reaches 0.9 (E0-S style). This gives N*(ρ), the smallest N whose second grid point lies at or below t*.
- **Output:** a table by setting × order × chunk, with the single-Gaussian lower bound (item 4) next to I_c for every order ("what one Gaussian cannot do"), and a predicted one-call oos_chunk("any") per order, 1 − Π_c (1 − p_c), checked against the 9-call grid cells (P-F4).
- These are numerical, per-context barriers computed from the exact law. An analytic bound in terms of (I_c, separation) is writing work for RQ1, not part of the gate.
- **Expected by construction:** I = 0 and bound = 0 for block_dec, block_dec2 and plan_seq-C in F-ctrl, and for block_dec2 and plan_seq-C in F-two. In F-dur and F-both no order has I = 0 in every chunk, because no order decides the timing first.
- **I_c by source** (report-only): beside the full I_c, the table gives:
  - the timing part, I(chunk; act lengths | actions), with the actions held at the row's values;
  - the action part, I(chunk; actions | act lengths), with the act lengths held at the row's values.

  In F-both, the action part is split further into one-ahead (A_{c+1}) and offset (A_{c+2}) contributions. Together these say which source the remaining barrier of each order comes from.

## 11. Predictions and the kill rule (frozen before any run)

### Kill rule, operational
- **Cells:** setting × budget × kernel, each with its own seed derived from (setting, arm, budget, kernel). Cells are independent samples.
- **δ = max(d_null at the cell's n, 0.02).** SE_diff = √(SE_f² + SE_r²) (§9).
- **Within floor** (one arm): L − L₀ ≤ q95.
- **Match** (fix f against revision r): L_f − L_r ≤ δ (point estimate).
- **Revision wins against f:** L_f − L_r − δ > 1.96 SE_diff.
- Otherwise the pair is **unresolved**.
- **Revision worse than f:** L_r − L_f > δ (point estimate).
- **Per variant and budget:**
  - *matched* if some f ∈ {block_dec, plan_seq-C, RH} matches;
  - *revision wins* if it wins against all three;
  - otherwise *unresolved*.
- **Verdict, with B1:**
  - **SHRINK:** matched in every structural variant (F-ctrl, F-dur, F-two, F-both, committed) at both budgets.
  - **SURVIVES (oracle level):** revision wins in at least one structural variant at both budgets, and in no variant and budget is revision worse than the best kill-set fix.
  - **PARTIAL:** anything else. It goes to the user with the cells.
- **Reported alongside:**
  - the stricter reading "one fix matches in every variant";
  - the per-fix tables;
  - B0 cells, scored by the same rules and labelled exploratory.
- **Reading rule for timing:** if revision wins only in F-dur or F-both, the verdict note says that deciding the timing first (B2c) is exact, so what survives is "when timing is not a token".
- **The quantifier and plan_seq (settled by the user, 9 Dec):** the binding reading is "in every variant, at least one fix matches"; the stricter "one fix matches in every variant" is reported beside it. plan_seq decides the actions only; B2c is the timing-first reference.
- **What a SHRINK verdict means (fixed by the user before any run; copied into the verdict note):** "ordering suffices with exact Gaussian kernels; revision remains open for late-arriving information and for learned networks". The follow-up to SHRINK is the learned arms (§13) plus a late-information variant. A SHRINK verdict does not say that revision is useless.
  - What a match shows is narrower than "deciding first is enough". A match needs only L_f − L_r ≤ δ: the matching fix need not be within floor, and it may be RH, which does not decide first. No fix decides the timing first.
  - So the note says "revision does not beat the best cheap fix at matched calls". For each variant and budget it lists which fix matched and whether that fix is within q95. The matching fix may differ between budgets (P-F6 allows this).
- **Where the design itself favours the fixes (disclosed before any data; review R5):**
  - **F-two:** plan_seq-C resolves the offset by construction, so F-two can only come out "matched", or veto SURVIVES through "revision worse than the best fix". The asymmetric offsets turn revision's leftover GRASP tilt (decisions taken on blended or re-noised chunks) into plan_tv, which plan_seq-C does not pay.
  - **F-both:** when d_c < 0, the first |d_c| steps of the transition before A_{c+1}, which carries the A_{c+2} offset, fall in chunk c − 1. That chunk is committed before any arm except plan_seq-C has decided A_{c+2}. revision-dec at chunk c − 1 re-decides A_{c+1}, and RH's window then holds A_c and A_{c+1}. These blends are about 4.3 SD (2 steps) or 6.1 SD (4 steps) at κ\* = 0.125, and revision cannot repair them.
  - The verdict note lists these veto cells separately. §10's I_c-by-source table shows how much of each order's barrier comes from the offset.
- **Thesis direction, whatever the verdict (the user, 9 Dec):** the barrier exists because a step uses a mean or a single Gaussian; an exact coupled draw (B2c) needs no ordering. The closed-form table (§10) and the B2c cells are therefore the motivation for a learned joint (distributional) denoiser. The verdict note says so.

### Predictions

Confidence is the probability that the statement holds as written. "Excess" means L − L₀.

| Id | Prediction | Confidence |
|:--|:--|:--|
| P-F0 | **Gate:** every B2c cell is within floor on L, on oos_chunk("any") and on plan_tv, in every setting and order; viol = 0 everywhere | 90% |
| (note) | Found in code review, before any data: P-F0 as written makes 36 checks, each at its 95th percentile. An exact sampler fails at least one about 84% of the time, so the 90% was mis-set. P-F0 is scored as written. A family-wise reading (each excess below L₀ + 2.99 SD, 5% family-wise, normal approximation) is reported beside it, for the user to choose as the trust gate | — |
| P-F1 | **Control:** in F-ctrl committed, block_dec, block_dec2 and plan_seq-C (B1) are within floor at 9, 14 and 24 calls; the closed form gives I = 0 for them | 85% |
| P-F2 | **K2 barrier:** in F-two, block_dec (B1) has excess above q95 at 9 and 14 calls; block_dec2 and plan_seq-C are within floor at every budget | 75% |
| P-F2b | Same, block_dec at 24 calls | 55% |
| P-F3 | **K1 barrier:** in F-dur and F-both, block_dec (B1) has excess above q95 at 14 calls (late decisions when d_j < 0, plus timing) | 70% |
| P-F3b | In F-dur, plan_seq-C (B1) is within floor at 14 and 24 calls (timing modes are far apart and resolve by t ≈ 0.25–0.5) and above floor at 9 calls | 55% |
| P-F4 | **Closed form against the grid:** at 9 calls, the measured oos_chunk("any") of block_dec (F-two, F-both) and plan_seq-C (F-dur, F-both) is within ±0.05 absolute, or ±30% relative, of the closed-form one-call prediction. The closed form uses law contexts, the grid generated ones | 60% |
| P-F5 | **Revision helps an unresolved order:** in F-two and F-both at the low budget, the best revision arm has L below block_dec's by more than δ | 70% |
| P-F6 | **Ordering matches revision:** at least one kill-set fix matches revision at both budgets, in F-two | 90% |
| P-F6b | … in F-dur | 75% |
| P-F6c | … in F-both | 70% |
| P-F7 | **Verdict:** SHRINK / PARTIAL / SURVIVES | 65% / 25% / 10% |
| P-F8 | **K3 costs calls:** at 14 calls, plan_seq-C's excess is larger than plan_seq-OL's (N = 10) in F-dur and F-both | 65% |
| P-F9 | **Ablations:** in F-dur, ReRoll-dec and revision-dec are within δ of each other at both budgets | 60% |
| P-F9b | HFM-RH does not lower oos_row below RH's by more than δ in any setting (the motion is not revised) | 80% |
| P-F10 | **B0 (exploratory):** typ_row ≥ 0.9 of valid rows in every committed B0 cell | 85% |
| P-F11 | **RH in the control:** in F-ctrl committed, RH (B1) has excess above q95 at the low budget (joint co-evolution blends the window actions at high noise) | 60% |
| P-F12 | **Decision metrics (report-only, added at approval; restated before any data after review R4):** wherever block_dec or RH matches revision on L, that fix's act_tv max and pair_tv max exceed revision's by no more than the margin (one-sided, §9). plan_seq-C is left out: its decision metrics are exact by construction | 65% |

**Predicted values.** Desk estimates anchored on E's open-loop cells: excess L, point estimate with a range of about 70% confidence.

| Variant | Arm | Low budget | High budget |
|:--|:--|:--|:--|
| F-ctrl | block_dec, plan_seq-C | 0 (≤ q95) | 0 |
| F-ctrl | RH | 0.08 (0.03–0.20) | 0.03 (0.01–0.08) |
| F-ctrl | best revision | 0.01 (0–0.04) | 0 (0–0.02) |
| F-two | block_dec | 0.15 (0.06–0.35) | 0.04 (0.01–0.10) |
| F-two | plan_seq-C, block_dec2 | 0 | 0 |
| F-two | RH | 0.12 (0.05–0.25) | 0.05 (0.02–0.12) |
| F-two | best revision | 0.04 (0.01–0.10) | 0.01 (0–0.04) |
| F-dur | block_dec | 0.10 (0.04–0.25) | 0.04 (0.01–0.10) |
| F-dur | plan_seq-C | 0.01 (0–0.04) | 0 (0–0.02) |
| F-dur | RH | 0.12 (0.05–0.25) | 0.05 (0.02–0.12) |
| F-dur | best revision | 0.03 (0.01–0.08) | 0.01 (0–0.03) |
| F-both | block_dec | 0.25 (0.10–0.50) | 0.08 (0.03–0.20) |
| F-both | plan_seq-C | 0.02 (0–0.06) | 0.01 (0–0.03) |
| F-both | RH | 0.18 (0.08–0.35) | 0.07 (0.03–0.15) |
| F-both | best revision | 0.06 (0.02–0.15) | 0.02 (0–0.05) |

- At 9 calls: block_dec in F-two 0.40 (0.20–0.70); plan_seq-C in F-dur 0.35 (0.15–0.60).
- Closed form, as frozen in v2.1: in F-two block_dec, I_c ≈ 0.9 (0.6–1.3) nats in chunks 0–2, averaged over contexts with a free A_{c+2} (bounded by log 4 = 1.39); in F-dur plan_seq-C, I_c ≤ log 2 = 0.69 nats in the 30–60% of chunks that can hold a switch.
  - **Corrected before any data** (review R2): at separations of 7.5, 10.6 and 15 SD, four equal modes give I = 1.386 nats, so F-two block_dec has **I_c ≈ 1.386 where A_{c+2} is free**.
  - In F-dur, plan_seq-C's I_c is ≤ log 2 except in chunk 2 after a₁ = 8. That chunk has three distinct timing layouts with weights ½, ¼ and ¼, which gives up to 1.04 nats.
  - Both the frozen and the corrected values are scored in the calibration readout. The frozen 0.9 range is expected to miss.
- **Calibration readout** (reported, not a verdict): the share of these ranges that contain the measured value. Below one half means the desk model was wrong.
  - **Known tensions, noted before any data** (review R9; the P-Fs and the table stay frozen):
    - P-F2b (55%) sits against a table range for F-two block_dec at the high budget (0.01–0.10) that lies wholly above q95 ≈ 0.008.
    - P-F3b says "within floor at 14 calls", against a table point estimate of 0.01, just above q95.
    - P-F11 (60%) sits against a table range (0.03–0.20) that lies wholly above q95.

    The readout says which of the two was right.

## 12. Tests (run as the first step of every job)

- **Generator:**
  - shapes, dtypes and reproducibility;
  - the act-length and plan frequencies against π;
  - each component's sample moments against (μ, Σ);
  - κ = 0 and a_h = 6 reproduce the control exactly;
  - the two-ahead separation per unit κ equals √n · k · m / σ_f for a free 6-step transition (60.0), for C₀ (69.3) and while holding (96.0);
  - the E identity: F-ctrl's components on E's coordinates equal E's open-loop `PlanLaws` (μ and Σ to 10⁻¹²).
- **Oracle:**
  - E's posterior identities on the component table;
  - the vectorised B1 matches E's loop on small cases (moments to 10⁻¹⁰);
  - B2c draws pass a distribution test against law rows (permutation null);
  - action marginals sum the act lengths out correctly;
  - identical chunk laws are merged.
- **Samplers:**
  - calls per row match §7's formulas;
  - committed coordinates and actions never change after commit (asserted);
  - receding windows discard their tails;
  - re-noising gives the forward marginal at t_r;
  - grids end at 0;
  - grammar masking leaves no violations.
- **Metrics:**
  - the χ² criteria have null rates at or below 0.1% on law rows (row and chunk);
  - the Mahalanobis distances match brute force;
  - shuffled or mismatched rows are detected;
  - the delta-method SE matches the spread of plan_tv over pool-B subsamples within a factor of 2;
  - floors and nulls are reproducible from their seeds.

## 13. Learned arms (specified; not started)

- **Network:** E's sequence transformer (`models/sequence_transformer_e.py`, size m, about 10 M parameters) with F's token layout (87 continuous tokens and 4 action tokens) and per-token noise times. Outputs are the mean and the action logits; E's optional diagonal-variance head is not used. Loss: MSE plus cross-entropy (E's).
- **Training patterns:** the call patterns of every F arm:
  - committed chunk calls (clean past, noisy chunk, unobserved future, actions per the arm's schedule);
  - receding windows;
  - re-noised chunks and windows at t ≤ t_r with re-masked actions;
  - plan_seq-C decision calls;
  - open-loop joint calls.
  The shares are fixed before training.
- **Runs:** one network per setting (F-two, F-dur, F-both), plus two more seeds in F-both: 5 runs. A short pilot sets the step count (E's rule).
- **Arms:** the network through every §7 sampler at N ∈ {1, 2, 4} calls per chunk, with the corrections at matched calls, scored by §9 and §11.
- **Predictions** are written after the oracle verdict and before any training.
- **GPU estimate** (from E's profile and pilot: 0.103 s per step for 81 tokens, fp32, H100 NVL):
  - about 0.11–0.12 s per step for F's 91 tokens;
  - 100,000 steps ≈ 3.1–3.4 GPU-h per run;
  - 5 runs ≈ 16–17 GPU-h, plus the pilot (about 1 GPU-h) and evaluation sampling (under 1 GPU-h);
  - **about 18–20 GPU-h in fp32**, or about 4–5 GPU-h with bf16 and compilation (a precision choice for later);
  - metrics on CPU: about 3–6 task-hours (L needs only 8-component Mahalanobis distances).

## 14. Compute for the oracle-level gate (CPU, partition long, 8 CPUs and 48 GB per task, `--exclude=xcng1`)

| Job | Content | Task-hours |
|:--|:--|:--|
| 1 setup | tests, κ by closed form, component tables, pool B and stats streams for 4 settings, floors and d_null at n = 2,000 and 4,000, timing of one call per rung | 1–2 |
| 2 barrier | §10 for 4 settings × 4 orders | 1–3 |
| 3 pilot | 37 configurations × 1,000 rows (F-both), stage A then stage B | 3–5 |
| 4 grid | 36 decisive cells at 4,000 rows; 72 other B1/B2c cells and 15 B0 cells at 2,000 rows (array; slow whole-row cells split into row shards) | 20–35 |
| tests in every job | | about 1–2 |
| **Total** | | **about 26–47** |

- With up to 16 concurrent tasks, that is about 3–6 hours of wall clock.
- **Grid cells per setting:**
  - decisive (4,000 rows): block_dec, plan_seq-C, RH and revision-dec at both budgets, and revision-RH at the high budget: 9;
  - other (2,000 rows): block_dec2, ReRoll-dec, ReRoll-RH and HFM-RH at both budgets (8); B2c through block_dec, plan_seq-C and RH at the low budget (3); joint-OL and plan_seq-OL at both budgets (4); block_dec, block_dec2 and plan_seq-C at 9 calls (3); and, added by the user on 9 Dec, B2c through block_dec at 9 calls (1). That is 19.
  - Over four settings: 36 decisive and 76 other cells, plus 15 B0 cells: 127 in all.
- **B0 cells:** block_dec, plan_seq-C, RH, revision-dec and revision-RH, all at the high budget (so the exploratory B0 kill rule has every arm at one budget), in F-dur, F-two and F-both, at 2,000 rows (15).
- **If time runs short,** the order of priority is:
  1. F-two and F-both decisive cells;
  2. F-dur decisive cells;
  3. F-ctrl decisive cells;
  4. B2c and 9-call cells;
  5. ablations and open-loop controls;
  6. B0.

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_F_SPEC-part-3-of-3.md
