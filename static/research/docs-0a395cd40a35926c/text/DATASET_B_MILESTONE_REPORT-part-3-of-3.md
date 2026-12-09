> Plain text version of "Dataset B: Nonlinear Mixed Tables", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT.html)

## 6. Across all nine settings

**Setup.** The same experiment, repeated at every combination of β ∈ {0, 0.5, 1} and ρ ∈ {0, 0.5, 1}, one training seed per setting. The tables show **64 network calls**, raw weights first and EMA in brackets. P = parallel (N = 64), C = cascade (N = 32), I = interleaved (N = 32). References are from the 5,000-row reference sets. The 32-call results tell the same story and are in the result files (`outputs/dataset_b/raw_vs_ema_grid/`).

**Per-column agreement (%)**, reference in the first numeric column:

| β | ρ | Real data | P | C | I |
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

**Whole-vector agreement (%)** in the dependent settings:

| β | ρ | Real data | P | C | I |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.5 | 12.80 | 12.61 (11.19) | 14.91 (15.98) | 14.07 (12.47) |
| 0 | 1 | 26.02 | 27.19 (24.95) | 32.68 (33.76) | 30.60 (28.08) |
| 0.5 | 0.5 | 12.80 | 6.26 (6.57) | 7.02 (8.12) | 6.53 (6.33) |
| 0.5 | 1 | 26.02 | 15.73 (18.20) | 18.13 (22.17) | 16.61 (17.95) |
| 1 | 0.5 | 12.80 | 0.17 (0.05) | 0.13 (0.12) | 0.16 (0.03) |
| 1 | 1 | 26.02 | 0.95 (1.40) | 1.21 (2.11) | 0.91 (1.25) |

**Continuous fidelity:** sliced W1 divided by its floor (0.033 / 0.037 / 0.086 at β = 0 / 0.5 / 1), and VR:

| β | ρ | W1 / floor: P | C | I | VR: P | C | I |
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

![Figure 20: signed agreement error and continuous error over the nine settings](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig20_dataset_b_agreement_ablations.png)

*Figure 20 (original, EMA weights, 32 network calls). Top: agreement minus the real-data value (zero is ideal; positive means too sharp). Bottom: sliced W1 divided by its floor. The raw-weight version is the tables above.*

What the grid says:

- **Parallel keeps the numbers best, the cascade pairs best.** With raw weights, parallel has the lowest W1 and the highest VR in all 18 (setting, cost) comparisons, at 32 and at 64 calls; it gets twice the steps for the numbers. Where there is dependence to reproduce, the cascade has the highest agreement in every setting and at both costs. That is the right direction at β = 0.5 and β = 1, where every sampler falls short of the reference. At β = 0 it means the cascade overshoots most (next point). At β = 1 / ρ = 0.5 the three samplers are within 1 point of each other at 64 calls, all far below the reference.
- **The cascade overshoots when there is no warp, exactly like the perfect averager.** At β = 0 / ρ = 1 it scores 87.13% against 84.92%, and 32.68% whole-vector against 26.02%. §5.3 showed the mean oracle doing the same at every step count, so the overshoot comes from the averaging step. (At β = 0 / ρ = 0.5 the raw cascade, at 58.56% with 32 calls, sits 1.3 points *below* the mean oracle's 59.83%. The EMA's 60.01% matched the oracle more closely, but with a VR of about 0.5 its numbers were squeezed, and it sat farther above the 54.84% reference.)
- **At β = 0.5 every sampler falls short of the reference on pairing** with raw weights (cascade 81.10% against 84.92%; whole-vector 18.13% against 26.02%). The EMA had hidden up to about 2.6 points of this (1.3–2.6 for the cascade) by over-concentrating the numbers.
- **At ρ = 0, nobody invents dependence.** All agreements sit at about 25%, as they should.
- **The spread loss grows with the warp.** Parallel's W1 is 1.6–1.8 times the floor at β = 0, 2.3 at β = 0.5 and 4.2–4.3 at β = 1, and its VR falls from 0.93–0.94 to 0.89–0.91 to 0.80–0.81. The original report said the spread loss did not depend on β; that was an artefact of the EMA, which flattened the settings to 0.46–0.55 (0.65 for parallel at β = 1, ρ = 0). At β = 1 the generated rows also become much less likely under the true density: parallel at ρ = 1 gives −97.6 nats per row with raw weights (EMA −74.2), far below real rows' −46.6. At β = 0, by contrast, raw gives −46.1 against −47.3, slightly *above* real rows because of the mild contraction of the averaging step. Without the EMA's squeezing, the β = 1 samples leave the thin, warped shape of the data. (At β = 1 VR is also inflated by wrong labels; see §3.)
- **At β = 1 the joint structure collapses, and it is not the EMA.** At ρ = 1 whole-vector agreement is about 1% against 26%, and raw weights are slightly *worse* than EMA there; at ρ = 0.5 it is 0.13–0.17% against 12.8%. It also happened under the old synchronous training (EMA, 1.13% for parallel at 64 calls), so the training-recipe change did not cause it. **What drives it remains unknown.** One idea is that the warp stretches some directions up to 363 times more than others (the largest of four probe rows; the others are 128–175), and a squared-error loss in X units neglects the squeezed directions. Another is that the average of a curved shape lies off the shape. Neither was tested.
- **The asymmetric recipe may have a cost (EMA evidence only).** Synchronous models exist for only five of the nine settings. In four of those five, parallel sampling's EMA W1 at 64 calls got worse under the new recipe: by 1.11×, 1.16×, 1.19× and 1.71× (the last at β = 1 / ρ = 1), with one improvement (0.94×) (`scripts/diagnostics/sync_vs_asym_w1.py`). The synchronous models were not re-scored with raw weights, and the recipe change bundled several things, so this is weak evidence.

The original EMA tables at 32 network calls are in the archived technical report (§6 there).

---

## 7. Side experiments

### 7.1 Which order is better: categories first or numbers first?

**Question.** Is generating categories first inherently better, or does it depend on the setup? (14–15 November; central model, EMA weights, 3 evaluation seeds; `scripts/evaluate_directional_and_candidates.py`.) Both orders are exact ways to write the same joint law,

$$p(X, C) = p(C)\, p(X \mid C) \qquad \text{or} \qquad p(X, C) = p(X)\, p(C \mid X),$$

so with a perfect network either order would be exact. Any difference comes from how well the network handles each order's conditions.

We added a **numbers-first** cascade (`sample_continuous_first_cascade`): generate all 32 numbers, then the categories given the finished numbers. We also added an oracle version that, given the generated numbers, draws the categories from the **exact** distribution (`sample_continuous_first_exact_oracle`).

At 32 network calls (reference 85.03% / 26.58%; these side experiments ran on a different device and with different seeds and reference from §4, so the same central model gives slightly different values here, for example 84.36% for the cascade against 84.19% in §4):

| Sampler | Agreement (%) | Whole-vector (%) | Sliced W1 |
| :--- | ---: | ---: | ---: |
| Parallel (N = 32) | 80.55 | 17.34 | 0.339 |
| Categories first (N = 16) | **84.36** | **25.22** | **0.281** |
| Interleaved (N = 16) | 81.50 | 18.74 | 0.336 |
| Numbers first, learned (N = 16) | 69.72 | 5.57 | 0.370 |
| Numbers first (N = 16), then exact categories by formula | 77.23 | 12.01 | 0.370 |

(The last row reuses the learned numbers-first sampler's 16-call numbers and replaces its 16-call category stage with the exact formula, so it costs only 16 network calls.)

**Numbers-first is worst, and we can split its error into two parts.** If column $g$'s category is drawn from its exact distribution given the numbers, its chance of matching the best label is the largest cluster weight, so the expected agreement is

$$\mathbb{E}\Big[\tfrac18 \textstyle\sum_g \max_k w_{g,k}(Z_g)\Big],$$

which depends only on how the numbers are distributed. Given *real* numbers it equals the reference, 85.03%. Given the *generated* numbers, it scores 77.23%: about 7.8 points are lost because the generated numbers are distorted. The learned category stage loses another 7.5 points (69.72%).

**But this does not show that numbers-first is inherently worse.** The training mixture gave numbers-first's conditions almost no exact coverage: only about 1.7% of training rows had all categories masked with $t_X < 0.5$. A follow-up test checked whether the category network simply fails on generated numbers (`scripts/diagnostics/masked_token_test.py`). It does not. Against labels drawn from the exact distribution, it reaches about 74% accuracy where the best possible is 77% (cross-entropy 0.60). Against the single best label it reaches about 88%, with cross-entropy 0.42, the same as on clean data (0.43). The remaining 7.5-point gap was not explained.

### 7.2 Picking the best of M candidates

**Question.** If we generate M candidate rows for each category vector and draw one with probability proportional to the true density, do samples improve? (`sample_with_candidate_resampling`; central model, EMA weights, one seed, 5,000 rows.)

| Candidates M | Agreement (%) | Whole-vector (%) | Sliced W1 |
| ---: | ---: | ---: | ---: |
| 1 | 84.43 | 24.62 | 0.282 |
| 2 | 86.42 | 30.30 | 0.320 |
| 4 | 88.23 | 35.18 | 0.339 |
| 8 | 89.42 | 39.26 | 0.362 |

Agreement rises and the continuous error gets **worse**. The math explains it. Draw $M$ candidates independently from a proposal $q(x)$ and keep candidate $i$ with probability proportional to a weight $w(x_i)$. The kept row then has density

$$p_M(x) = M\, q(x)\; \mathbb{E}_{X_2, \dots, X_M \sim q}\!\left[\frac{w(x)}{w(x) + \sum_{j=2}^{M} w(X_j)}\right] \;\xrightarrow{\;M \to \infty\;}\; \frac{q(x)\, w(x)}{\int q\, w}.$$

Here the candidates were already drawn from (an approximation of) the right conditional, $q(x) \approx p(x \mid c)$, and the weight was the true clean density, which with $c$ fixed and ρ = 1 is $w(x) \propto p(x \mid c)$. So with many candidates the kept row follows

$$p_\infty(x) \;\propto\; p(x \mid c)^2,$$

a distribution squeezed towards cluster centres. At β = 0, where $p(x \mid c)$ is a Gaussian $\mathcal{N}(\mu, \Sigma)$ per block, its square is proportional to $\mathcal{N}(\mu, \Sigma/2)$: every variance is exactly halved. Higher agreement here is the overshoot of §3, bought by cutting off the tails. A correct resampling scheme weights by *target divided by proposal*, which for these candidates is a constant: no selection at all. This experiment is a useful warning for "best-of-M" tricks in mixed generators.

### 7.3 Standardising the inputs (retrain C6)

**Question, at the time.** Before §5.2 was known, the stalled VR was blamed on the network. A leading suspect was scale: B's numbers have standard deviations 0.93–2.27 and non-zero means, yet the noise process assumes unit variance. So one model per setting was retrained on standardised numbers, with everything else held bitwise identical (15 November; `ContinuousStandardizer`; `scripts/submit_c6_standardized.sh`; about 10–11 T4 GPU-hours, estimated from throughput).

**Pre-registered rule:** at β = 0, cascade N = 32, VR ≥ 0.80 is success and ≤ 0.60 is failure.

**Result at the time (EMA weights): failure.** VR fell from 0.545 to 0.47, and fell in every sampler. The categories became sharper instead (agreement +1.4 to +2.1 points, further above the target).

**How to read it now.** Two things limit this result:
1. **Standardising also re-weights the loss.** The model now works with $\tilde x_j = (x_j - m_j)/s_j$, where $m_j, s_j$ are each number's mean and standard deviation. An error of size $\Delta_j$ in data units costs

   $$\frac{1}{32} \sum_{j=1}^{32} \frac{\Delta_j^2}{s_j^2} \quad\text{instead of}\quad \frac{1}{32}\sum_{j=1}^{32} \Delta_j^2,$$

   while the category loss is unchanged. The $s_j$ range from 0.93 to 1.64 at β = 0 and from 1.07 to 2.27 at β = 0.5, which shrinks the numbers' loss weight by about 1.6× at β = 0 and about 2.3× at β = 0.5 relative to the category loss. So "standardise" also meant "care less about the numbers", which fits the sharper categories and lower spread. A run restoring the original balance was never done.
2. **Both models were scored with the same bad EMA weights.** §5.2 later showed that the EMA, not the network, caused most of the stalled VR. So the original C6 result could not tell us whether standardising changes the *network's* spread.

**Re-scored with raw weights (§5.3, prediction P4): no change.** Cascade at β = 0, raw weights first, EMA in brackets:

| Cascade N | Unstandardised: VR | Standardised: VR | Unstandardised: agreement % | Standardised: agreement % |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 0.761 (0.542) | 0.750 (0.491) | 88.56 (88.58) | 88.92 (89.94) |
| 32 | 0.861 (0.545) | 0.849 (0.471) | 87.13 (87.39) | 87.46 (88.94) |
| 64 | 0.922 (0.510) | 0.913 (0.427) | 86.34 (86.44) | 86.40 (88.02) |

With raw weights, standardising lowers VR by only 0.008–0.012 and moves agreement by 0.06–0.36 points. At β = 0.5 the VR changes are as small (and some go the other way), but agreement moves up by 0.2–1.1 points. The EMA had magnified a tiny difference into a "failure". A plausible explanation (not tested): the standardised model's continuous loss was weighted less, so it learned the numbers a little more slowly, and an average still full of early weights exaggerated that.

**So B gives no real evidence that the loss balance trades sharpness in one type against spread in the other** (W6 below). Dataset C, which varied the loss weight directly, also found it inconclusive.

### 7.4 The old synchronous models across training seeds

The original synchronous models are the only B models with several training seeds (42, 10 and 99 at the central setting; **EMA weights only**, never re-scored with raw weights). Averaging each model's repeats first, training-seed variation is small for parallel sampling (agreement 81.21% ± 0.33 points and W1 0.295 ± 0.009 at N = 64) and larger for the unsupported cascade (62.10% ± 2.02 at N = 64). The asymmetric grid has no training-seed replication, so its robustness to retraining is unknown.

---

## 8. What B taught us

### 8.1 The weak links, as they stand now

B's synthesis named eight candidate weak links, W1–W8. Later documents (C, D, E and the discussion brief) refer to them by number. Here they are with their current status:

| # | Weak link, in plain words | Evidence | Status now |
| :-- | :--- | :--- | :--- |
| W1 | Updating the two types independently within a step loses their pairing at few steps. | A (the exact independent-update oracle at 50% agreement at N = 1); B's clean independent control (24.97% agreement at reference-level W1, §4). | Known; fades with N. Motivation for ordered samplers. |
| W2 | A sampler needs training on the noise conditions it creates. | §2.4 (EMA: 63.96% → 84.19%); numbers-first (§7.1, EMA). | Supported in B (with a bundled recipe change); confirmed descriptively in C. |
| W3 | Covering more conditions costs accuracy on the common case. | §6 (EMA only: parallel W1 worse in 4 of 5 settings). | Real but small when isolated (C, about one point); B's evidence is EMA-only. |
| W4 | A reverse step built on the *average* clean value loses spread. | §5.1, §5.3 (exact mean oracle; the raw network matches it). | **Established**, matches known theory; confirmed with exact oracles in A–E. At equal cost it favours samplers that give the numbers more steps (§5.3). |
| W5 | The trained network loses extra spread beyond W4. | §5.1 (EMA VR 0.54 vs 0.94); §5.3 (raw VR within 0.02 of the oracle). | **An EMA artefact.** At β = 0 the raw network matches the exact averaging step (1–2% residual, as in C); raw weights keep far more spread than EMA on every checkpoint (§5.3). |
| W6 | The loss balance trades category sharpness against numeric spread. | §7.3 (C6; vanishes with raw weights). | **Not supported** by B; inconclusive in C's direct test. |
| W7 | Strong nonlinearity destroys whole-row structure. | §6 (about 1% vs 26% at β = 1, raw and EMA). | **A real failure that survives raw weights** (network, averaging step, or both); β = 1 also degrades the numbers. Cause unknown. |
| W8 | Standard metrics hide joint failures. | §3, §4. | A method lesson: use whole-row metrics and oracles. |

### 8.2 The main lessons

- **The sampler math is not the bottleneck; the reverse step's design is.** Given a perfect sampling denoiser, the cascade code reproduces the data (VR 1.00–1.01) at β = 0 and ρ = 1. The averaging step itself is what loses spread.
- **Evaluate the right weights.** An unwarmed EMA can quietly ruin continuous fidelity while the labels still look fine, and even flatter the labels. In B it multiplied the continuous error by 2–6 at β ≤ 0.5, hid the β-dependence of the spread loss, created a fake loss-balance effect, and made the cascade look closer to the reference than it is. Score raw and EMA weights both, and give the EMA a warm-up.
- **Label accuracy and continuous fidelity can move in opposite directions.** Always read agreement two-sided, next to a spread measure and a whole-row measure.
- **Order is a trade-off, and only when it is trained for.** At equal cost, deciding the categories first gives the best pairing, while updating everything together gives the numbers more steps and so the best continuous fidelity.

### 8.3 What B handed to Dataset C

B's report proposed testing the spread question first in C, with an exact or near-exact oracle from the start. Three questions went forward:
1. With raw weights and a warmed-up EMA, does any real network under-dispersion remain? (C's answer: no B-sized gap; a 1–7% shortfall.)
2. Does the averaging step's spread loss become *geometric collapse* when the data have several valid shapes? (C's answer: yes, at few steps.)
3. Does the loss-balance trade-off reproduce when the loss weight is swept directly? (C's answer: inconclusive.)

C also adopted B's process lessons: standardised inputs, oracles before training, floors at matched sample sizes, several seeds, both weight sets, and one change at a time.

---

## 9. Limits and loose ends

- **One training seed per setting** in the main grid; the ± values are sampling repeats only. This applies to the raw-weight re-scoring too.
- **Some results are still EMA-only:** the synchronous models and the recipe comparison (§6, W3), the order comparison (§7.1), candidate selection (§7.2), the training-seed spread (§7.4), the one-step cascade at β = 0.5 (§4), every run with N < 16 outside the β = 0 / ρ = 1 cascade sweep, and the summary figures (19, 20, 29, 30; the §5.1 plot shows both weight sets). Their continuous numbers likely overstate the network's error.
- **No warmed-up EMA was tested.** Raw weights were compared only with the unwarmed EMA; a properly warmed EMA might do slightly better than raw.
- **Bundled recipe change.** Synchronous → asymmetric changed several things at once, so its effects (W2, W3) are not attributed to one cause.
- **No convergence study.** 35,000 steps is a fixed budget, not proof of convergence.
- **Exact noisy-row oracle only at β = 0,** so at β > 0 the averaging cost and the network's own error are not separated.
- **The cause of the β = 1 failure (W7) was not investigated.** At β = 1, VR is also inflated by wrong labels (§3).
- **No downstream-utility test.** The planned train-on-synthetic, test-on-real check (TSTR/TRTR, `evaluate_tabular_downstream_utility`) was not run, so no real-world utility claim is made.
- **The 3 November audit checked the original numbers from the stored result files, not by replaying the weights.** At that time most asymmetric checkpoints were still on the cluster; all nine have since been copied to `outputs/dataset_b/asymmetric/`. The 29 November re-scoring did replay the weights (checkpoint hashes are recorded).

---

## Appendix A. Reproducing and checking

The numerical audit re-checks the original 16 stored result files (counts, means, SDs, NFE, provenance) without rerunning any model:

```bash
# note: this also rewrites figures/fig19, figures/fig20 and the audit JSON
python scripts/audit_dataset_b_results.py
python -m pytest tests/ -q
```

Diagnostics behind the key sections:

| Section | Script | Output |
| :--- | :--- | :--- |
| §3 whole-vector table | `scripts/diagnostics/branch_vector_agreement.py` | printed |
| §5.1 oracle decomposition | `scripts/diagnostics/beta0_oracle_variance_test.py` | `outputs/dataset_b/report_audit/beta0_oracle_variance_test.json` |
| §5.2 raw vs EMA | `scripts/diagnostics/dataset_b_raw_ema_check.py` | `outputs/dataset_b/report_audit/raw_vs_ema_single_seed_20261117/results.json` |
| §6 whole-vector grid | `scripts/diagnostics/vector_agreement_grid.py` | `outputs/dataset_b/report_audit/vector_agreement_grid.json` |
| §6 recipe cost | `scripts/diagnostics/sync_vs_asym_w1.py` | printed |
| §7.1 masked-token test | `scripts/diagnostics/masked_token_test.py` | printed |
| §7.1–7.2 | `scripts/evaluate_directional_and_candidates.py`, `scripts/diagnostics/merge_phase1_v2.py`, `scripts/plot_directional_and_candidates.py` | `outputs/dataset_b/asymmetric/phase1_directional_benchmark_v2.json` |
| §7.3 C6 | `scripts/submit_c6_standardized.sh` | `outputs/dataset_b/asymmetric_standardized/` |
| §5.3, §6, §7.3 raw vs EMA re-scoring | `scripts/submit_b_raw_vs_ema.sh` (cluster; runs `python -m scripts.dataset_b_raw_vs_ema`), then locally `python3 -m scripts.dataset_b_raw_vs_ema_verdicts` | `outputs/dataset_b/raw_vs_ema_grid/<checkpoint>/results.json`, `summary.json` |

Under `scripts/diagnostics/`, the scripts above run as `python scripts/diagnostics/<name>.py`.

**Evidence volume.** 18 trained scientific models (9 asymmetric, 7 synchronous, 2 standardised C6). The 3 November audit covered 269 sampler/budget aggregates, 807 learned sampling records and 96 clean-control records; the 29 November re-scoring added 456 records over the 11 asymmetric and standardised checkpoints (228 EMA, 228 raw). Every record is 5,000 rows.

**Compute.** Stored sampling intervals sum to about 7 GPU-hours (training excluded). C6 took about 10–11 T4 GPU-hours (estimated from throughput; the measured wall time was not stored). Training ran on T4 and Titan RTX GPUs (cluster), and the side experiments in §7.1–7.2 on an Apple-silicon laptop (MPS).

## Appendix B. Code map

| What | Where |
| :--- | :--- |
| Configuration and seeds | `configs/dataset_b_config.py` |
| Generator, warp, exact clean density, Bayes labels, corruption, training stream | `datasets/dataset_b.py` |
| Noise processes | `processes/continuous_noise.py`, `processes/discrete_noise.py` |
| Input standardisation (C6) | `processes/continuous_standardization.py` |
| Network | `models/hybrid_transformer.py` |
| EMA | `models/ema.py` |
| Loss | `losses/hybrid_loss.py` |
| Samplers, exact category posterior, candidate selection | `samplers/conditional_samplers.py` |
| Metrics | `evaluation/tabular_metrics.py` |
| Training | `scripts/train_dataset_b.py` |
| Evaluation sweep | `scripts/evaluate_dataset_b.py` |
| Tests | `tests/test_dataset_b.py`, `tests/test_tabular_metrics.py`, `tests/test_conditional_samplers.py` |

## Appendix C. Figures

| Figure | Content |
| :--- | :--- |
| fig11 | Clusters before and after the warp, per β (separate 2D projections; illustrative only) |
| fig12 | Real-data correlations and category tables |
| fig13 | What the dependence dial ρ does |
| fig19 | Central setting against network calls (§4) |
| fig20 | Nine-setting grid (§6) |
| fig29, fig30 | Order comparison and candidate selection (§7) |
| b_oracle_variance_decomposition | §5.1 oracle comparison |

Each of the nine run folders under `outputs/dataset_b/asymmetric/` also holds its own forward-noise, reverse-trajectory, training-health and step-curve figures.

> End of the document.
