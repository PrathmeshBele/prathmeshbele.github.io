> Plain text version of "Dataset D: Implementation Plan (data done; model, metrics and inferences planned)", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_PLAN.html)

### 8.1 Status of each reading (DD9)

- **Primary hypotheses (confirmatory):** H1–H4 below. Each has one declared primary metric and cell set. Holm correction applies across the four.
- **Secondary:** a prediction is logged before the data, but no confirmatory claim is made.
- **Exploratory:** no prior prediction; reported as such.

| ID | Experiment | Hypothesis (draft) | Primary metric and cells |
|:--|:--|:--|:--|
| **H1** | E1a | The mean step blends futures in sequences. Mean oracle at N = 4 and 8: G3 out-of-support above floor q95 in every seed; within floors by N = 32. The sampling oracle is within floors at every N (gate). (Amended 2026-11-23: G4 removed from the rule; per-event G3_oos_e reported as support) | G3 out-of-support share; core; joint and block-AR |
| **H2** | E1-D | The learned model (raw weights) adds no dispersion error beyond the mean oracle | G5 and G3 mean within 2 seed SEs of B0 at N ≥ 16; joint and block-AR |
| **H3** | E3b | The interface mechanism (§8.2) holds for learned models: (i) A1's tuned level is above 0 if and only if the learned history's DR_s < 1 at that N; (ii) A1's level agrees with A7's within a factor of 2 in variance; (iii) the G1 gain at the tuned level against τ follows the closed form within ±50%; (iv) the gain costs L1 | G1 calibration error; block-AR, N = 16; τ ∈ {0.05, 0.1, 0.25} |
| **H4** | E2-D | At H = 8, block-AR with A0 shows G1 drift over the event index (slope above 0 beyond 2 seed SEs) that is smaller with the E3b-selected level | G1 slope over h; H = 8; block-AR |

### 8.2 The context-level derivation behind E3

Fix the generated past *before* block $h$. Under the law, $s = e_h \cdot \bar{x}_h$ is Gaussian with mean $\mu_s$ and variance $v_s$ (the next decision factor concerns the future). Then

$$P(D_h = 1 \mid \text{earlier past}) = \Phi\!\left(\frac{\mu_s - c}{\sqrt{\tau^2 + v_s}}\right).$$

Suppose a sampler produces $s$ with the right mean but variance $\text{DR}_s \cdot v_s$, and then decides with a readout that reports context noise of variance $v_{\text{ctx}}$ along $s$. Its decision rate given the earlier past is

$$\Phi\!\left(\frac{\mu_s - c}{\sqrt{\tau^2 + \mathrm{DR}_s\, v_s + v_{ctx}}}\right).$$

Consequences, each a prediction:
- **P-a. Exact history needs no correction.** With the sampling oracle, $\text{DR}_s = 1$, so $v_{\text{ctx}} = 0$ is best on group G. Any level above 0 hurts both groups.
- **P-b. Under-dispersed history needs the missing variance back.** For $\text{DR}_s < 1$, the rate is right at $v_{\text{ctx}}^* = (1 - \text{DR}_s) v_s$: the no-tuning rule (A7). A mean-step history at small $N$ has $\text{DR}_s < 1$, so reporting a level there helps group G and costs group L. For $\text{DR}_s > 1$ (over-dispersed or biased history) no level helps; the best is 0. This is where D can differ from C: C's readout read a fine fingerprint, D's does not. So learned histories with extra low-noise jitter, as C's raw weights had, should *not* benefit in the decision channel.
- **P-c. The size of the gain follows the formula.** The error at $v_{\text{ctx}} = 0$ is $\lvert \Phi(u/\sqrt{\tau^2 + \text{DR}_s v_s}) - \Phi(u/\sqrt{\tau^2 + v_s}) \rvert$, with $u = \mu_s - c$. It grows as $\tau^2$ falls relative to $v_s$. This replaces "grows as $\tau$ falls" with a number per $\tau$, from E0-S.
- **P-d. Adding real noise needs about half the variance.** A2 (add noise of variance $v_n$ and report it) adds $v_n$ twice: once in the sample and once in the readout. Its best level is about $v_n^* \approx (1 - \text{DR}_s) v_s / 2$, and at that level it matches A1 on G1 but adds per-row randomness, which shows up in L1.

**Assumptions.** The readout is Bayes-optimal (exact for the oracles, approximate for learned models). The history's error is in variance; bias adds to DR_s and cannot be cancelled. At larger levels the posterior shrinkage of s towards its prior matters; the oracle computes it exactly. Earlier decision factors are handled by §5.2. The motion step obeys the same logic with DR_v and the boundary state.

### 8.3 Draft predictions

| Experiment | Prediction (draft) | If it holds | If it fails |
|:--|:--|:--|:--|
| G0-D | The sampling oracle is within floors everywhere; ladder checks 1–4 pass to Monte Carlo precision | Infrastructure and ladder valid; every later deficit belongs to a denoiser | A code bug, not a finding (C lesson) |
| E0-S | Decision-channel gain 1/τ; motion-channel gain about 2 on the final position; rule levels for N = 4–8 above 0.05 | Numbers for H3 and for the training range | Revise §2.3 and the E3 numbers before training |
| E1a, mean oracle (H1) | At N ≤ 8: G3 mean above the reference (too concentrated) and excess out-of-support or branch-averaged rows after decisions; both fade with N; B3 shows neither | W4 extends to sequential, branching posteriors (P1) | With well-separated branches (§2.2), no averaging means W4 is weak in sequences |
| E1a, ladder | B1 fixes G3's mean (spread) but not G4/out-of-support at few steps (one Gaussian still bridges the branches); B2 removes G4 but stays too concentrated; B2c ≈ B3 within floors except at N = 1–2; B2c-f shows the decision-sequence error of factorised unmasking | A branch-mixture kernel is the needed correction; covariance alone is not | If B1 ≈ B3, a covariance correction is enough (cheaper direction) |
| E1-D (H2) | Learned (raw) within 2 seed SEs of B0 on dispersion; EMA (with warm-up) within 0.1 of raw | P1 stays framed around the mean step | A learned dispersion deficit specific to sequences |
| E1-D, calibration | Joint parallel at N ≥ 32 calibrated on G1 within floors; block-AR with A0 over-confident on G1 at N ≤ 16 (mean-like, under-dispersed history), close at N ≥ 32; L1 within floors for all samplers | Decision error is a history-dispersion effect, not a head capacity limit | The learned decision head itself is miscalibrated (L1 off): a training issue |
| E3a | P-a to P-d hold to Monte Carlo precision; separate levels (A9) differ between the decision and motion steps | The derivation is right; E3b's numbers follow | An error in the derivation or the code; fix before E3b |
| E3b (H3) | Learned history at N = 8–16 has DR_s < 1, so A1's level is above 0 and close to A7's; the G1 gain is clear at τ = 0.05, small at τ = 0.25; L1 costs. With sampling-oracle history the tuned level is 0. A3 beats A1 only if I3 varies widely across rows | C's lesson generalises as a rule tied to history dispersion and decision sharpness | No gain at any τ although DR_s < 1: the learned head does not use the reported level (support or training issue). A gain although DR_s ≥ 1: the head reads a fingerprint after all, as in C |
| E2a | Decisions-first needs N ≥ H in its first stage (factorised unmasking otherwise). At matched NFE, joint parallel is best at low budgets; decisions-first or block-AR best at high budgets, more so as τ falls | An order prediction for E2-D | Order effects are not decided by averaging alone; learnability matters |
| E2-D (H4) | Block-AR errors grow with h at A0; less with the selected level; joint does not grow but has higher local error at equal NFE | The cost-aware choice depends on H and on the reported level | Report which sampler dominates at matched cost |
| E4-D | The full mixture costs the joint sampler ≤ 1 point on primary metrics (C: about 1 point) | W3 small, as in C | Support is costlier for sequences (P2 gains weight) |
| E5-D | Under-coverage of ambiguous decisions grows as τ falls; branch averaging grows as τ rises | Uncertainty retention depends on boundary sharpness | — |
| E6-D | One call at t_proj improves L3 and I3, costs a measurable amount of G5 spread; re-noise-and-refine hurts; the network's low-noise residual is above the Bayes residual at t = 1/64 | C's final-step result carries over, with its spread cost quantified | Final-step effects were specific to C's hard constraints |
| Null | The motion *after* each generated decision carries no information about it (motion-only accuracy at the majority level); decisions still follow the motion before them (G1 as in core) | No invented D → X dependence | The model leaks dependence into the following motion (W8) |
| E7-D (if run) | With σ_f = 0.025, A0 is worse on L3 and G3 than at σ_f = 0.05, and A9's motion-step level helps more | The motion channel is a second, τ-independent route for P6 | The motion channel is negligible in practice |
| A5 (if run) | Two readings are possible: a single 2D token does not reveal its noise level, but a 32-dimensional block's roughness may. Exploratory | — | — |

### 8.4 What D can and cannot establish

**Can establish:**
- whether W4 (P1) is general across static and sequential hybrids, and which correction (covariance or mixture) removes it;
- whether "report a calibrated noise level for generated context" (P6) is a rule tied to history dispersion and decision sharpness, and whether a no-tuning rule sets the level;
- how joint, autoregressive and decisions-first generation trade off at matched cost.

**Cannot establish:** generality beyond linear-Gaussian dynamics with probit decisions, chosen for exact oracles. Real systems have nonlinear dynamics, richer decisions, and readouts that may rely on fine detail as C's did.

---

## 9. Open decisions for the user

- **O1 (resolved 2026-11-22).** No separate strong-feedback setting: with the task logic the branches after a decision are well separated (§2.2).
- **O2 (default: yes).** Core size H = 2, L = 16, as implemented; expand H only in E2-D (and H = 4 in E3a).
- **O3 (default: defer).** K > 2 outcomes (ordered probit) wait until K = 2 is understood (spec §9.5).
- **O4 (needs approval).** The E0-D budget, about 1–2 GPU-hours, before the model code is run on the cluster. Core total for all of D: about 13.5–14.5 GPU-hours (§7.3), to be replaced by the E0-D profile.
- **O5 (default: as stated).** The contingent runs (E7-D, A5) run automatically when their pre-registered triggers fire; the optional E8-D runs only if requested.
- **O6 (default: shared level primary).** E3 reports a single shared context level as primary (A1, A7) and separate levels (A9) as secondary.

---

## 10. Files and commands

**Implemented.**

| Item | Path |
|:--|:--|
| configuration | `configs/dataset_d_config.py` |
| generator, exact moments and posterior | `datasets/dataset_d.py` |
| splits | `scripts/generate_dataset_d_splits.py` → `data/dataset_D/v2/<tag>/` |
| audit | `scripts/audit_dataset_d_generator.py` → `outputs/dataset_d/audit/` |
| figures 40–48 | `visualization/plot_dataset_d.py` → `figures/fig4[0-8]_dataset_d_*` |
| tests | `tests/test_dataset_d.py` (21 tests) |

**Planned** (names provisional; each with tests before use):

| Item | Path |
|:--|:--|
| exact oracles, readout and ladder | `samplers/oracle_samplers_d.py` |
| interface sensitivity (E0-S) | `scripts/dataset_d_interface_sensitivity.py` |
| sequence model | `models/sequence_transformer_d.py` |
| training noise-time mixture | `processes/time_mixture_d.py` |
| samplers, context arms, mixed-source | `samplers/sequence_samplers_d.py` |
| metrics (groups L, G, I) and floors | `evaluation/trajectory_metrics_d.py` |
| training and evaluation | `scripts/train_dataset_d.py`, `scripts/evaluate_dataset_d.py` |

```bash
python -m pytest -q tests/test_dataset_d.py
python -m scripts.generate_dataset_d_splits            # all settings, small splits
python -m scripts.generate_dataset_d_splits --settings core --large  # 200k reference + 200k holdout (cluster)
python -m scripts.audit_dataset_d_generator            # ~20 s on CPU
python -m visualization.plot_dataset_d
```

The τ = 0.05 / 0.1 / 0.5 settings (and σ_f = 0.025 if E7-D is triggered) need to be added to the split script's setting list in E0-D.

> End of the document.
