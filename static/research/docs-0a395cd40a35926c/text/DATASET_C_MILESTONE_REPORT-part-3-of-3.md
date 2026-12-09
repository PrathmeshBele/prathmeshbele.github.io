> Plain text version of "Dataset C: Graphs and Their Shapes", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_MILESTONE_REPORT.html)

### 7.6 Rare chord collapse, and why E5 did not run

The plan was to train a rotation-aware network (E5) only if the trained network showed chord collapse more often than the sampling oracle at N ≥ 32. The sampling oracle never collapses, so the rule needed a statistical form. It was set as a one-sided exact test on pooled counts at p < 0.01 (`e5_trigger`, `exact_one_sided_p`), **after** the first seed's data had been seen (post hoc). With $k_1$ collapses among $n_1$ two-bond nodes for the network and $k_2$ among $n_2$ for the oracle, the test asks how surprising $k_1$ is if both had the same rate. Given $K = k_1 + k_2$ events in total, the network's share is then binomial:

$$p = \sum_{k = k_1}^{K} \binom{K}{k}\, \pi^{k} (1 - \pi)^{K - k}, \qquad \pi = \frac{n_1}{n_1 + n_2}.$$

Pooling 9 network runs against 3 oracle runs gives $\pi = 0.75$. With $k_2 = 0$ this is $p = 0.75^{k_1}$, and $0.75^{16} \approx 0.010$, so a cell needs **at least 17 events** to trigger. The largest count was 3 collapsed nodes among about 110,000 two-bond nodes in Task 1. In generated samples (Tasks 1 and 2), chord collapse is at most 6 × 10⁻⁵ from 32 steps on (at most 4.3 × 10⁻⁴ at 16 steps, in top6); the Task 3 jitter probe reaches 1.7 × 10⁻⁴. **E5 was not run.** At these rates any reasonable rule would agree.

At λ_edge = 3, collapse does appear (45 nodes in top6 at N = 64). E5's rule covered only the default model, so this is reported, not acted on.

---

## 8. Controlled experiments

### 8.1 The bond-loss weight (E2, W6)

**Question.** B suggested that weighting one loss more makes that type sharper and the other type less spread out (W6). E2 varies only λ_edge, with three training seeds per value.

| N = 64, raw | λ = 0.1 | λ = 0.3 | λ = 1 | λ = 3 |
| :--- | ---: | ---: | ---: | ---: |
| Validity, parallel | 0.984 | 0.984 | 0.974 | 0.949 |
| Validity, top6 | 0.892 | 0.913 | 0.849 | 0.697 |
| Struct TV, parallel | 0.046 | 0.043 | 0.047 | 0.055 |
| Struct TV, shape first | 0.136 | 0.151 | 0.209 | 0.238 |
| C5 bonds within 0.005 of 1 (real C5: 0.73) | 0.49–0.52 | 0.38–0.46 | 0.28–0.36 | 0.22–0.25 |
| Average \|bond − 1\|, Task 1 | 0.0109 | 0.0111 | 0.0123 | 0.0148 |
| Task-3 exact match, real shapes | 0.983 | 0.984 | 0.985 | 0.985 |
| CDR, K14 / top6 | 0.989 / 1.013 | 0.986 / 1.018 | 0.975 / 1.015 | 0.970 / 0.993 |

**Pre-registered rule:** supported if a larger λ_edge raises graph sharpness or validity **and** lowers spread; contradicted if spread does not respond.

**Verdict: inconclusive.**
- **The sharpness side fails.** A larger bond weight *lowers* validity and does not sharpen the graphs. Even the clean-shape readout does not improve.
- **The spread side responds weakly, in W6's direction, for two of five graphs.** From λ = 0.3 to 3, K14's CDR falls by 0.016 (2.3 standard errors) and top6's by 0.025 (2.6 standard errors). The others do not move beyond their floors.

**What λ_edge really moves is geometric precision.** The share of precise C5 bonds roughly halves from λ = 0.1 to 3, and the average bond error grows steadily. From λ = 0.3 upward, validity, the shape-first graph error and top6's tight mode all follow precision (below that the order is not monotone: top6 validity is 0.892 at λ = 0.1 against 0.913 at λ = 0.3). So a larger bond weight costs coordinate accuracy without buying better bonds. This is a correlation across training runs, since λ_edge changes the whole loss balance. Also, **the default λ = 1 is not the best tested**: 0.1 and 0.3 are better on validity and precision, and lower values were not tried.

### 8.2 The cost of training for many conditions (E3: W2, W3)

**Question.** What happens if the network is trained only on equal noise times (t, t), and what does the full mixture cost? Three training seeds.

| N = 64, raw | Full mixture | Equal times only |
| :--- | ---: | ---: |
| Parallel validity | 0.974 ± 0.002 | 0.982 ± 0.002 |
| Parallel struct TV | 0.047 ± 0.001 | 0.039 ± 0.002 |
| Parallel CDR | 0.999 | 0.987 |
| Shape-first validity | 0.962 | **0.003** |
| Graph-first struct TV | 0.017 | **0.065** |
| Path P5 bond-angle W1 (Task 2) | 0.026 | **0.137** |

- **W2 confirmed** (descriptively; no rule was written in advance). Without the mixture, the samplers that need other conditions fail. The shape-first cascade collapses (validity 0.003), graph-first's topology degrades, and, for the path graph, bond-angle errors are five times larger (3.3× for the Y-tree, 1.6× for the 5-cycle, unchanged for K14 and top6).
- **W3: a small but real cost.** Under the floor-based rule written in advance, the cost is "not confirmed": the differences in the rule's W1 and CDR metrics are inside the single-cell floors (the ρ = 1 validity floor is exactly 0, so the validity cost is outside it). But a floor is the wrong yardstick for comparing two three-seed averages. By standard errors, the full mixture costs about one point of validity and about 0.008 of struct TV (3–3.5 standard errors). Geometry and spread are unaffected for Task 1's parallel sampler. That is far smaller than B's apparent cost, which bundled several recipe changes.

### 8.3 Keeping the dependence (E4, W8)

**Question.** Does the network keep the right mix of matched and unrelated rows? E4 retrains at ρ = 0.5 (three seeds) and ρ = 0 (one seed), with oracles at the same ρ.

| N = 64 | Trained network | Mean oracle | Sampling oracle | Real data |
| :--- | :--- | :--- | :--- | :--- |
| ρ = 0.5 validity, main samplers | 0.458–0.476 | 0.516–0.525 | 0.509–0.522 | 0.515 |
| ρ = 0.5 validity, shape first | 0.228 (0.440 with tuned readout) | 0.512 | 0.512 | 0.515 |
| ρ = 0 validity, all samplers | 0.034–0.035 | 0.032–0.036 | 0.030–0.033 | 0.031 |

- **At ρ = 0 the network invents no dependence.** Validity matches. The bond–distance table misses its floor, mostly through the averaging cost (at N = 16 network and mean oracle are indistinguishable).
- **At ρ = 0.5 the network loses part of the mix:** 4–6 points too few valid graphs on the three-seed means (2.5–7.0 points in single runs, below the reference in all 12 seed-by-sampler cells), while both oracles keep the real value. For the shape-first cascade most of the loss is the readout problem of §7.4. For the parallel, micro-cascade and interleaved samplers, which reveal bonds along the way from noisy positions, and for graph-first, which does not (its graph stage sees pure-noise positions and still falls to 0.4765 against 0.515), the cause is not identified.
- **Weaker coupling makes averaging cost more.** At N = 16, shape CDR is about 1.0 at ρ = 1 but 0.78–0.80 at ρ < 1 (excluding the shape-first cascade, which is 0.90, 0.88 and 0.78 at ρ = 1, 0.5 and 0; mean oracle 0.78–0.88; sampling oracle 0.96–1.03).
- **For a fixed graph at ρ = 0.5 (Task 2),** the trees are within about 0.03 of the real validity (P5 −0.02, K14 +0.03), while the two cyclic graphs fall well short: C5 0.41 and top6 0.31 against about 0.47 and 0.44 for the sampling oracle (real 0.53 and 0.51). The oracles are bank-limited here (off by up to 0.06), so treat them as a rough baseline. These tightly constrained graphs are where the shortfall is largest, which is consistent with limited precision (not tested at ρ = 0.5).

---

## 9. Verdicts at a glance

| Item | Question | Verdict |
| :--- | :--- | :--- |
| G0 | Does the plumbing reproduce the data with a perfect sampler? | **Pass** at ρ = 1 (rule written in advance). At ρ < 1 no rule was written; three-seed means pass, one seed had a cell at 1.94× the floor. |
| W4 | Does the averaging step break multimodal shapes? | **Supported in part.** Chord-collapse and sampling-oracle parts hold; spread part for 3 of 5 graphs. One-step collapse is forced by symmetry; the evidence is the 4 → 16-step recovery. |
| H1 | Is parallel worse than cascades at low cost? | **Contradicted** (post hoc). Parallel is best up to 32 calls; graph-first is best on topology at 128. |
| W5 | Does the network lose extra spread beyond averaging? | **No B-sized gap** (18 of 20 cells match, none ≤ 0.8×); a consistent 1–7% shortfall in finer measures. |
| Task 3 | Does the network read graphs off shapes correctly? | **Yes** on real shapes; on imperfect shapes only when told an effective noise level. |
| H4 | Does chord collapse persist at many steps? | **No** at the default weight (≤ 6 × 10⁻⁵ from 32 steps on, Tasks 1 and 2); rare collapse at λ_edge = 3. |
| E5 | Architecture-specific symmetry failure? | **Not triggered**, under a rule fixed after one seed's data; it needs ≥ 17 events to fire. |
| W6 | Does the bond weight trade sharpness for spread? | **Inconclusive.** No sharpness gain; spread falls weakly for 2 of 5 graphs. |
| W3 | Does training for many conditions cost accuracy? | **Not confirmed** by the floor rule; **small but real** by standard errors (about one point). |
| W2 | Do samplers need matching training? | **Confirmed** (descriptive). |
| W8 | Is row-level dependence kept? | ρ = 0: yes in validity. ρ = 0.5: **fails, learned**, worst for cyclic graphs. |

---

## 10. What C taught us

### 10.1 The weak links after A, B and C

- **W4, the averaging step, is the main source of lost spread**, now shown on data with several valid shapes, with exact oracles on all three datasets. It dominates at few steps and costs more as the graph constrains the shape less.
- **W5, as a large effect, does not carry over.** With raw weights and a warmed-up EMA, the network adds only a small shortfall.
- **A new, learned-specific weak link: small geometric errors, and how the sampler uses them.** The network's shapes are slightly imprecise, to a large part (about three quarters in the one-call test) because of its accuracy at very low noise. That shows up as near-miss clashes for every sampler and as failures in top6's tight mode. When a sampler then treats a generated shape as exact, a readout that relies on fine detail turns the imprecision into large graph errors. Stating an effective noise level removes most of the damage, at some cost in validity.
- **Sampler choice depends on budget.** Parallel is best at low cost, graph-first at high cost, because it never reads bonds off its own imperfect shape.

### 10.2 Candidate research problems

These are questions, not claimed contributions. A literature review (22 November) found the single-type versions known: the averaging cost matches Analytic-DPM's theory (which works out how much randomness a reverse step must add to keep the right variance), and the "generated input treated as exact" problem resembles conditioning augmentation in cascaded diffusion (adding slight noise to a first stage's output before the next stage uses it).
1. **P1, few-step spread at the sampler level.** Reverse steps that keep the right spread when the possible answers form several branches or follow a symmetry. The mean and sampling oracles bound what any such step can achieve.
2. **P6, conditioning on generated values with the right uncertainty.** When one type is conditioned on a generated value of the other, the noise level it is told matters a great deal. How to set it in a principled way, and how to avoid the validity cost, is open. Datasets D and E tested this most directly.
3. **P5, low-noise precision of learned denoisers,** wherever the discrete state is written finely into the continuous one. C's fingerprint is specific to its generator, so this needs other data before it can be called general.
4. **P4, oracle-anchored evaluation:** floors, raw vs EMA, joint metrics, equal-cost comparisons, held-out tuning, and count-based tests for rare events.

### 10.3 What C handed to Dataset D

- Build exact oracles before training: the sampling oracle as the gate, the mean oracle as the W4 baseline.
- Score raw and EMA weights from the first run; compare samplers at equal network calls.
- Before training, measure how finely the data write the discrete state into the continuous one, and include a metric at that scale.
- When a sampler conditions on its own generated values, test the noise level it reports, tuned on held-out data.
- Fix every test's statistical form and threshold before the data exist.

These went into the [D specification §9](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md) and the [D plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md).

---

## 11. Limits and open questions

**Limits**
- **The fingerprint is specific to this generator.** The 0.005 bond precision comes from a fixed 120-step relaxation. Data without it may not show the readout failure, and the 0.005 threshold was chosen after seeing the data.
- **The oracle is exact for the bank, not the true distribution.** At low noise it snaps to single rows, which flatters its validity and makes its large-step costs a lower bound. The fixed-graph banks and Task-2 references are small.
- **One architecture.** E5 did not run.
- **Correlational links.** The connection between bond precision, near-miss clashes and training choices rests on the E2 correlation across runs. The readout tests (§7.4) are controlled: only the stated noise level changes.
- **Exploratory analyses,** decided after the main results: Task 3, the equal-cost reading of H1, λ_edge = 0.1, the 0.005 precision measure, the top6 form split and the one-call clean-up. The tuned readout level and the precision check were written in advance.
- **Many cells, no multiplicity correction;** one training seed for E4 at ρ = 0.

**Open questions** (all runnable on the existing networks unless noted)
- Confirm the one-call clean-up: choose its noise level on held-out data, report once, and test calibrated denoising against a learned pull towards common shapes.
- Set the readout noise level from the sampler's own error estimate, and test whether a small t_X > 0 helps the other samplers' final bond-revealing steps.
- Build larger fixed-graph references and banks by relabelling every matching row of the pool.
- Try bond weights below 0.1 (needs training).
- Test on data without the bond fingerprint (needs new data). Dataset D partly played this role.

---

## Appendix A. Reproducing

Run from the repository root. Cluster jobs are submitted from the login node; sync with `scripts/soc_push_dataset_c.sh` and `scripts/soc_pull_dataset_c.sh`.

```bash
python -m pytest -q tests/                                   # tests

# Oracles, training and evaluation (cluster)
sbatch --array=0-2 scripts/submit_c_e0.sh                    # E0 oracles and gate (tasks 3 and 4, the X-first seed check and N = 128, need --array=3,4)
scripts/submit_c_e1_e4.sh                                     # E1-E4 training runs (e1_seed43/44, e2_lam0.3_seed42, e2_lam3_seed42, e3_diagonal_seed42, e4_rho0.5/0.0_seed42;
                                                              #   e1_seed42 ran via `submit_c_train.sh run e1_seed42 42 100000`; e3_diagonal_seed43/44 and the readout
                                                              #   and oracle_rho_seeds runs via `submit_c_remaining.sh`; the rho < 1 oracles via `submit_c_eval.sh oracle_rho | oracle_task2_rho`)
scripts/submit_c_followup.sh                                  # replication runs
scripts/submit_any_gpu.sh --opt --cpus-per-task=16 --opt --mem=96G \
  scripts/submit_c_eval.sh pack <run> [<run> ...]            # full evaluation
scripts/submit_any_gpu.sh --opt --cpus-per-task=24 --opt --mem=128G \
  scripts/submit_c_eval.sh followup <run> [<run> ...]        # Task 3, N = 128, saved samples
scripts/submit_c_checks.sh                                    # precision check + tuned readout

# Summaries and analyses (local)
python -m scripts.eval_dataset_c_learned summarize --label e1 --runs e1_seed42 e1_seed43 e1_seed44
python -m scripts.analyze_dataset_c_followups {nfe,ess,precision,top6,causes,readout} ...
python -m scripts.c_precision_checks summary --runs e1_seed42 e1_seed43 e1_seed44
python -m visualization.plot_dataset_c_reverse
```

**Compute:** training about 21–29 min per run on one H100 NVL (a MIG slice for most runs; about 7.4 GPU-hours for all 19 runs; the pilot used an A100); full evaluation about 29 min per run; follow-up checks about 35 GPU-minutes in total.

**Records:** results in `outputs/dataset_c/eval/summary_*.json` (tables in `summary_*.txt`), oracle sweeps in `outputs/dataset_c/e0/`, follow-up analyses in `outputs/dataset_c/eval/`. Volume: 19 trained networks, 7,980 trained-network cells in the standard grid (the files hold 8,070 rows, including extra N = 128 rows), and 1,269 oracle cells plus 4 bank-doubling cells (the count was 989 before the ρ < 1 oracles gained two more seeds).

**Checks:** an audit after E0, an audit against the specification and result files, the independent verification, and two external scientific reads. Code checks include bitwise-exact training resume and the full test suite (198 tests at the time).

## Appendix B. Code map

| What | Where |
| :--- | :--- |
| Configuration | `configs/dataset_c_config.py` |
| Generator, relaxation, validity helpers | `datasets/dataset_c.py` |
| Noise-time mixture | `processes/time_mixture_c.py` |
| Network | `models/graph_transformer.py` |
| EMA (with warm-up) | `models/ema.py` |
| Training | `scripts/train_dataset_c.py` |
| Samplers | `samplers/graph_samplers.py` |
| Bank oracles | `samplers/graph_bank_oracle.py` |
| Metrics and floors | `evaluation/graph_metrics.py`, `evaluation/graph_task3.py` |
| Loss floor from the oracle | `evaluation/denoising_floor.py` |
| Oracle sweep (E0) | `scripts/run_dataset_c_oracle_sweep.py` |
| Evaluation and verdict readings | `scripts/eval_dataset_c_learned.py` |
| Follow-up analyses | `scripts/analyze_dataset_c_followups.py`, `scripts/c_precision_checks.py` |
| Figures | `visualization/plot_dataset_c_reverse.py` |

## Appendix C. Figures

| Figure | Content |
| :--- | :--- |
| fig37 | Noising along the paths the samplers reverse (§2.1) |
| fig32, fig32g | Reverse paths for the trained network and both oracles (parallel; shape first) |
| fig33 | Final samples at N = 1, 2, 4, 16, 64 (§6.1) |
| fig34, fig35, fig36 | Task 1 (fig34), Task 2 (fig35) and the seed-42 E2/E3 Task-1 curves (fig36) against N, with floor bands |
| c_geometry_design, c_results_exact_vs_learned, c_interface_fixes | Summary figures from the discussion brief |

The fig32 and fig33 `.npz` files are in `outputs/dataset_c/figures/` and fig37's is in `figures/`; fig34–36 are drawn from the summary JSONs and have none.

> End of the document.
