> Plain text version of "Dataset C: Graph Topology and Continuous Geometry", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22.html)

### 6.3 Topology given geometry (Task 3), and how generated geometry is read

Task 3 asks for p(C | X): a graph for given clean coordinates. The test is distribution-level: if C is drawn from p(C | X) for reference geometry X, the pair (C, X) has the reference joint law, so the Task-1 metrics and floors apply unchanged. At ρ = 1, phantom bonds (edges on pairs that cannot be bonded) and off-support graphs must be exactly zero. The network is called with t_X = 0, that is, told the geometry is exact.

**At clean geometry the learned readout is as good as the true graphs** (3 training seeds, N ≥ 16):

| Metric | Learned | True graphs | Compatible prior | q95 floor |
|:--|:--|:--|:--|:--|
| validity | 1.000 | 1.000 | 1.000 | 0 |
| phantom-bond rows | 0 | 0 | 0 | 0 |
| off-support graphs | < 0.0001 | 0 | 0 | 0 |
| struct TV | 0.010 | 0.010 | 0.247 | 0.0147 |
| topology TV | 0.109 | 0.109 | 0.251 | 0.1205 |
| contingency TV | 0.0026 | 0.0027 | 0.038 | 0.0045 |
| exact match with the true graph | 0.984 | 1 | 0.46 | — |

**The readout leans on a fingerprint in the data.** By the constraints alone, p(C | X) is multimodal: 64% of reference geometries admit more than one compatible graph. Yet the network recovers the exact true graph 98.4% of the time, for every edge-loss weight. The reason is a fingerprint of the data generator:
- The geometry is relaxed for 120 optimiser steps with a bond term that pulls each bond to exactly length 1.
- As a result, 82.8% of reference bonds lie within 0.005 of 1 (median deviation 0.00015).
- Unbonded pairs in the bondable range spread across the whole band (median deviation 0.074).
- A simple threshold on |d − 1| already recovers 73–78% of whole graphs.

This is part of the true p(C | X), but it means topology is written into geometric detail at the 0.005 scale, below what the standard metrics resolve. The learned geometry does not reproduce it: 28–36% of learned C5 bonds lie within 0.005, against 73% in that reference.

**Reading generated geometry: the stated noise level is what matters.** When geometry is imprecise and the network is told it is exact, the readout fails. Told an effective noise level instead, it recovers.

| Geometry read (learned readout, N = 64) | struct TV, told exact (t_X = 0) | struct TV, told noisy |
|:--|:--|:--|
| reference geometry + jitter 0.02 | 0.243 | **0.008** (t_X = 0.02; true graphs 0.010) |
| reference geometry + jitter 0.05 | 0.316 | **0.014** (t_X = 0.05) |
| mean oracle's imprecise X-first geometry (N = 16) | 0.186 | **0.029** (t_X = 0.01; the bank's own readout 0.067) |
| exact reference geometry | **0.010** | 0.034 (t_X = 0.02) |

The readout itself is sound; it fails only when imprecise geometry is declared exact. On exact geometry any t_X > 0 makes it worse.

**The same change repairs most of the X-first cascade,** whose second stage reads edges off its own generated geometry. The noise level was chosen on a held-out split by a fixed rule (the lowest topology error at N = 64), which picked t_X = 0.03, and was then reported once on the reference:

| X-first cascade, N = 64 | told exact (t_X = 0) | tuned (t_X = 0.03) |
|:--|:--|:--|
| struct TV, ρ = 1 | 0.209 | **0.052** |
| validity, ρ = 1 | **0.962** | 0.929 |
| validity, ρ = 0.5 (reference 0.515) | 0.228 | **0.440** |
| contingency TV, ρ = 0.5 | 0.099 | **0.026** |

The topology gain costs 3.3 points of validity at ρ = 1, because the readout now accepts slightly imperfect bonds. The level is an effective, calibrated value, not a model of the error: generated errors are not Gaussian forward noise.

**At ρ = 0.5,** learned p(C | X) needs many steps but matches the reference by N = 64:

| ρ = 0.5 | N = 1 | N = 16 | N = 64 | Reference |
|:--|:--|:--|:--|:--|
| validity | 0.296 | 0.485 | 0.513 ± 0.003 | 0.516 |
| phantom-bond rows | 0.70 | 0.51 | 0.487 | 0.484 |
| off-support graphs | 0.44 | 0.023 | 0.004 | 0 |
| struct TV | 0.53 | 0.045 | 0.010 | 0.013 (true graphs) |

At ρ = 1, p(C | X) is close to a point mass, so one step drawing edges independently is enough. At ρ = 0.5 any geometry may belong to a decoupled row, the posterior spreads over many correlated graphs, and the reverse process needs many unmasking steps to build those correlations.

### 6.4 Where the precision is lost

Two checks on the trained models separate the network's own accuracy from the sampling trajectory. No model was retrained.

**Denoising true geometry.** Reference rows were noised to small t_X and denoised with one network call, as the sampler's last step does. At t_X = 1/64 (the last call of a 64-step run), with the true graph, 58% of output bonds lie within 0.005 of length 1, against 83% in the data and 51% in generated samples. Validity is 0.987.
- **The network is the larger part.** About three quarters of the precision gap, and half of the validity gap, appear even from true inputs; the trajectory adds the rest.
- **Without the graph it is worse:** with all edges masked, 41% of bonds are precise. That is consistent with the X-first cascade's geometry being the least precise.
- **Rule outcome:** the pre-registered reading classes this as "mixed" (60% and 0.99 were needed to call the network accurate).

**Refinement does not help.** Re-noising finished samples to t ∈ {0.02, 0.05} and running 4 or 16 more steps makes them worse; for example, parallel validity falls from 0.974 to 0.957.

**One call at a larger stated noise level does help** (exploratory: planned, but its reading was not pre-registered). Feeding a finished sample to the network *as if* it carried noise at t = 0.05, with no noise added, and keeping the network's estimate, removes about half of the clashes:

| Validity, N = 64 | parallel | C-first | X-first | Task 2 top6 | top6 far-hub mode |
|:--|:--|:--|:--|:--|:--|
| sample as generated | 0.974 | 0.977 | 0.962 | 0.849 | 0.49 |
| after one call at t = 0.05 | **0.987** | **0.987** | **0.993** | **0.976** | **0.93** |

The graph is held fixed, so topology metrics do not change. The correction makes each graph and its geometry consistent; it does not repair a graph drawn from the wrong distribution. It costs one extra network call and slightly lowers spread (parallel shape CDR 0.985 against 0.999).

**A possible reading.** The network corrects errors up to the noise level it is told about. At the last step of a 64-step run (nominal noise SD about 0.016), the generated sample carries larger errors than that, so it under-corrects. Told a larger level, one call removes most near-miss clashes. Multi-step refinement adds fresh noise and ends at very small t, where the network barely corrects. This would also explain why top6's far-hub validity falls with more steps: the final call then happens at a smaller t.

An alternative is that the call acts as a learned projection towards common configurations, whatever the input's true error. The experiments do not separate the two.

### 6.5 Rare chord collapse and the E5 trigger

The specification called for the EGNN control only if E1 showed "a learned chord-collapse rate above the posterior-sampling oracle's at N ≥ 32". The sampling oracle never collapses, so the rule needs a statistical form. It was set as a one-sided exact conditional binomial test on pooled counts at p < 0.01. **That form was fixed after the first training seed's data had been seen.** Read literally, the specification's wording would have fired on single events.

Pooling 9 learned runs against 3 oracle runs, a cell needs at least 17 events to trigger. No cell does: the largest counts are 3 collapsed nodes, among about 110,000 degree-2 nodes in Task 1 and 54,000 in Task 2 (p ≥ 0.41). Learned chord collapse in Task 1 is at most 2 × 10⁻⁴ at any N ≥ 16. **E5 was not run;** at these rates the conclusion would hold under any reasonable reading, but the formal verdict depends on the post-hoc form.

At λ_edge = 3 collapse does appear: 45 nodes in Task 2 top6 at N = 64 (seeds 10 / 35 / 0, p < 10⁻⁴) and 24 in the Task-1 X-first cascade at N = 32 (p = 0.0009, which would not survive a correction for the 20 cells tested). The E5 rule applies to E1 only, so these are reported, not acted on.

---

## 7. Loss balance (E2)

E2 changes only λ_edge, with three training seeds at each weight (λ = 1 is E1):

| Metric (N = 64, raw) | λ = 0.1 | λ = 0.3 | λ = 1 | λ = 3 |
|:--|:--|:--|:--|:--|
| validity, parallel | 0.984 ± 0.001 | 0.984 ± 0.003 | 0.974 ± 0.002 | 0.949 ± 0.006 |
| validity, Task 2 top6 | 0.892 ± 0.033 | 0.913 ± 0.014 | 0.849 ± 0.010 | 0.697 ± 0.022 |
| validity, Task 2 C5 | 0.993 | 0.992 | 0.988 | 0.954 |
| struct TV, parallel | 0.046 | 0.043 | 0.047 | 0.055 |
| struct TV, C-first | 0.019 | 0.018 | 0.017 | 0.018 |
| struct TV, X-first | 0.136 ± 0.013 | 0.151 ± 0.009 | 0.209 ± 0.025 | 0.238 ± 0.014 |
| C5 bonds within 0.005 of 1, per seed (reference 0.73) | 0.49–0.52 | 0.38–0.46 | 0.28–0.36 | 0.22–0.25 |
| Task 3 exact match, reference geometry | 0.983 | 0.984 | 0.985 | 0.985 |
| shape CDR, parallel | 0.988 | 0.994 | 0.999 | 0.980 |
| Task 2 CDR, K14 / top6 | 0.989 / 1.013 | 0.986 / 1.018 | 0.975 / 1.015 | 0.970 / 0.993 |
| Task 2 CDR, C5 / Ytree | 0.996 / 0.991 | 0.996 / 0.993 | 0.991 / 0.989 | 0.990 / 0.982 |

The pre-registered reading was "supported" if raising λ_edge raises topology sharpness or validity *and* lowers CDR, and "contradicted" if CDR does not respond.

**W6: inconclusive, and B's trade-off does not reproduce.**
- **No sharpness or validity gain:** a larger edge weight lowers validity and does not sharpen topology. That is the reverse of the predicted gain.
- **CDR responds only weakly,** in W6's direction, and in two of five topologies. From λ = 0.3 to 3, K14 falls by 0.016 (1.4× its floor, 2.3 SE, monotone in λ) and top6 by 0.025 (3.2× its floor, 2.6 SE). C5 and the Y-tree fall within their floors, P5 does not move, and Task-1 CDR shows no trend.

**λ_edge goes together with geometric precision.**
- The share of precise C5 bonds roughly halves from λ = 0.1 to 3, with no overlap between neighbouring weights. Task-1 mean bond residual moves the same way, while angle and non-edge W1 hardly change.
- Validity, the X-first error and top6's rigid mode follow precision, while the readout on clean geometry does not change. So a larger edge weight costs coordinate accuracy without improving the edges.
- This is a correlation across training runs: λ_edge changes the whole loss balance.

**The default weight is not the best tested.** λ = 0.1 and 0.3 tie on validity (0.984) and on parallel and C-first topology, and λ = 0.1 places bonds more precisely. Lower weights were not tried. Curves are in fig36.

---

## 8. The cost of supporting conditional generation (E3)

E3 trains on the diagonal (t, t) only, with three training seeds:

| Metric (N = 64, raw) | Full mixture (E1) | Diagonal only (E3) | q95 floor |
|:--|:--|:--|:--|
| parallel angle W1 | 0.026 ± 0.002 | 0.024 ± 0.003 | 0.0098 |
| parallel non-edge W1 | 0.026 ± 0.003 | 0.025 ± 0.003 | 0.0112 |
| parallel struct TV | 0.047 ± 0.001 | 0.039 ± 0.002 | 0.0147 |
| parallel shape CDR | 0.999 ± 0.011 | 0.987 ± 0.014 | 0.0438 |
| parallel validity | 0.974 ± 0.002 | 0.982 ± 0.002 | — |
| micro-cascade / interleaved struct TV | 0.036 / 0.049 | 0.030 / 0.036 | 0.0147 |
| micro-cascade / interleaved validity | 0.977 / 0.977 | 0.985 / 0.985 | — |
| X-first validity | 0.962 | **0.003** | — |
| C-first struct TV | 0.017 | **0.065** | 0.0147 |
| Task 2 P5 / Ytree angle W1 | 0.026 / 0.018 | **0.137** / **0.059** | — |

**W3: not confirmed under the floor-based rule, but a small cost is real.** Geometry and spread do not differ. Topology error and validity are about one point worse under the full mixture for the near-diagonal samplers (3–3.5 SE), inside the floors.

**W2: confirmed (descriptively; no criterion was pre-registered).** Without the mixture the off-support samplers fail:
- the X-first cascade collapses (validity 0.003, chord collapse 12–16%);
- C-first topology degrades;
- graph-conditioned geometry is distorted, with bond-angle error 5× higher for P5, although its graphs stay valid.

---

## 9. Dependence structure (E4)

E4 retrains the E1 configuration at ρ = 0.5 (three seeds) and ρ = 0 (one seed), with mean and sampling oracles at the same ρ. "Main samplers" are parallel, C-first, micro-cascade and interleaved.

| N = 64 | Learned | Mean oracle | Sampling oracle | Reference (q95) |
|:--|:--|:--|:--|:--|
| ρ = 0.5 validity, main samplers | 0.458–0.476 | 0.515–0.525 | 0.509–0.522 | 0.515 (0.012) |
| ρ = 0.5 validity, X-first | **0.228** ± 0.039 (0.440 with tuned readout) | 0.512 | 0.512 | 0.515 |
| ρ = 0.5 contingency TV, main samplers | 0.016–0.020 | 0.011–0.012 | 0.003–0.005 | (0.0077) |
| ρ = 0 validity, all samplers | 0.034–0.035 | 0.032–0.036 | 0.030–0.033 | 0.031 (0.005) |
| ρ = 0 contingency TV | 0.017–0.019 | 0.011–0.016 | 0.002–0.005 | (0.0055) |

- **At ρ = 0 the model does not invent dependence in validity.** The edge–distance joint misses its floor, mostly through the posterior-mean cost: at N = 16 the learned model and mean oracle are indistinguishable, and at N = 64 the learned excess is 0.002–0.008.
- **At ρ = 0.5 the learned model loses part of the mixture,** with 4–6 points too few valid graphs (about 2.5 at ρ = 1). The oracles keep the reference, and all three seeds show the deficit.
  - *X-first:* most of its larger failure comes from reading generated geometry as exact (§6.3).
  - *Main samplers:* these unmask edges along the trajectory from noisy coordinates. Task 3 rules out only the clean-geometry readout as the cause.
- **Weaker coupling raises the posterior-mean cost.** Shape CDR at N = 16 is 0.99–1.01 at ρ = 1, but about 0.78–0.80 at ρ < 1 for the learned model and 0.78–0.88 for the mean oracle, while the sampling oracle stays at 0.96–1.03. By N = 64 the learned CDR sits up to 0.07 below the mean oracle's in 4 of 5 samplers: within the ±0.1 band, but consistent in direction.

**Graph-conditioned geometry at ρ = 0.5 (Task 2).** A fixed graph's geometry is half coupled and half unrelated, so reference validity is about 0.51–0.53:

| ρ = 0.5, N = 64 | Validity: learned / mean oracle / sampling oracle / reference | CDR: learned / mean oracle / sampling oracle |
|:--|:--|:--|
| P5 | 0.50 / 0.50 / 0.50 / 0.52 | 0.971 / 0.989 / 1.012 |
| K14 | 0.53 / 0.56 / 0.55 / 0.51 | 0.920 / 0.869 / 0.909 |
| C5 | **0.41** / 0.49 / 0.47 / 0.53 | 0.974 / 1.008 / 1.053 |
| Ytree | 0.51 / 0.51 / 0.51 / 0.52 | 0.966 / 0.960 / 0.998 |
| top6 | **0.31** / 0.47 / 0.44 / 0.51 | 0.946 / 0.897 / 0.929 |

- **The oracles are bank-limited here,** off by up to 0.06 in validity, so they are a rough baseline.
- **The trees are at the reference.**
- **The two cyclic topologies are well short,** even against the oracles: about 6 and 13 points below the sampling oracle. They are the tightly constrained topologies the learned geometry cannot reproduce precisely, now compounded by the mixture.
- **No topology shows a clear learned spread deficit.**
- **At ρ = 0,** learned validity is within the floors for every topology.

---

## 10. Verdicts

| Item | Question | Verdict | Section |
|:--|:--|:--|:--|
| G0 | Do the samplers reproduce the reference with an exact posterior sampler? | **Pass** at ρ = 1 (pre-registered); also at ρ < 1 on three seeds | §4 |
| W4 | Does the mean kernel over-concentrate multimodal posteriors? | **Supported in part**: chord-collapse and sampling-oracle clauses met; CDR clause met for 3 of 5 topologies; cost grows as ρ falls | §5.1, §9 |
| H1 | Is parallel sampling worse than cascades at matched NFE and low budget? | **Contradicted** (post-hoc reading): parallel has the highest validity up to 32 NFE; C-first is best on topology at 128 | §5.3 |
| W5 | Does the learned denoiser under-disperse beyond the mean oracle? | **No W5-sized gap** (18 of 20 cells match, none ≤ 0.8×); a 1–7% shortfall in finer measures | §6.1, §9 |
| Task 3 | Does the learned model sample p(C \| X) correctly? | **Yes** on clean geometry at ρ = 1, and by N = 64 at ρ = 0.5. On imprecise geometry, only when told an effective noise level | §6.3 |
| H4 | Does chord collapse persist at large N? | **No** at the default weight (≤ 2 × 10⁻⁴); rare collapse at λ_edge = 3 | §6.5 |
| H3 / E5 | Is there an architecture-specific symmetry failure? | **Not triggered** under the post-hoc form of the rule; EGNN not run | §6.5 |
| W6 | Does λ_edge trade topology sharpness against dispersion? | **Inconclusive**: no sharpness or validity gain; CDR falls weakly in 2 of 5 topologies | §7 |
| W3 | Does supporting the conditionals cost unconditional fidelity? | **Not confirmed** under the floor rule; a small real cost (about one point of validity and topology error) | §8 |
| W2 | Do samplers need matching training support? | **Confirmed** (descriptive): off-support samplers fail | §8 |
| W8 | Do samplers preserve row-level dependence? | ρ = 0: validity passes, joint misses mostly through the mean step; ρ = 0.5: **fails, learned**, worst for cyclic topologies | §9 |
| H2 | MLP vs Transformer | Not run, by design | — |

---

## 11. What Dataset C changes

### 11.1 The weak links after A, B and C

- **W4 is established on multimodal relational geometry,** confirmed with exact oracles on all three datasets. It is the dominant error at low budgets, and its cost grows as the conditional law of the continuous state becomes broader and more multimodal.
- **W5, as a large effect, does not generalise.** With raw weights and EMA warm-up the learned denoiser does not under-disperse beyond the mean oracle by a B-sized margin. P1 should be framed around W4.
- **W6 is not supported.** A larger edge weight costs geometric precision without sharpening topology.
- **W3 is small when isolated as a single variable,** consistent with B's larger apparent cost coming from bundled protocol changes.
- **A new, learned-specific weak link: small geometric errors, and how the sampler conditions on them.** The learned geometry is slightly imprecise, mainly through the network's accuracy at very low noise. That shows as near-miss clashes for every sampler, and as failures in the low-clearance top6 mode. When a sampler then treats generated geometry as exact, a readout that relies on fine detail turns the imprecision into large topology errors. An effective noise level for the generated value removes most of them, at a cost in validity.

### 11.2 Candidate research problems

These are research questions, not claimed contributions; the literature review follows Dataset D.

1. **P1: sampler-level dispersion.** The posterior-mean reverse kernel loses spread and validity at few steps even with a perfect denoiser. Candidate directions are moment-matched or covariance-aware reverse steps, learned reverse variances, and sample-predicting denoisers. The mean and sampling oracles bound what any of them can achieve.
2. **P6: uncertainty-aware conditioning on generated values.** When one modality is conditioned on a generated value of the other, the stated noise level of that value matters a great deal.
   - In C, a fixed effective level cuts the X-first topology error by a factor of four, and one call at a larger stated level repairs many clashes.
   - Open: how to set the level in a principled way, from the sampler's own error or learned, and how to avoid the validity cost.
   - This is the problem the next dataset tests most directly.
3. **P5: low-noise precision of learned joint denoisers.** The network recovers only part of the data's fine geometric detail even from true inputs. It matters wherever the discrete state is encoded finely in the continuous one. C's fingerprint is generator-specific, so this needs a second dataset before it can be called general.
4. **P4: oracle-anchored evaluation.** Finite-sample floors, raw against EMA weights, joint metrics, matched-NFE comparison, held-out tuning and count-based tests for rare events.

### 11.3 Implications for Dataset D

- Build exact oracles before training: the sampling oracle as the gate, and the mean oracle as the W4 baseline.
- Evaluate raw and EMA weights from the first run, and compare samplers at matched NFE.
- Measure how finely the data encode the discrete state in the continuous state before training, and include a metric at that scale.
- When a sampler conditions on its own generated values, test the stated noise level of that context, tuned on held-out data.
- Fix the statistical form of every test, and every verdict threshold, before the data exist.

These are written into the [D specification §9](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md) and the [D plan](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md).

### 11.4 Framing for discussion

> We investigated hybrid diffusion across analytically tractable mixtures, nonlinear tabular distributions and constrained graph–geometry data. A posterior-mean reverse step loses spread and joint consistency at few steps. This is a property of the mean step itself, confirmed with exact oracles on all three datasets, and it is the dominant error at low budgets. Sequential sampling is not universally better at matched compute. In graph–geometry generation, the learned model captures the global structure and the conformational diversity. Yet small geometric errors cause substantial topology errors when generated coordinates are treated as exact. Telling the model that the generated coordinates are slightly noisy largely removes those errors, at a small cost in validity. Both findings can be seen as a single best guess used where uncertainty should be carried forward: within a modality (the mean step) and between modalities (the exact-context readout). Whether one mechanism explains both is a research hypothesis. We are now testing whether the second effect persists when discrete and continuous variables depend on each other over time.

Three qualifications go with it:
- **C neither tests nor rules out a coupled forward process.** It shows only that the dominant errors here do not call for one.
- **The low-budget advantage of parallel sampling is a comparison between samplers that all fail** through the mean step.
- **The noise-level corrections are effective heuristics, not models of the error.** The one-call correction is exploratory, and it leaves topology unchanged.

---

## 12. Open questions

Each of the following can be run on the existing models without retraining, except where noted:
- **Confirm the one-call correction:** choose its noise level on the held-out split by a fixed rule, report it once, and evaluate validity, topology, spread and the geometry metrics together. Test whether it acts as calibrated denoising or as a learned projection.
- **Set the conditioning noise level during sampling,** from the sampler's own estimate of its error. Rerun the X-first cascade against C-first at matched NFE up to 128, and check whether a small t_X > 0 helps the other samplers' final edge-unmasking steps.
- **Larger fixed-topology references and banks,** built by relabelling every isomorphic row of the pool, to remove the Task-2 small-sample offsets. This would mean rescoring Task 2.
- **Edge weights below 0.1** (needs training): precision and the X-first error are still improving at λ = 0.1.
- **A dataset without the bond-length fingerprint** (needs new data and training), to test whether the precision and readout findings depend on it. Dataset D partly plays this role.

---

## 13. Limitations

- **Generator-specific fingerprint.** The 0.005 bond precision comes from the generator's fixed relaxation. Data without such a fingerprint may not show the same readout failure, and the 0.005 threshold was chosen after seeing the data.
- **Empirical-bank oracle.** It is exact for the bank's law, not the true law. At low noise it snaps to single items, so its near-perfect validity partly reflects the bank, and the large-N W4 cost is a lower bound. The fixed-topology banks and the Task-2 references are small, and the C5 reference is an atypical labelled version.
- **One architecture.** E5 was not run, so the findings are for one relational Transformer.
- **Correlational links.** The connection between bond precision, near-miss clashes and training choices rests on the E2 correlation across runs. The readout tests are controlled (only the stated noise level changes).
- **Exploratory analyses.** Task 3, the matched-NFE reading of H1, λ_edge = 0.1, the precision metric, the top6 mode split and the one-call correction were decided after the main results. The tuned readout noise level and the precision check were pre-registered.
- **Post-hoc test form for E5.** The rule's statistical form was fixed after one seed's data were seen, and it needs at least 17 events to trigger.
- **Floors and multiplicity.** Floors describe single cells. Seed SEs are given for differences between means. Many cells are compared without a multiplicity correction.
- **Single training seed for E4 at ρ = 0.**
- **Reconstructed counts and mixed hardware.** Early Task-1 chord-collapse counts are reconstructed from stored rates. Training ran on A100s, H100 slices and partly Apple MPS, all fp32 with TF32 off, so hardware affects only rounding.

---

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-3-of-3.md
