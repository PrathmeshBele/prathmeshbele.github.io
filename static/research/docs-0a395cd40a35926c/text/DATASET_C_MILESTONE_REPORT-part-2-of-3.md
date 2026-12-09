> Plain text version of "Dataset C: Graphs and Their Shapes", part 2 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-3-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_MILESTONE_REPORT.html)

### 4.2 Metrics

All in `evaluation/graph_metrics.py` unless noted:

| Metric | What it checks | Code |
| :--- | :--- | :--- |
| Validity | share of rows meeting every rule | `whole_graph_validity` |
| Chord collapse | share of two-bond nodes with both bonds too short | `chord_collapse_counts` |
| Struct TV | error in the mix of graph classes | `evaluate_joint` (class proportions from `struct_class_props`) |
| CDR | spread of the 10 distances vs real | `cdr_fixed_topology`, `cdr_by_group` |
| Bond-angle W1, non-edge W1 | errors in the distributions of bond angles and unbonded distances | `evaluate_joint` |
| Contingency TV | whether bonds sit at the right distances | `relational_contingency` |
| Task-3 metrics | readout quality, "phantom" bonds on pairs too far apart | `evaluate_conditional_topology` |

The key definitions, written out:

- **Chord collapse.** A two-bond node $i$ with neighbours $j, k$ is collapsed when both bonds are too short: $d_{ij} < 0.85$ and $d_{ik} < 0.85$ (that is, below $1 - 0.15$).
- **Struct TV.** With $\pi^{\text{gen}}$ and $\pi^{\text{ref}}$ the shares of rows in the five graph classes (path, branched tree, connected with 5 edges, connected with 6 edges, other):

  $$\text{Struct TV} = \tfrac12 \sum_{\text{class}} \big\lvert \pi^{\text{gen}}_{\text{class}} - \pi^{\text{ref}}_{\text{class}} \big\rvert.$$

- **CDR.** With $D \in \mathbb{R}^{10}$ the vector of all pairwise distances of a row:

  $$\mathrm{CDR} = \frac{\operatorname{tr}\operatorname{Cov}^{\text{gen}}(D)}{\operatorname{tr}\operatorname{Cov}^{\text{ref}}(D)}.$$

  On Task 2 this is computed per fixed graph, with $D$ in node-pair order. On Task 1 the same graph shape can appear with different node labels, so "shape CDR" first sorts each row's distances, $D^{\uparrow} = \mathrm{sort}(D)$, which does not depend on the labels. It then takes the median over unlabelled shapes $s$ with at least 30 rows on each side:

  $$\text{shape CDR} = \operatorname{median}_s \frac{\operatorname{tr}\operatorname{Cov}^{\text{gen}}\big(D^{\uparrow} \mid \text{shape } s\big)}{\operatorname{tr}\operatorname{Cov}^{\text{ref}}\big(D^{\uparrow} \mid \text{shape } s\big)}.$$

**Floors** (`compute_floors`): for each metric $m$ with target value $m^*$ (0 for distances, 1 for ratios, the reference value for validity at ρ < 1), 200 genuine samples $S_1, \dots, S_{200}$ of the evaluation size are scored against the reference, and

$$\text{floor}(m) = q_{0.95}\big(\lvert m(S_r) - m^* \rvert : r = 1, \dots, 200\big),$$

the 95th percentile of their errors. At ρ = 1: struct TV 0.015, CDR 0.044, bond-angle W1 0.010, contingency TV 0.0045, validity and chord collapse exactly 0. A floor describes one cell. To compare two averages over seeds, we use the seeds' standard error instead.

**Seeds.** Learned values average **3 training seeds × 3 evaluation seeds** (± is the standard error over training seeds). The one exception is the ρ = 0 dependence run (E4, §4.3), with one training seed. Oracle values average 3 evaluation seeds.

**Predictions first.** Every main rule (the gate, W4, W5, W6, W3 and the Task-3 readings) was written in the research log before its data existed. Where a reading was decided afterwards, it is labelled **post hoc** below.

### 4.3 The experiments

| Experiment | Question | What changes |
| :--- | :--- | :--- |
| E0 | Is the machinery sound, and what does a *perfect* denoiser do? | nothing (oracles only) |
| E1 | Does the trained network add error beyond the mean oracle? | nothing; 3 training seeds |
| E2 | Does the bond-loss weight trade graph sharpness against spread (W6)? | λ_edge ∈ {0.1, 0.3, 1, 3} |
| E3 | What does training for many noise conditions cost (W2, W3)? | full mixture vs equal times only |
| E4 | Is the row-level dependence kept (W8)? | ρ ∈ {1, 0.5, 0} |
| E5 | Is there an architecture-specific symmetry failure? | a rotation-aware network, only if triggered |

---

## 5. Step one: checking the plumbing (gate G0)

Before any trained network was looked at, the sampling oracle was run through all 5 samplers at all 7 step counts (1 to 64). It had to reproduce the real data on validity, topology, spread and bond angles. The rule, written in advance: no value above 1.5 × its floor, and at most 14 of the 140 tests above the floor.

**At ρ = 1 the gate passed.** Against the 20-repeat floors of the time, 10 of 140 tests were above the floor, the largest by a factor of 1.19 (graph-first, N = 64, bond-angle W1), and none above 1.5×; against the later 200-draw floors used elsewhere in this report it is 7 of 140 and 1.11. The gate used one evaluation seed (11001), and, according to its log, its first 27 cells ran on an Apple-silicon (MPS) device and the rest on CUDA. Validity and chord collapse matched the data exactly in all 35 cells.

**At ρ < 1 no gate had been written.** Applying the ρ = 1 rule anyway: averaged over three seeds, almost every cell is inside its floor (an audit recomputation finds a few cells at 1.0–1.08× the floor, for example shape CDR at one step at ρ = 0.5). But one single seed at ρ = 0.5 had four cells above 1.5 × the floor on validity (the largest 1.94×, at one step), which the rule would call a failure. The bank's own sampling error is the likely cause. All later ρ = 0.5 deficits are much larger than this scatter.

**What this buys us.** The samplers, the noise process and the metrics reproduce the data when the denoiser is perfect. **Every deficit below therefore comes from the denoiser**, mean oracle or trained network, not from the plumbing. The run script is `scripts/run_dataset_c_oracle_sweep.py` (cluster: `scripts/submit_c_e0.sh`).

---

## 6. Step two: what a perfect averaging network does

### 6.1 Averaging breaks shapes at few steps (W4)

Give each sampler the **mean oracle**: a flawless version of the trained network's job. With the graph fixed (Task 2), the share of valid shapes:

| Mean oracle, validity | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Path P5 | 0 | 0 | 0.39 | 0.97 | 1.00 |
| Star K14 | 0 | 0 | 0.64 | 0.99 | 1.00 |
| Cycle C5 | 0 | 0 | 0.31 | 0.96 | 1.00 |
| Y-tree | 0 | 0 | 0.45 | 0.98 | 1.00 |
| top6 | 0 | 0 | 0.07 | 0.88 | 1.00 |

The **sampling oracle is 100% valid at every N**, with no chord collapse.

**How to read this.** At one step, the averaging step has to jump from pure noise to clean data in one go. The average of a distribution that can be rotated freely is its centre, so **every node lands on the centroid, for any such distribution**. That zero is forced by symmetry and is not informative. The informative part is what comes next: averaging keeps breaking shapes at 4 steps and needs about 16 to recover, while drawing instead of averaging never fails. The mechanism is the one from B, made sharper by the several valid shapes. A two-bond node can fold to either side of the line joining its neighbours. The average of the two folds lies on that line, which shortens both bonds (chord collapse) and can push other nodes into clashes. The mean oracle's chord collapse falls from 100% at one step to under 0.1% by 8 steps in this fixed-graph test (in Task 1 the shape-first cascade is still at 0.18% at 8 steps).

**The two facts in symbols.**
- *One step.* At $t_X = 1$, $\alpha = 0$, so the noisy positions carry no information. In the oracle's formula every $\kappa_i = 0$ and $I_1(0)/I_0(0) = 0$, so $\hat x_0 = 0$. More generally, for any distribution invariant under rotation $R$, $\mathbb{E}[X_0] = \mathbb{E}[R X_0] = R\, \mathbb{E}[X_0]$ for every rotation, which forces $\mathbb{E}[X_0] = 0$. The single step to $s = 0$ returns $\hat x_0$ itself (§2.3 of the B report), so every node lands at the origin.
- *Chord collapse.* Let a two-bond node sit at $y$ with neighbours $a$ and $b$, and let $y'$ be its mirror image across the line through $a$ and $b$, an equally valid fold. Their average $p = (y + y')/2$ is the foot of the perpendicular from $y$ onto that line, so by Pythagoras

  $$\lVert p - a \rVert^2 = \lVert y - a \rVert^2 - \lVert y - p \rVert^2 \;<\; \lVert y - a \rVert^2 \quad (\text{and the same for } b)$$

  whenever $y$ is off the line. Averaging two valid folds shortens *both* bonds.

![C final samples against number of steps for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig33_dataset_c_final_samples_parallel.png)

*Final samples, parallel sampler. At one step the trained network and the mean oracle put every node at one point; by four, shapes appear but most break a rule. The sampling oracle is valid at every step count.*

Three more observations:
- **Spread alone can miss this failure.** For top6, CDR is about 1.02 at 4 steps while only 7% of shapes are valid. So validity and chord collapse are the main readouts here.
- **The cost lingers in flexible graphs.** The star recovers slowest on spread (mean-oracle CDR 0.949 / 0.963 / 0.975 at 16 / 32 / 64 steps).
- **The cost grows when the graph constrains the shape less** (ρ < 1, §8.3).

**Verdict: W4 supported in part.** The chord-collapse and sampling-oracle parts of the pre-registered rule hold. The spread part holds for three of five graphs, not for K14 and top6, and not on Task 1.

### 6.2 When the graph must be generated too, order matters

When the mean oracle must also produce the graph (Task 1), different orders converge at different speeds. Struct TV, against a floor of about 0.015 (how far a genuine sample lands by chance):

| Mean oracle | N = 32 | N = 64 | N = 128 |
| :--- | ---: | ---: | ---: |
| Shape first | 0.051 | 0.043 | 0.024 |
| Parallel | 0.034 | 0.026 | 0.008 |
| Micro-cascade | 0.032 | 0.012 | 0.009 |

Generating the shape first and reading the graph off it converges slowly but steadily. The graph-first cascade has its own problem: too many rows in the "other" class (4.2% at N = 16, 0.9% at N = 64).

---

## 7. Step three: the trained network against both oracles

### 7.1 Spread: no B-sized gap (W5)

The pre-registered reading at N ≥ 32 (`classify_cdr`), with $L$ the network's CDR and $M$ the mean oracle's:

$$\text{match if } \lvert L - M \rvert \le 0.1; \qquad \text{W5 gap if } L \le 0.8\, M; \qquad \text{partial otherwise}.$$

- **Task 2:** all 10 cells match.
- **Task 1:** 8 of 10 match. The two partial cells are the shape-first cascade (0.887 vs 0.991 at N = 64), whose problem is explained in §7.4.
- **No cell shows a W5-sized gap.**

| N = 64, parallel | P5 | K14 | C5 | Ytree | top6 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Trained network (raw), CDR | 1.000 | 0.975 | 0.991 | 0.989 | 1.015 |
| Mean oracle, CDR | 0.995 | 0.975 | 0.998 | 1.013 | 1.011 |

**Finer measures show a small, consistent shortfall.** Spread measured per labelled graph at N = 64 is 0.942 / 0.979 / 0.974 / 0.967 (parallel / graph-first / micro-cascade / interleaved), against 0.992 / 1.010 / 1.000 / 0.982 for the mean oracle. At ρ < 1 the network also sits slightly below the oracle (§8.3). These gaps of 1–7% are far smaller than B's apparent 0.53 against 0.87. **That fits B's raw-weight finding: B's large learned shrinkage was mostly its EMA setting.** The classification rule is `classify_cdr`.

![C reverse denoising trajectories for learned model and both oracles](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig32_dataset_c_reverse_parallel.png)

*Reverse paths from the same starting noise, parallel sampler, 16 steps. Rows: trained network, mean oracle, sampling oracle. The trained network and the mean oracle follow almost the same path, the visual form of this section's result. The sampling oracle draws a different, equally valid graph.*

### 7.2 Where the network makes its own errors

Task 1 at N = 64 (trained network ± SE over training seeds / mean oracle / sampling oracle). Note that at equal N, parallel makes 64 network calls and the others 128; §7.3 compares them at equal cost.

| Sampler | Validity | Struct TV | Shape CDR |
| :--- | :--- | :--- | :--- |
| Parallel | 0.974 ± 0.002 / 1.000 / 1.000 | 0.047 / 0.026 / 0.013 | 0.999 / 0.993 |
| Graph first | 0.976 ± 0.001 / 0.999 / 1.000 | **0.017** / 0.020 / 0.007 | 0.997 / 1.009 |
| Shape first | 0.962 ± 0.007 / 1.000 / 1.000 | **0.209** / 0.043 / 0.007 | 0.887 / 0.991 |
| Micro-cascade | 0.977 ± 0.001 / 1.000 / 1.000 | 0.036 / 0.012 / 0.009 | 0.991 / 0.988 |
| Interleaved | 0.977 ± 0.001 / 1.000 / 1.000 | 0.049 / 0.023 / 0.008 | 0.989 / 1.006 |

**Validity stops at about 0.975, and the failures are near misses.**
- In Task 1, 75–91% of invalid rows fail **only on clearance** (two unbonded nodes closer than 0.6), and 3–16% only on a bond (all five samplers; 75–88% and 6–16% for parallel, graph-first and shape-first) (`failure_causes`).
- The median clashing distance is 0.59, and 94–98% of clashes are within 0.05 of the limit.
- This holds even for the graph-first cascade, which fixes the graph before any shape exists. So these are errors in the geometry.
- A stored measure agrees: the average |bond length − 1| is 0.0123 for the trained parallel sampler, against 0.0084 for the mean oracle and 0.0077 for real data.

**In Task 2 (shapes for a fixed graph), one graph is hard: top6.** It reaches only 0.85–0.90 validity, against 1.00 for the oracle; the other four fixed graphs reach 0.99–1.00. In top6 each of three nodes must sit where two circles around the two hubs cross, while staying 0.6 from each other. Real top6 shapes come in two nearly rigid forms: hubs close together (75%) or far apart (25%, with only 0.021 of clearance to spare). The network gets the two forms **and their 75/25 mix right**, and centres the far form correctly. But its far-hub distance varies with a standard deviation of 0.019–0.025, against 0.002 in the data. That is enough to break about half of the far-hub shapes (far-hub validity 0.43–0.58). Code: `top6` and `precision` subcommands of `scripts/analyze_dataset_c_followups.py`.

### 7.3 At equal cost, which sampler wins?

Four samplers make two network calls per step, so the fair comparison is at equal network calls (trained network / mean oracle):

| Calls | Parallel validity | Parallel struct TV | Graph-first validity | Graph-first struct TV |
| ---: | :--- | :--- | :--- | :--- |
| 8 | **0.748** / 0.917 | **0.150** / 0.141 | 0.333 / 0.375 | 0.264 / 0.265 |
| 16 | **0.927** / 0.994 | **0.082** / 0.071 | 0.849 / 0.960 | 0.149 / 0.152 |
| 32 | **0.969** / 1.000 | **0.054** / 0.034 | 0.959 / 0.995 | 0.082 / 0.086 |
| 64 | 0.974 / 1.000 | 0.047 / 0.026 | **0.978** / 0.999 | **0.041** / 0.044 |
| 128 | 0.971 / 1.000 | 0.038 / 0.008 | **0.976** / 0.999 | **0.017** / 0.020 |

![C exact mean oracle collapse and learned samplers at matched cost](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_results_exact_vs_learned.png)

*Left: mean-oracle validity against steps, per graph. Right: trained-network validity against network calls, per sampler. (The figure's own labels say "topology-first" and "geometry-first" for graph-first and shape-first.)*

- **Up to 32 calls, parallel is best** for both the network and the oracle. Below about 16 calls every sampler fails, because the averaging step fails. A second call per step does not pay off there, but that is a comparison between samplers that all fail.
- **From 64 calls on they part ways.** At 64 calls the trained graph-first cascade is already ahead of parallel (validity 0.978 against 0.974, struct TV 0.041 against 0.047), although the mean oracle still prefers parallel there (struct TV 0.026 against 0.044). At 128 calls the trained parallel sampler stops improving (struct TV 0.047 → 0.038 from 64 to 128 calls), while graph-first reaches 0.017, near the 0.015 floor, and beats parallel in all 9 seed pairs. Graph-first never has to read bonds off its own imperfect shape. The next section shows why that matters.
- Sampling time follows the number of calls, not the sampler (0.28–0.42 s per 1,000 rows at 64 calls for parallel and graph-first; 0.19–0.42 s across all samplers; wall times depend on the node).

**Verdict on H1** ("parallel is worse than cascades at low budgets"): contradicted. This reading is **post hoc**: H1 had no pre-written rule, and its "phantom bond" part was never measured in Task 1. The full table for all five samplers is in the archived report (§5.3 there); the analysis is the `nfe` subcommand of `analyze_dataset_c_followups.py`.

### 7.4 Reading the graph off a generated shape

The shape-first cascade has the worst graph error of any trained sampler, 0.209 at N = 64, five times the mean oracle's 0.043. Why?

**On real shapes, the readout is excellent.** Given clean real shapes and told they are exact ($t_X = 0$), the network's graphs (Task 3) are as good as the true graphs:

| Readout on real shapes | Trained network | True graphs | Floor |
| :--- | ---: | ---: | ---: |
| Validity | 1.000 | 1.000 | 0 |
| Struct TV | 0.010 | 0.010 | 0.015 |
| Exact match with the true graph | 98.5% | 100% | — |

That is surprising, because by the rules alone 64% of real shapes allow more than one valid graph (a figure from the research log; it is not stored in the result files). The network gets the exact graph anyway, because it has learned the generator's **fingerprint** (§1.2): bonds sit within 0.005 of length 1, and non-bonds do not. For a truly clean input, reading that fingerprint is the right thing to do.

**On generated shapes, that trust backfires.** Generated shapes are not that precise: only 28–36% of the network's C5 bonds lie within 0.005 of length 1, against 73% in real C5 shapes (82.8% across all real graphs). When the sampler hands such a shape to the readout and says "exact", the network reads tiny length errors as evidence about bonds. The controlled test changes only the noise level the network is told:

| Shape that is read (readout $N = 64$) | Told exact ($t_X = 0$) | Told slightly noisy |
| :--- | ---: | ---: |
| Real shape + jitter 0.02 | 0.243 | **0.008** ($t_X = 0.02$) |
| Real shape + jitter 0.05 | 0.316 | **0.014** ($t_X = 0.05$) |
| Mean oracle's shape-first shape ($N = 16$) | 0.186 | **0.029** ($t_X = 0.01$) |
| Exact real shape | **0.010** | 0.034 ($t_X = 0.02$) |

(Struct TV, lower is better; the jitter is the code's `jitter`.)

Told the right noise level, the readout recovers almost completely. On the mean oracle's imperfect shapes it even beats the bank's own exact-for-bank readout (0.067). One caveat: the noise levels in this table were set per row to match the known jitter, not chosen blind. And on exact shapes, telling the network "noisy" makes it worse, as it should.

**What "telling it a noise level" means in numbers.** Calling the network with time $t_X$ tells it the positions carry Gaussian noise of standard deviation $\sigma_{t_X}$ in model units, which is $0.64 \sin(\pi t_X / 2)$ in data units:

| Stated $t_X$ | 0.01 | 0.02 | 0.03 | 0.05 | 1/64 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Noise SD in data units, $0.64\sin(\pi t_X/2)$ | 0.010 | 0.020 | 0.030 | 0.050 | 0.016 |

So in the jitter rows of the table above, the stated level exactly matched the jitter actually added (0.02 and 0.05). The tuned value below, $t_X = 0.03$, tells the network to expect errors of about 0.03, the same order as the near-miss errors in §7.2 (their median is about 0.01 and 94–98% are within 0.05).

**The fix, done properly.** For the cascade itself, the noise level was chosen on a held-out split by a fixed rule (lowest graph error at $N = 64$; `select_readout_tx`). The rule picked **$t_X = 0.03$**, which was then reported once:

| Shape-first cascade, $N = 64$ | Told exact | Told $t_X = 0.03$ |
| :--- | ---: | ---: |
| Struct TV, ρ = 1 | 0.209 | **0.052** |
| Validity, ρ = 1 | **0.962** | 0.929 |
| Validity, ρ = 0.5 (real 0.515) | 0.228 | **0.440** |
| Contingency TV, ρ = 0.5 | 0.099 | **0.026** |

The graph error falls by a factor of four. It costs 3.3 points of validity, because the readout now accepts slightly imperfect bonds.

**What exactly is at fault: three things together.**
1. **The generated shapes are less precise.** Part of that is the cascade's own fault: its shapes are built with all bonds masked, a condition that gets only 3% of training (§2.1).
2. **The readout relies on detail finer than the generated shapes have.**
3. **The sampler tells the readout that the shape is exact.**

Fixing the third alone removes most of the damage. The noise level is an effective, tuned value, not a model of the error: generated errors are not Gaussian noise. The sampler option is `readout_t_x` in `GraphSampler`; the tests are the `task3` subcommand of `eval_dataset_c_learned.py` and the `readout` subcommand of `analyze_dataset_c_followups.py`.

**At ρ = 0.5 the readout needs many steps.** Given real shapes, its validity is 0.30 at one step, 0.49 at 16 and 0.51 at 64 (real 0.52). At ρ = 1 a shape almost determines its graph, so one step suffices. At ρ = 0.5 any shape may belong to an unrelated row, the possible graphs spread out and correlate, and building those correlations takes many unmasking steps.

![C reading generated geometry with an effective noise level, and one extra denoising call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_interface_fixes.png)

*Left: graph error when a shape is read as exact against read as slightly noisy. Right: validity before and after one extra network call (exploratory, §7.5).*

### 7.5 Where the precision is lost, and a one-call clean-up

Two checks on the trained networks, with no retraining (`scripts/c_precision_checks.py`):

**Denoising real shapes once** (`_denoise_once`). Real rows were noised to the last step's level (t_X = 1/64) and denoised with one network call, given the true graph. 58% of the output bonds land within 0.005 of length 1, against 83% in the data and 51% in generated samples (parallel sampler, Task 1; graph-first 53%, shape-first 30%). So **about three quarters of the precision gap (for the parallel sampler) is the network's own accuracy at very low noise**, even from perfect inputs; the sampling path adds the rest. Without the graph it is worse (41%), which fits the shape-first cascade having the least precise shapes. The pre-registered reading calls this "mixed": 60% precision and 0.99 validity were needed to call the network accurate.

**Re-noising and refining makes things worse.** Adding a little noise to finished samples and running 4 or 16 more steps lowers parallel validity from 0.974 to between 0.957 and 0.975 (worst with a re-noising level of 0.02 and 16 steps), and top6's validity from 0.849 to between 0.68 and 0.84.

**One call with a larger stated noise level helps** (exploratory: planned, but its reading was not written in advance). Hand a finished sample to the network **as if** it had noise level t = 0.05, add no noise, and keep the network's estimate (the `proj` variant in `cmd_refine`). With $x^{\text{gen}}$ the finished positions and $c^{\text{gen}}$ the finished graph:

$$x^{\text{new}} = 0.64 \cdot \hat x_0\big(x^{\text{gen}} / 0.64,\ c^{\text{gen}};\ t_X = 0.05,\ t_C = 0\big).$$

Here $\hat x_0$ is the network's position guess (in model units, hence the division and multiplication by 0.64), applied to an input that was never actually noised:

| Validity, N = 64 | Parallel | Graph first | Shape first | top6 | top6 far-hub |
| :--- | ---: | ---: | ---: | ---: | ---: |
| As generated | 0.976 | 0.977 | 0.962 | 0.849 | 0.49 |
| After one call at t = 0.05 | **0.987** | **0.987** | **0.993** | **0.976** | **0.93** |

The graph is kept fixed, so this makes each shape consistent with its graph; it does not repair a graph drawn from the wrong distribution. It costs one extra call and slightly lowers spread (CDR 0.985 vs 0.999).

**A possible explanation.** The network corrects errors up to the size it is told to expect. At the last step of a 64-step run it is told the noise is tiny (standard deviation about 0.016), but the generated shape carries bigger errors, so it under-corrects. Told a larger level, one call removes most near-miss clashes. Multi-step refinement, by contrast, adds fresh noise and still finishes at a very small stated level, where the network barely corrects. That would also explain why top6's far-hub validity *falls* with more steps (0.63–0.74 at 16, 0.43–0.58 at 64): the final call happens at an even smaller stated noise. An alternative, that the call simply pulls shapes towards common configurations, is not ruled out.

> End of part 2 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-3-of-3.md
