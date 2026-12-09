> Plain text version of "Dataset C: Graph Topology and Continuous Geometry", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22.html)

# Dataset C: Graph Topology and Continuous Geometry

**Milestone report, final (22 November 2026).** This report covers the experimental programme declared in the [Dataset C specification](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-1-of-4.md) (§8, as amended in §8.8). Experiments E0–E4 were run in full, with three training seeds for every headline result. The follow-up analyses were run on the trained models. E5, the equivariant-architecture control, was not triggered. The [Dataset B report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) §13 defines the weak links (W1–W8) and candidate research problems (P1–P4) referred to throughout.

---

## 1. Summary

Dataset B left two explanations for why hybrid diffusion models under-disperse their continuous output:
- **A sampler property (W4):** a reverse step built on the posterior *mean* discards the posterior's spread, even with a perfect denoiser.
- **A learned-model property (W5):** the denoiser appeared to shrink its predictions further still.

B also suggested that the loss weight between the two modalities trades sharpness in one against dispersion in the other (W6). Dataset C asks whether these results carry over from B's unimodal tabular posteriors to a strongly multimodal one: a small graph whose discrete topology and continuous 2D geometry must agree.

- **The posterior-mean step is the dominant error, and it carries over.** With an exact posterior-mean denoiser, few-step sampling collapses the geometry. Validity is 7–64% at four steps and near 100% only by sixteen. Drawing a posterior *sample* instead removes the failure at every step count. The cost grows as topology constrains geometry less.
- **There is no large learned under-dispersion.** Scored with raw weights, the trained network's spread matches the exact mean oracle within the pre-registered ±0.1 band in 18 of 20 large-budget cells, and no cell shows a B-sized gap. B's large learned shrinkage was mainly an artefact of evaluating EMA weights. A small learned shortfall of 1–7% remains in finer measures.
- **The learned model's own errors are small geometric inaccuracies.** Its graphs are valid about 97.5% of the time, against 100% in the data, and almost every invalid graph is a near miss: two unbonded nodes about 0.01 closer than the 0.6 clearance allows. Most of this comes from the network's accuracy at very low noise. Even from true geometry, one denoising call recovers only part of the data's bond precision.
- **Treating generated values as exact turns small errors into large ones.** In this data the graph is written into bond lengths precise to 0.005. A sampler that reads the graph off its own generated geometry, while telling the network that geometry is exact, produces topology errors five times the oracle's. Telling the network an effective noise level instead fixes most of them: tuned on held-out data, it cuts the error from 0.21 to 0.05, at a cost of 3.3 points of validity.
- **A single extra denoising call removes many remaining clashes** (exploratory). Treating a finished sample as slightly noisy and keeping the network's estimate raises validity to about 0.99, with the graph unchanged.
- **Other results:**
  - B's loss-balance trade-off (W6) does not reproduce: a larger edge weight lowers validity and precision without sharpening topology.
  - Training for conditional generation is essential for cascades and costs about one point of validity and topology error.
  - At matched cost, parallel sampling has the highest validity up to 32 network evaluations, while deciding topology first is best at 128.

**In one sentence:** the few-step failure belongs to the mean step itself, and the learned model's distinctive failure comes from small errors in generated values that the sampler treats as exact. In both cases a single best guess is used where uncertainty should be carried forward. Whether one mechanism explains both is a research hypothesis (§11.4).

---

## 2. Why Dataset C

In Dataset B, each categorical column fixed a unimodal Gaussian block, so the posterior over clean data given a noisy state was close to unimodal once the category was known. There, the posterior-mean step only *shrinks* the distribution. A graph in the plane is different. Even with the topology fixed, a degree-2 node can fold to either side of the chord joining its neighbours. The posterior mean of those two positions lies on the chord, which shortens both bonds and can push non-bonded nodes into collision. This *chord collapse* is the multimodal counterpart of B's shrinkage.

C also changes the relational structure. The continuous state lives on 5 nodes and the discrete state on the 10 node pairs. A sample is correct only if every bond length and every non-bonded clearance agrees with the generated edge set, so whole-graph validity is a strict joint metric that marginal statistics cannot fake.

| Experiment | Question | Changed variable |
|:--|:--|:--|
| E0 | Is the infrastructure sound, and what does an *exact* denoiser do? | none (oracles only) |
| E1 | Does the learned model add error beyond the exact mean oracle? (W4, W5) | none; 3 training seeds |
| E2 | Does the edge-loss weight trade topology against dispersion? (W6) | λ_edge ∈ {0.1, 0.3, 1, 3}; 3 seeds each |
| E3 | What does training for conditional generation cost? (W2, W3) | time distribution: full mixture vs diagonal only; 3 seeds each |
| E4 | Is row-level topology–geometry dependence preserved? (W8) | ρ ∈ {1, 0.5, 0}; 3 seeds at ρ = 0.5 |
| E5 | Is there an architecture-specific symmetry failure? (H3) | EGNN backbone, only if triggered |

The pipeline is covered by tests for bitwise-exact resume, overfitting, sampler integration and node-permutation equivariance. These replaced a planned flat-MLP pilot, because training the real backbone was fast enough to serve as the check.

---

## 3. Experimental setup

### 3.1 Data

Each sample has 5 labelled nodes in the plane and a graph on the 10 possible edges.
- **Graph families:** paths, random spanning trees, and cycle-rich graphs with 5–6 edges.
- **Constraints:** bonded pairs sit at distance 1 ± 0.15 and non-bonded pairs at ≥ 0.6.
- **Coordinates** are centroid-centred, with full rotational and reflectional freedom. The model works in units of x / 0.64, the data's per-coordinate standard deviation.

A dependence parameter ρ controls how much the geometry depends on the topology. At ρ = 1 every row pairs a topology with a compatible geometry. At ρ = 0 the two are drawn independently, and ρ = 0.5 is a row-level mixture. Reference whole-graph validity is therefore 1.000, 0.515 and 0.031, and generated validity is compared with that value, two-sided.

### 3.2 Model and training

The denoiser is a node-permutation-equivariant relational Transformer with 1.89M parameters (width 128, depth 6, 4 heads).
- **Conditioning:** pair-type attention biases, and AdaLN-Zero conditioning on the two noise times (t_X, t_C).
- **Outputs:** clean coordinates, with variance-preserving preconditioning, and edge logits.
- **Loss:** coordinate MSE plus λ_edge times edge BCE.
- **Recipe, the same for every run:** batch 1,024, 100k steps, AdamW at 5 × 10⁻⁴ with 1k warm-up steps and cosine decay to 5%, weight decay 0.01, gradient clipping at 1, fp32, and an EMA of decay 0.999 with warm-up.

Raw and EMA weights are both evaluated; **raw weights are primary.**

The noise times are drawn from a mixture that supports joint generation, both conditional directions and both cascade orders:

| Regime | (t_X, t_C) | Share |
|:--|:--|:--|
| diagonal | (t, t) | 40% |
| decoupled | (u, v), independent | 20% |
| clean topology | (u, 0) | 15% |
| clean geometry | (0, v) | 15% |
| topology stage | (1, v) | 5% |
| geometry stage | (u, 1) | 3% |
| corners | (1, 0) and (0, 1) | 1% each |

The two modalities are corrupted independently, Gaussian noise for coordinates and absorbing masks for edges, each at its own time. Coupled forward corruption is therefore not tested here.

**Training budget.** The 100k-step budget was set from a learning curve on sample metrics, which plateaued by 70–100k steps. A posterior-mean oracle over a 200k-row bank gives the Bayes floor of the loss. The validation loss is within 3 × 10⁻⁴ of that floor in every noise bin where the floor is exact; it cannot be measured below t_X ≈ 0.1, where the bank oracle reduces to looking up single items.

### 3.3 Samplers

Five reverse samplers share one interface and are evaluated at N ∈ {1, 2, 4, 8, 16, 32, 64} steps (parallel also at 128):

| Sampler | What it does | Network evaluations (NFE) |
|:--|:--|:--|
| parallel | updates topology and geometry together | N |
| C-first cascade | denoises topology fully, then geometry given the clean topology | 2N |
| X-first cascade | denoises geometry fully, then topology given the clean geometry | 2N |
| micro-cascade | within each step, updates topology, then geometry given the new topology | 2N |
| interleaved | alternates geometry and topology updates | 2N |

### 3.4 Oracles

The target has no closed-form density, so the oracles are exact for an empirical law. They use a bank of 200k clean rows, symmetrised over rotations and reflections. Given a noisy state, the bank posterior weights each item by the likelihood of the noisy coordinates and by agreement with the unmasked edges.
- The **mean oracle** returns the posterior-mean coordinates and edge probabilities: the perfect version of what the network is trained to output.
- The **sampling oracle** returns one bank item drawn from the posterior. It turns every sampler into an exact sampler of the bank law, so it validates the infrastructure.

Three limits apply:
- **Low noise.** Below t_X ≈ 0.1 the bank posterior concentrates on single items (median effective sample size about 1 at t_X = 0.02). The mean oracle then behaves like a nearest-item lookup, so its near-perfect validity partly reflects the bank. Doubling the bank to 200k left validity, topology error and angle error unchanged.
- **Off-support edge states.** When a partly unmasked edge set matches no bank topology, the oracle conditions on the closest topologies. It is then not the exact posterior; this affects mainly the C-first cascade's rare "other" graphs.
- **Symmetry.** The bank is symmetrised over all rotations, but the generator is provably invariant only under the 8 symmetries of the square. That could affect only orientation-dependent metrics such as sliced W1.

### 3.5 Tasks, metrics and floors

**Task 1, joint generation:** 5,000 rows per cell, scored against rows [0, 500k) of a fresh 1M-row pool. The metrics are:
- whole-graph validity;
- chord collapse, the share of degree-2 nodes whose two bonds are both too short;
- struct-class TV, over five classes: path, branched tree, connected with 5 edges, connected with 6 edges, and other;
- labelled topology TV and entropy;
- shape CDR, the median per-shape dispersion ratio over unlabelled shapes with at least 30 rows;
- bond-angle and non-edge-distance W1;
- edge–distance contingency TV;
- sliced W1.

**Task 2, geometry given topology:** 2,000 rows for each of five fixed topologies: the path P5, the star K14, the cycle C5, a Y-tree, and the most frequent 6-edge graph (top6, the complete bipartite graph K₂,₃). The task reports CDR, validity, chord collapse and bond-angle W1. **CDR on Task 2 is the primary dispersion metric.**

**Task 3, topology given geometry,** is described in §6.3.

The conformational dispersion ratio (CDR) is tr Cov(D) of the generated rows over that of the reference, where D is the vector of 10 pairwise distances. It is the analogue of B's variance ratio, and a value below 1 means under-dispersion.

**Floors.** A finite-sample floor is the 95th percentile of |metric − target| over 200 independent draws from the data law (5,000 rows for Task 1, 2,000 for Task 2), each scored against the reference, separately at each ρ. A floor describes one cell. Differences between multi-seed means are judged with seed standard errors. ρ = 1 floors:

| Task 1 metric | q95 floor | | Task 2 topology (reference rows) | CDR floor | angle W1 floor |
|:--|:--|:--|:--|:--|:--|
| struct-class TV | 0.0147 | | P5 (8,969) | 0.029 | 0.019 |
| topology TV | 0.1205 | | K14 (2,811) | 0.012 | 0.008 |
| shape CDR | 0.0438 | | C5 (1,215) | 0.014 | 0.039 |
| bond-angle W1 | 0.0098 | | Ytree (2,737) | 0.025 | 0.014 |
| non-edge W1 | 0.0112 | | top6 (1,008) | 0.008 | 0.008 |
| contingency TV | 0.0045 | | | | |

Validity and chord-collapse floors are exactly 0 at ρ = 1. Task-2 floors come from a fixed-topology generator that relabels isomorphic graphs onto the target, which is exact.

**Task-2 caveats.**
- The C5 and top6 references are small.
- The C5 reference is an atypical labelled version on bond angles, which inflates its angle floor.
- The bank holds only 186–580 rows of each fixed topology, so the Task-2 oracles are offset by about 0.01–0.02 at ρ = 1 and about 0.06 at ρ = 0.5.

**Seeds.** Learned values are means ± SE over 3 training seeds, each averaged over 3 evaluation seeds. The exception is E4 at ρ = 0, which has one training seed. Oracle values average 3 evaluation seeds.

---

## 4. Validating the infrastructure (Gate G0)

The gate was declared before it was run. The sampling oracle, passed through each of the 5 samplers at each of the 7 step counts, had to reproduce the reference within the q95 floors on validity, topology TV, shape CDR and bond-angle W1. Passing required no value above 1.5 × q95, and no more than 14 of the 140 tests above q95.

**G0 passes at ρ = 1.**
- 7 of 140 tests exceed q95, the largest by a factor of 1.11, and none is a hard failure.
- Validity and chord collapse match the reference exactly in all 35 cells.

**At ρ = 0.5 and ρ = 0 the same check also passes** on three evaluation seeds: every cell mean is within q95, the largest 0.96× at ρ = 0.5 and 0.68× at ρ = 0. A single seed at ρ = 0.5 had three cells above 1.5 × q95. Over all cells, ρ = 0.5 validity is 0.003 below the reference on average, about the bank's own sampling error.

Every deficit reported below is therefore a property of the denoiser, mean or learned, and not of the sampler, noise process or metric code.

---

## 5. What an exact denoiser does

### 5.1 The posterior-mean step collapses multimodal geometry

With the topology fixed (Task 2) and the exact mean oracle, no graph is valid at one or two steps. At N = 1 this is forced by symmetry: the posterior mean of a rotation-invariant law at full noise is the origin, so every node lands on the centroid, whatever the law. The evidence is the slow recovery that follows:

| Mean-oracle validity | N = 1 | N = 2 | N = 4 | N = 8 | N = 16 |
|:--|:--|:--|:--|:--|:--|
| P5 | 0 | 0 | 0.39 | 0.97 | 1.00 |
| K14 | 0 | 0 | 0.64 | 0.99 | 1.00 |
| C5 | 0 | 0 | 0.31 | 0.96 | 1.00 |
| Ytree | 0 | 0 | 0.45 | 0.98 | 1.00 |
| top6 | 0 | 0 | 0.07 | 0.88 | 1.00 |

- **Sampling oracle:** 100% valid at every N, with no chord collapse. The mean oracle's chord collapse falls from 100% at N = 1 to under 0.1% by N = 8.
- **CDR is a weaker readout.** It starts below 1 and rises with N for P5, C5 and the Y-tree, but is non-monotone for K14. For top6 it is about 1.02 at N = 4 while only 7% of graphs are valid. **CDR alone can miss this failure**, so validity and chord collapse are the primary readouts.
- **The cost lingers in the flexible topologies.** At large N it is small on CDR: sampling minus mean CDR is at most 0.033 at N = 16 and 0.02 at N = 32–64. K14 recovers slowest, with mean-oracle CDR 0.949, 0.963 and 0.975 at N = 16, 32 and 64.
- **The large-N cost is a lower bound.** Because the bank oracle snaps onto single items at the lowest noise, its last steps behave like sampling.

**W4 on multimodal posteriors: supported in part.** The chord-collapse and sampling-oracle clauses of the pre-registered rule are met. The CDR clause is met for three of five topologies, and not on Task 1, where mean-oracle shape CDR at small N is 1.2–1.4.

### 5.2 In joint generation, the order of updates matters

When the mean oracle must also produce the topology (Task 1), struct-class TV shows how fast each order converges (mean ± SD over 3 evaluation seeds; the null q95 for this metric is 0.016):

| Sampler | N = 32 | N = 64 | N = 128 |
|:--|:--|:--|:--|
| X-first cascade | 0.051 ± 0.006 | 0.043 ± 0.006 | 0.024 ± 0.008 |
| parallel | 0.034 ± 0.001 | 0.026 ± 0.001 | 0.008 ± 0.005 |
| micro-cascade | 0.032 ± 0.004 | 0.012 ± 0.005 | 0.009 ± 0.002 |

Generating geometry first and reading topology off it converges slowly but steadily. The C-first cascade has its own factorisation error, too much mass on the "other" class, which falls from 4.2% at N = 16 to 0.9% at N = 64.

### 5.3 At matched cost, parallel sampling is best at low budgets

Four of the five samplers cost two network evaluations per step, so they are compared at equal NFE. L is the learned model (mean of 3 seeds) and M the mean oracle.

| NFE | Sampler (N) | Validity, L / M | Struct TV, L / M |
|:--|:--|:--|:--|
| 4 | parallel (4) | **0.218** / **0.270** | **0.280** / 0.277 |
| | C-first (2) | 0.000 / 0.000 | 0.427 / 0.426 |
| | micro-cascade (2) | 0.000 / 0.000 | 0.437 / 0.437 |
| | interleaved (2) | 0.000 / 0.000 | 0.560 / **0.196** |
| 8 | parallel (8) | **0.748** / **0.917** | **0.150** / **0.141** |
| | C-first (4) | 0.333 / 0.375 | 0.264 / 0.265 |
| | micro-cascade (4) | 0.346 / 0.400 | 0.270 / 0.266 |
| | interleaved (4) | 0.338 / 0.355 | 0.348 / 0.156 |
| 16 | parallel (16) | **0.927** / **0.994** | **0.082** / **0.071** |
| | C-first (8) | 0.849 / 0.960 | 0.149 / 0.152 |
| | micro-cascade (8) | 0.843 / 0.967 | 0.132 / 0.123 |
| | interleaved (8) | 0.839 / 0.953 | 0.158 / 0.094 |
| 32 | parallel (32) | **0.969** / **1.000** | **0.054** / **0.034** |
| | C-first (16) | 0.959 / 0.995 | 0.082 / 0.086 |
| | micro-cascade (16) | 0.957 / 0.998 | 0.071 / 0.056 |
| | interleaved (16) | 0.952 / 0.996 | 0.089 / 0.060 |
| 64 | parallel (64) | 0.974 / 1.000 | 0.047 / 0.026 |
| | C-first (32) | 0.978 / 0.999 | **0.041** / 0.044 |
| | micro-cascade (32) | 0.976 / 0.999 | 0.054 / 0.032 |
| | interleaved (32) | 0.975 / 1.000 | 0.051 / **0.022** |
| 128 | parallel (128) | 0.971 / 1.000 | 0.038 / **0.008** |
| | C-first (64) | 0.976 / 0.999 | **0.017** / 0.020 |
| | micro-cascade (64) | 0.977 / 1.000 | 0.036 / 0.012 |
| | interleaved (64) | 0.977 / 1.000 | 0.049 / 0.023 |

- **4 to 32 NFE:** parallel sampling has the highest validity for both denoisers.
- **64 NFE:** validity is within a few thousandths across samplers, but topology error is not; learned C-first is lowest.
- **128 NFE:** the denoisers part ways. The mean oracle's parallel sampler is best (struct TV 0.008). The learned parallel sampler has plateaued (0.047 → 0.038 from 64 to 128 NFE), while learned C-first reaches 0.017, close to the floor, and beats parallel in all 9 seed pairs.
- **The learned X-first cascade** is worst at every budget from 16 NFE, with struct TV 0.38, 0.33, 0.26 and 0.21 at 16, 32, 64 and 128 NFE. The mean oracle's X-first is not; §6.3 explains the gap.
- **Time follows NFE:** learned sampling time scales linearly with NFE and is the same for every sampler at a given NFE (0.28–0.41 s per 1,000 rows at 64 NFE).

**H1 is contradicted, on a post-hoc reading.** H1 predicted that parallel sampling would be worse than cascades at matched NFE and low budgets. No verdict rule was pre-registered. Below about 16 NFE every sampler fails, because the mean step fails. There, a second evaluation per step does not pay off; this does not show that coordinating the modalities is useless. At high budgets, deciding topology first is the best learned sampler, because it never has to read edges off its own geometry.

---

## 6. The learned model against both oracles

### 6.1 Spread: the learned model behaves like the exact mean oracle

At N ≥ 32 the pre-registered reading compares learned CDR with the mean oracle's: within 0.1 is a match, at or below 0.8× is an extra learned gap (W5), and anything between is partial.
- **Task 2:** all 10 cells match.
- **Task 1:** 8 of 10 match. The exceptions are partial: the X-first cascade at N = 32 and 64 (0.887 against 0.991 at N = 64).
- **No cell meets the W5 criterion.**

| N = 64 | P5 | K14 | C5 | Ytree | top6 |
|:--|:--|:--|:--|:--|:--|
| learned CDR | 1.000 | 0.975 | 0.991 | 0.989 | 1.015 |
| mean-oracle CDR | 0.995 | 0.975 | 0.999 | 1.014 | 1.012 |

**Finer measures show a small, consistent learned shortfall:**
- Per-labelled-topology CDR at N = 64 is 0.942, 0.979, 0.974 and 0.967 for parallel, C-first, micro-cascade and interleaved, against 0.992, 1.010, 1.000 and 0.982 for the mean oracle.
- At ρ < 1 the learned shape CDR is also slightly below the mean oracle's (§9).
- These gaps of 1–7% are far smaller than B's apparent W5, which was 0.53 against 0.87.

**Raw against EMA weights:** they differ by less than 0.1 in CDR at N ≥ 8. Raw weights carry a little extra geometric noise (non-edge W1 0.005–0.011 above the mean oracle), which EMA averaging mostly removes. This is noise, not a loss of spread.

### 6.2 Where the learned model has its own errors

At N = 64 (learned values ± SE over training seeds; M = mean oracle, S = sampling oracle):

| Sampler | Validity, learned / M | Struct TV, learned / M / S | Angle W1, learned / M / S | Shape CDR, learned / M |
|:--|:--|:--|:--|:--|
| parallel | 0.974 ± 0.002 / 1.000 | 0.047 ± 0.001 / 0.026 / 0.013 | 0.026 / 0.024 / 0.008 | 0.999 / 0.993 |
| C-first | 0.976 ± 0.001 / 0.999 | **0.017** ± 0.000 / 0.020 / 0.007 | 0.016 / 0.011 / 0.008 | 0.997 / 1.009 |
| X-first | 0.962 ± 0.007 / 1.000 | **0.209** ± 0.025 / 0.043 / 0.007 | 0.034 / 0.033 / 0.005 | 0.887 / 0.991 |
| micro-cascade | 0.977 ± 0.001 / 1.000 | 0.036 ± 0.001 / 0.012 / 0.009 | 0.017 / 0.014 / 0.006 | 0.991 / 0.988 |
| interleaved | 0.977 ± 0.001 / 1.000 | 0.049 ± 0.003 / 0.023 / 0.008 | 0.018 / 0.016 / 0.008 | 0.989 / 1.006 |

The curves over N are in fig34 and fig35.

**Validity plateaus at about 0.975, and the failures are near misses.**
- In Task 1, 75–88% of invalid rows fail only on clearance (a non-bonded pair closer than 0.6) and 6–16% only on a bond. This holds for every sampler, including C-first, which fixes the graph before any geometry exists, so these are geometric errors.
- The median clashing distance is 0.59, and 94–98% of clashes lie within 0.05 of the limit. Task-2 C5 shows the same pattern.
- These errors sit at the 0.01–0.05 scale: finer than the standard metrics resolve, coarser than the data's 0.005 bond precision (§6.3).

**Topology is too spread across shapes,** except when topology is decided first. Learned struct TV is two to three times the mean oracle's for parallel, micro-cascade and interleaved sampling, and five times for the X-first cascade. For C-first it matches the oracle (0.017 against 0.020).

**One fixed topology is hard.** top6 reaches only 0.855, 0.896 and 0.849 validity at N = 16, 32 and 64, against 1.000 for the oracle; the other four topologies reach 0.988–1.000. top6 is K₂,₃: hubs 1 and 3 are each bonded to nodes 0, 2 and 4. Each of those nodes must sit where two annuli around the hubs intersect, and two of them must share that small region while staying 0.6 apart. Its median slack to the nearest constraint is 0.029, against 0.076 for C5 and about 0.15 for the trees.

Its reference geometry has two nearly rigid modes:
- **Close hubs** (75%): hub distance 0.625–0.632 (SD 0.0006), about 0.030 of clearance.
- **Far hubs** (25%): hub distance 1.737–1.773 (SD 0.002), only 0.021 of clearance.

| top6, N = 64, raw | Validity, close hubs | Validity, far hubs |
|:--|:--|:--|
| λ_edge = 1, seeds 42 / 43 / 44 | 0.98 / 0.98 / 0.97 | 0.43 / 0.58 / 0.44 |
| λ_edge = 0.1 | 0.99 / 0.98 / 1.00 | 0.61 / 0.45 / 0.82 |
| λ_edge = 0.3 | 0.99 / 0.97 / 0.99 | 0.71 / 0.69 / 0.80 |
| λ_edge = 3 | 0.83 / 0.85 / 0.85 | 0.16 / 0.39 / 0.21 |

- **The model gets the modes right but not precise enough.** It has the mode weights right (24–28% far-hub rows) and centres the far-hub rows correctly. But their hub distance has SD 0.019–0.025, against 0.002 in the data, which causes clashes in about a third of far-hub rows and short bonds in about a quarter.
- **The close-hub rows are too spread as well,** but they have more clearance and stay valid.
- **Far-hub validity falls with more steps,** from 0.63–0.74 at N = 16 to 0.43–0.58 at N = 64; §6.4 offers an explanation.

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-2-of-3.md
