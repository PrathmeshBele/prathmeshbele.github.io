> Plain text version of "Dataset C: Graphs and Their Shapes", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_MILESTONE_REPORT.html)

# Dataset C: Graphs and Their Shapes

**What this document is.** The story of Dataset C: what we built, why we built it, how each experiment worked, and what we learned. It is written to be read from start to end. Every number comes from the result files, and the code that produced it is linked where you would want to look.

**Status:** completed and archived (22 November 2026). Experiments E0–E4 ran in full, with three training seeds for every headline result; 19 networks were trained. An independent read-only check of the report against the code and results (DATASET_C_INDEPENDENT_REVIEW.md) found no code error that changes a conclusion. Its corrections are built into this version.
**Earlier version:** the previous technical report, with every table, is kept at [archive/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22.md](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-1-of-3.md). Older documents that cite "C report §N" refer to that version.
**Related:** [Dataset C specification](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_SPEC-part-1-of-4.md) · [Dataset B report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-1-of-3.md) (defines the weak links W1–W7 used here; C's "W8" below is C's own label for "is the row-level dependence kept?", not B's W8, "standard metrics hide joint failures") · research log (entries tagged `-C-`).

---

## 0. The short version

### Why this dataset exists

Dataset B showed that labels can look right while continuous values lose their spread. It traced the loss to two causes: predicting an *average* at each reverse step, and a badly set-up weight average (EMA). But B's continuous values were simple. Once a category was chosen, each block was a single Gaussian blob, so the "average" was at least a sensible point inside the blob.

Many real objects are not like that. Think of a molecule: once you know which atoms are bonded (the discrete part), the 3D shape (the continuous part) can still take several quite different forms. And the average of two valid shapes is often not a valid shape at all. Dataset C builds the smallest version of this: **graphs on 5 nodes, drawn in the plane**, where bonded nodes must sit about one unit apart and unbonded nodes must keep their distance.

C asks four questions:
1. Does the averaging step's lost spread turn into **broken shapes** when there are several valid shapes to choose from?
2. With properly handled weights (raw weights, and an EMA with a warm-up), does the trained network still lose spread beyond what averaging explains?
3. When one data type is generated first and the other is **read off it**, what goes wrong?
4. Do B's other leads hold up: the loss-balance trade-off (W6), the cost of training for many conditions (W2, W3), and keeping the row-level dependence (W8)?

### Quick reference

| Term | What it means here |
| :--- | :--- |
| **X** (geometry) | Positions of 5 labelled nodes in the plane: 10 numbers. Corrupted by adding Gaussian noise. |
| **C** (topology) | Which of the 10 possible node pairs are bonded: 10 yes/no values. Corrupted by masking. |
| **Valid graph** | Every bond has length 1 ± 0.15, and every unbonded pair is at least 0.6 apart, both at once. (Real graphs are also connected; disconnected generated graphs show up in the "other" graph class.) |
| **Clash** | Two unbonded nodes closer than 0.6. |
| **Chord collapse** | A node with two bonds lands on the straight line between its two neighbours, so both bonds are too short. This is what averaging the node's two mirror-image positions produces. |
| **ρ** (dependence dial) | 1 = every graph comes with a shape that fits it; 0 = shape and graph are unrelated; 0.5 = a coin flip per row. |
| **N / NFE** | Reverse steps / network calls per row. Samplers are compared at equal NFE. |
| **Mean oracle** | A perfect version of what the network learns: the exact *average* clean answer given a noisy input. |
| **Sampling oracle** | Instead of the average, *draws* one clean answer. It makes any sampler exact. |
| **Struct TV** | Error in the mix of graph classes (path, branched tree, connected with 5 edges, connected with 6 edges, other). 0 is perfect; the main topology metric. |
| **CDR** | Spread of the 10 node-to-node distances in generated shapes, divided by the real spread. 1 is right; below 1 means too little spread. C's version of B's VR. |
| **W1** (Wasserstein-1, e.g. bond-angle W1; not B's weak link W1) | How far apart two distributions of one quantity are, such as the bond angles in generated and real shapes. 0 is identical. |
| **Floor** | How far a genuine sample of the same size lands from the reference, just by chance (95th percentile of 200 draws). |
| **Raw / EMA weights** | The optimizer's weights / a running average of them. In C the EMA has a warm-up, and **raw weights are the ones reported**. |

### What we found

1. **Averaging breaks shapes at few steps (W4).** With the perfect mean oracle, no graph is valid at 1–2 steps, only 7–64% at 4 steps, and nearly all by 16. The sampling oracle is valid at every step count. So the failure belongs to the averaging step, not to any network. The one-step result is forced by symmetry and says little; the slow recovery from 4 to 16 steps is the real evidence (§6.1).
2. **The trained network does not lose a B-sized amount of extra spread (W5).** With raw weights, its spread matches the mean oracle's within the pre-registered ±0.1 band in 18 of 20 large-budget cases. A small, consistent shortfall of 1–7% remains in finer measures. B's large learned shrinkage was mainly its EMA setting (§7.1).
3. **The network's own errors are tiny geometric misses.** Its graphs are valid about 97.5% of the time, against 100% in the data. Almost every failure is a near miss: two unbonded nodes about 0.01 too close (§7.2).
4. **Telling the network a generated shape is exact turns those tiny misses into big graph errors.** The data generator places bonds at length 1 with a precision of 0.005, and the network learns to read the graph from that fine detail. A sampler that generates the shape first, then reads the graph off it while telling the network "this shape is exact", makes five times the oracle's graph error (struct TV 0.209 vs 0.043). Telling the network the shape is slightly noisy instead fixes most of it: tuned on held-out data, 0.209 → 0.052, at a cost of 3.3 points of validity (§7.4).
5. **Which sampler is best depends on the budget.** Up to 32 network calls, updating everything together (parallel) is best. From 64 calls on, deciding the graph first is best for the trained network, clearly so at 128 calls (§7.3).
6. **B's other leads, tested directly:** the loss-balance trade-off (W6) is inconclusive; training for many conditions is essential for cascades (W2) and costs about one point of validity (W3); at ρ = 0.5 the trained network loses part of the row-level mix (W8), worst for cyclic graphs (§8).

**In one sentence:** the few-step failure belongs to the averaging step, and the network's own distinctive failure comes from small errors in generated values that the sampler then treats as exact. Both are cases of using a single best guess where the uncertainty should have been passed on.

---

## 1. The data: small graphs in the plane

### 1.1 What one row looks like

Each row has **5 labelled nodes**, their **positions in the plane** (10 numbers), and a **graph**: for each of the 10 node pairs, bonded or not.

![C graph geometry and evaluation design](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/c_geometry_design.png)

*An example valid row: a four-edge tree with every bond at length 1 and every unbonded pair clear of 0.6. The orange plus marks the centre.*

The rules for a valid row (`whole_graph_validity`):
- every **bond** has length **1 ± 0.15**;
- every **unbonded** pair is at least **0.6** apart.

Writing $x_i \in \mathbb{R}^2$ for node $i$'s position ($i = 1, \dots, 5$), $d_{ij} = \lVert x_i - x_j \rVert$, $C_{ij} \in \{0, 1\}$ for "bonded or not", and $\mathbf{1}[\cdot]$ for 1 when the condition holds and 0 otherwise:

$$\mathrm{valid}(C, X) = \prod_{i<j:\ C_{ij}=1} \mathbf{1}\big[\lvert d_{ij} - 1 \rvert \le 0.15\big] \;\cdot \prod_{i<j:\ C_{ij}=0} \mathbf{1}\big[d_{ij} \ge 0.6\big].$$

Real graphs are also **connected**, by construction. A generated graph that is not connected is caught by the graph-class metric (it lands in the "other" class), not by the validity rule.

Graphs come from three families: **paths**, **random spanning trees**, and **cycle-rich graphs** with 5–6 edges. Shapes are centred on their centroid and can be rotated or reflected freely, so **one graph has many valid shapes**. That is the point of the dataset.

### 1.2 How a row is made, and the hidden fingerprint

The generator (`DatasetCGenerator.sample`) works in four moves:
1. **Pick a graph** from one of the families (spanning trees via Prüfer codes, `prufer_to_edges`).
2. **Lay it out** along a spanning tree, placing each new node at roughly one unit from its parent (a length drawn from a narrow random spread around 1; `_embed_tree_single`, called from `sample_batch_raw`).
3. **Relax** the layout (`optimize_geometry`): 120 Adam steps that pull every bond towards length exactly 1 and push close unbonded pairs apart (below 0.65).
4. **Keep it only if it is valid**; otherwise propose again.

The relaxation in step 3 minimises this energy with 120 Adam steps (learning rate 0.05):

$$E(X) = \sum_{i<j:\ C_{ij}=1} \big(d_{ij} - 1\big)^2 \;+\; 3 \sum_{i<j:\ C_{ij}=0} \max\big(0,\ 0.65 - d_{ij}\big)^2.$$

Step 3 leaves a **fingerprint**. The bond term is smallest at *exactly* $d_{ij} = 1$, and the push-apart term is zero unless an unbonded pair is closer than 0.65, so in most rows nothing competes with the bond term. After relaxation **82.8% of real bonds sit within 0.005 of length 1** (median deviation 0.00015). Unbonded pairs within bonding range are spread across the whole allowed band (median deviation 0.074). So, in this data, whether two nodes are bonded is written into their distance to three decimal places. A simple rule, "bonded if the distance is within 0.005 of 1", already recovers 77.6% of whole graphs (73–78% for thresholds between 0.002 and 0.05). This detail looks harmless here, and it becomes the centre of the story in §7.4.

The configuration (bond length, tolerance, clearance, relaxation steps, seeds) is in `configs/dataset_c_config.py`. Large pools and fixed splits are written once by `scripts/generate_dataset_c_pools.py` and `scripts/generate_dataset_c_splits.py`. The generator was audited separately (`scripts/audit_dataset_c_generator.py`).

### 1.3 The dependence dial ρ

As in B, ρ sets how much the shape depends on the graph without changing either on its own. With probability ρ a row keeps its matching graph; otherwise its graph is replaced by an independent draw from the same distribution of graphs. The shape is never touched. As a formula:

$$p_\rho(c, x) = \rho\, p_{\text{paired}}(c, x) + (1 - \rho)\, p_C(c)\, p_X(x).$$

So the share of valid rows in the real data is **1.000 at ρ = 1, 0.515 at ρ = 0.5 and 0.031 at ρ = 0** (a random graph rarely fits a random shape). At ρ < 1, generated validity should **match** these values. Higher is as wrong as lower.

---

## 2. Noise, the network, and five ways to generate

### 2.1 Adding noise

Positions get Gaussian noise (the same cosine schedule as A and B), and bonds get masked. Positions are first divided by 0.64, the data's per-coordinate standard deviation, so the network sees unit-scale numbers:

$$\tilde X_0 = X_0 / 0.64, \qquad \tilde X_{t_X} = \alpha_{t_X} \tilde X_0 + \sigma_{t_X}\, \varepsilon, \qquad \alpha_t = \cos\!\big(\tfrac{\pi t}{2}\big),\ \ \sigma_t = \sin\!\big(\tfrac{\pi t}{2}\big).$$

Here $X_0$ is the clean shape (10 numbers), the noise times $t_X, t_C$ run from 0 (clean) to 1 (pure noise), and $\varepsilon$ is standard Gaussian noise ($\mathcal{N}(0, I_{10})$) re-centred so the five nodes keep their centroid at zero. On the bond side, $C_0 \in \{0,1\}^{10}$ is the clean graph, one entry $C_{0,e}$ per node pair $e = 1, \dots, 10$. Each entry independently becomes the mask token $[M]$ with probability $t_C$, giving the noisy graph $c_{t_C} \in \{0, 1, [M]\}^{10}$.

The two types each have **their own noise time**, $t_X$ for positions and $t_C$ for bonds, and are noised independently. The network can therefore be asked to denoise one type while the other is clean, noisy or fully masked.

![C forward noising along the three paths used in training](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig37_dataset_c_forward_corruption.png)

*How rows are noised in training. Top: both types together ($t_X = t_C$). Middle: positions first, then bonds. Bottom: bonds first, then positions. Grey dots are all nodes of 400 rows; the coloured graph is one example; dotted lines are masked bonds.*

B taught us that a sampler fails if it meets noise combinations the network never trained on (W2). So C's training draws the two times from a mixture covering every combination its samplers need (`sample_time_pairs`):

| Share | $(t_X, t_C)$ | Used by |
| ---: | :--- | :--- |
| 40% | $(t, t)$ | parallel, micro-cascade, interleaved |
| 20% | $(u, v)$, independent | general coverage |
| 15% | (u, 0): clean graph | generating a shape for a given graph; graph-first cascade |
| 15% | (0, v): clean shape | reading the graph off a given shape |
| 5% | (1, v): positions pure noise | the graph stage of the graph-first cascade |
| 3% | (u, 1): bonds all masked | the shape stage of the shape-first cascade |
| 1% + 1% | (1, 0) and (0, 1) | the hand-over points |

Remember the 3% line. The shape-first cascade builds its shapes in a condition that gets little training (§7.4).

### 2.2 The network

The denoiser is a **1.9-million-parameter relational Transformer** (`GraphTransformer`). It has 15 tokens, one for each node and one for each node pair.
- Attention between tokens gets a learned bias depending on how they relate (node–node, node–its-pair, pair–pair sharing a node, and so on; `_static_pair_types`). So the network treats nodes symmetrically: relabelling the nodes relabels its outputs the same way. It is **not** built to respect rotations; it learns those from data.
- Both noise times condition every layer (AdaLN-Zero, as in B).
- **Outputs:** a guess of the clean positions, and a bond probability for each pair (`NetworkDenoiser` wraps it for the samplers).
- **How the position guess is formed** (the line `x0_hat = alpha * x_centered + sigma * net_out` in `graph_transformer.py`): the network's raw output $F_\theta$ ($\theta$ are its trainable weights) is mixed with the (centred) noisy input,

  $$\hat x_0 = \alpha_{t_X}\, \tilde x_{t_X} + \sigma_{t_X}\, F_\theta(\tilde x_{t_X}, c_{t_C}, t_X, t_C).$$

  At low noise ($\alpha \approx 1$) the guess is mostly the input itself; at high noise ($\sigma \approx 1$) it is mostly the network's output.
- **Loss** (`losses`): squared error on the 10 position numbers plus $\lambda_{\text{edge}}$ times binary cross-entropy on all 10 bond entries. Here $\hat p_e$ is the network's predicted probability that pair $e$ is bonded, given the same inputs as $\hat x_0$:

  $$\mathcal{L} = \frac{1}{10} \big\lVert \hat x_0 - \tilde x_0 \big\rVert^2 + \lambda_{\text{edge}} \cdot \frac{1}{10} \sum_{e=1}^{10} -\Big[C_{0,e} \log \hat p_e + (1 - C_{0,e}) \log(1 - \hat p_e)\Big].$$

  The default is $\lambda_{\text{edge}} = 1$; §8.1 varies it. As in B, the squared-error part makes $\hat x_0$ learn the *average* clean shape given the input.

**Training** (`scripts/train_dataset_c.py`): batch 1,024, 100,000 steps, AdamW at 5 × 10⁻⁴ with warm-up and cosine decay, fp32, and an EMA **with warm-up** (`ModelEMA`, `warmup=True`). Its decay at each update is

$$d = \min\!\Big(0.999,\ \frac{1 + m}{10 + m}\Big), \qquad m = 0, 1, 2, \dots \text{ the number of updates already made},$$

which is 0.1 at the first update ($m = 0$) and reaches 0.999 only after about 9,000 updates ($m = 8{,}990$), so the average forgets its random start quickly. The 100k-step budget came from a learning curve: sample quality stopped improving by 70–100k steps. Each run took about 21–29 minutes of training on one H100 NVL (a MIG slice for most runs; the pilot ran on an A100).

Both weight sets are scored everywhere, and **raw weights are the ones reported**. From 8 steps on, raw and EMA differ by less than 0.1 in CDR.

### 2.3 Five ways to generate

All samplers share one interface (`GraphSampler`):

| Sampler | How it works | Network calls |
| :--- | :--- | ---: |
| **Parallel** (`_run_parallel`) | Update shape and graph together at every step. | N |
| **Graph-first cascade**, "C-first" (`_run_cascade_c_first`) | Generate the whole graph with positions still pure noise; then generate the shape for that finished graph. | 2N |
| **Shape-first cascade**, "X-first" (`_run_cascade_x_first`) | Generate the whole shape with all bonds masked; then read the graph off the finished shape. | 2N |
| **Micro-cascade** (`_run_micro_cascade`) | Within each step, update the graph, then the shape given the new graph. | 2N |
| **Interleaved** (`_run_interleaved`) | Within each step, update the shape, then the graph given the new shape. | 2N |

One setting matters later. When the shape-first cascade reads the graph off its finished shape, it must tell the network the shape's noise level. By default it says **t_X = 0, "exact"** (the `readout_t_x` argument of `GraphSampler`). §7.4 shows what that choice costs.

(Naming note: B's "interleaved" is what this module calls the micro-cascade.)

---

## 3. Exact oracles for data with no formula

### 3.1 Why C needs a different kind of oracle

In A, and in B at β = 0, the exact answer for a noisy row had a formula. C's data come from a relaxation procedure, so there is no formula for their density. C's oracles are instead **exact for a bank of 200,000 real rows** (`GraphBankOracle`).

Given a noisy row, the oracle asks how likely each bank row is to have produced it (`__call__`). Two things count:
- **the noisy positions**, through the Gaussian noise model. Because any real shape could appear at any rotation, the oracle averages over **all rotations** exactly, and over reflections. The rotation average has a closed form (it gives a von Mises distribution, the circle's version of a bell curve, over the rotation angle);
- **the unmasked bonds**: a bank row must agree with every bond already revealed.

Then:
- the **mean oracle** returns the weighted *average* of the bank rows' positions and bond probabilities (`_update_mean`). This is the perfect version of what the squared-error network learns;
- the **sampling oracle** *draws* one bank row by its weight, at a random rotation drawn from the exact distribution (`_update_sample`). It turns every sampler into an exact sampler of the bank.

**The math** (from the module's docstring; positions in model units, $\alpha = \alpha_{t_X}$, $\sigma = \sigma_{t_X}$). The target is the symmetrised bank law: every bank row, its mirror image, and all rotations of both, with equal weight. Index the $2 \times 200{,}000$ rows *and* mirror images together as items $(C_i, X_i)$, $i = 1, \dots, 400{,}000$. Write $R_\vartheta$ for rotating every node by angle $\vartheta$ about the centre, $R_{90°}$ for the quarter turn $(x, y) \mapsto (-y, x)$ applied to each node, and $\langle u, v \rangle$ for the ordinary dot product of two 10-number vectors. For one item's shape $X$ and the noisy positions $x_t$:

$$\big\lVert x_t - \alpha R_\vartheta X \big\rVert^2 = \lVert x_t \rVert^2 + \alpha^2 \lVert X \rVert^2 - 2\alpha\big(a \cos\vartheta + b \sin\vartheta\big), \qquad a = \langle x_t, X\rangle,\ \ b = \langle x_t, R_{90°} X\rangle,\ \ r = \sqrt{a^2 + b^2}.$$

So, given this item, the rotation angle follows a von Mises distribution, $\vartheta \sim \mathrm{VonMises}\big(\varphi = \operatorname{atan2}(b, a),\ \kappa = \alpha r / \sigma^2\big)$. Integrating it out leaves each item with an unnormalised weight $\tilde w_i$, normalised to $w_i$:

$$\tilde w_i = \mathbf{1}\big[\text{unmasked bonds of } c_{t_C} \text{ match } C_i\big] \cdot \exp\!\Big(-\frac{\alpha^2 \lVert X_i \rVert^2}{2\sigma^2}\Big) \cdot I_0\!\Big(\frac{\alpha\, r_i}{\sigma^2}\Big), \qquad w_i = \frac{\tilde w_i}{\sum_{j} \tilde w_j},$$

where $I_0$ and $I_1$ (below) are modified Bessel functions. The two oracles are then

$$\text{mean:}\quad \hat x_0 = \sum_i w_i\, \frac{I_1(\kappa_i)}{I_0(\kappa_i)}\, R_{\varphi_i} X_i, \qquad \hat p(C_{0,e} = 1) = \sum_i w_i\, C_{i,e};$$

$$\text{sampling:}\quad i \sim w, \quad \vartheta \sim \mathrm{VonMises}(\varphi_i, \kappa_i), \quad \text{return } (R_\vartheta X_i,\ C_i).$$

The mean step uses the fact that the average rotation over the von Mises angle is $\mathbb{E}[R_\vartheta] = \frac{I_1(\kappa)}{I_0(\kappa)} R_\varphi$. The factor $I_1/I_0$ lies between 0 and 1, so the average shape shrinks towards the centre when the angle is uncertain (small $\kappa$).

### 3.2 Its limits

- **At very low noise it snaps to single rows.** Below t_X ≈ 0.05 a handful of bank rows (effective number 1–4) carry the weight. The effective number of rows (`ess`),

  $$\mathrm{ESS} = \frac{\big(\sum_i \tilde w_i\big)^2}{\sum_i \tilde w_i^2} = \frac{1}{\sum_i w_i^2},$$

  has median about 1 at t_X = 0.02. To keep $t_X = 0$ queries finite, σ is also floored at 0.01 (model units). The mean oracle then acts like a nearest-row lookup, which flatters its validity. Its large-step costs are therefore a *lower bound*. Doubling the bank to 200k changed the four cells compared by at most 0.006 in validity and 0.011 in struct TV (shape CDR by up to 0.047, about one floor), so any effect is small; this rests on four cells and one seed.
- **Unusual partial graphs.** If the revealed bonds match no bank graph, the oracle uses the closest ones, so it is not exact there. In the mean-oracle sweep the graph-first cascade's off-support share is 0.25 / 0.15 / 0.09 / 0.05 / 0.03 at N = 1 / 2 / 4 / 8 / 16 (the micro-cascade is equally affected at N = 1; parallel and interleaved stay near 0.02), so these graphs are rare only from about 16 to 32 steps on.
- **Small fixed-graph banks.** The bank holds only 186–580 rows of four of the five fixed graphs used in the fixed-graph test (Task 2, §4.1; the path P5 has 1,786). The fixed-graph oracles are therefore off by about 0.01–0.02 in spread (CDR and bond-angle W1) at ρ = 1, where their validity is exact, and by up to about 0.06 in validity at ρ = 0.5.
- **Symmetry.** The bank is averaged over all rotations, but the generator is exactly symmetric only under the 8 symmetries of a square. This could affect only orientation-sensitive metrics, and probably negligibly.

---

## 4. How we measure

### 4.1 Three tasks

- **Task 1, generate everything:** 5,000 rows per setting, compared with the first 500,000 rows of a fresh 1-million-row pool.
- **Task 2, shape for a given graph:** 2,000 shapes for each of five fixed graphs: the path **P5**, the star **K14**, the 5-cycle **C5**, a Y-shaped tree **Ytree**, and the most common 6-edge graph **top6** (two hubs, each bonded to the same three other nodes). Spread (CDR) is the main metric here.
- **Task 3, graph for a given shape:** read the graph off real shapes. If the readout is right, the resulting (graph, shape) pairs have the real joint distribution, so Task 1's metrics apply unchanged.

The evaluation driver is `scripts/eval_dataset_c_learned.py` (`task1`, `task2`, `task3`, `summarize` subcommands).

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-2-of-3.md
