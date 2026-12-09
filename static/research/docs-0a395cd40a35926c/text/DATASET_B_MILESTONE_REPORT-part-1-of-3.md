> Plain text version of "Dataset B: Nonlinear Mixed Tables", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT.html)

# Dataset B: Nonlinear Mixed Tables

**What this document is.** The story of Dataset B: what we built, why we built it, how each experiment worked, and what we learned. It is written to be read from start to end. Every number comes from the result files, and the code that produced it is linked where you would want to look.

**Status:** completed and closed (November 2026). The main experiments were audited on 3 November 2026, and the follow-up controls ran on 14–15 November. A check of raw against averaged weights (17 November) changed the main conclusion. On 29 November all 11 asymmetric and standardised checkpoints were re-scored with both weight sets (§5.3), which changed several more. Both checks are part of the story here.
**Earlier version:** the previous technical report, with every table and audit detail, is kept at [archive/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20.md](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-1-of-4.md). Older documents that cite "B report §N" refer to that version.
**Related:** [Dataset B specification](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-1-of-2.md) · [Dataset A report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md) · [Dataset C report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md) · research log (entries tagged `-B-`).

> [!IMPORTANT]
> **Which weights the numbers describe.** A trained network keeps two sets of weights: the **raw** weights the optimizer produces, and an **EMA** copy (a running average of past weights). B's original tables were scored with the EMA copy, and that EMA was set up badly: it had no warm-up and still contained about 3% of the random starting weights after training. On 29 November all 11 stored checkpoints were re-scored with both weight sets (§5.3). **From §5.3 on, raw-weight numbers are the main results, with EMA values in brackets.** §4 keeps the original EMA table because that is where the story starts. Still EMA-only: the training-recipe comparison in §6, and §7.1, §7.2 and §7.4.

---

## 0. The short version

### Why this dataset exists

Dataset A gave a clean warning on a toy problem: a sampler can match each data type on its own and still pair labels with coordinates at random. But on A's four simple clusters, four reverse steps were enough to make the problem disappear. That left the practical question open. In a realistic, high-dimensional table, where the variables are twisted together nonlinearly, does the pairing still recover? And if the labels come out right, does that mean the continuous values come out right too?

Dataset B scales the test up: **8 four-way categorical columns and 32 continuous numbers per row**, linked by a reversible nonlinear warp (strength **β**) and a dial that controls how strongly the labels and numbers depend on each other (**ρ**). Because the warp can be undone exactly, we can still compute the true density of the clean data and the best possible label for any row. That lets us score a generator against the truth, not only against another sample.

B asks three questions:
1. Does generating the categories first, and then the numbers given the categories, pair them better than generating both together at the same cost?
2. Does a sampler need to be *trained* for the noise conditions it will meet when it generates?
3. Do correct-looking labels guarantee that the continuous values have the right **spread**?

### Quick reference

| Term | What it means here |
| :--- | :--- |
| **C** (categories) | 8 columns, each taking one of 4 values (0–3). Corrupted by **masking**: as noise grows, each entry is replaced by an "unknown" token. |
| **X** (continuous) | 32 numbers per row, in 8 blocks of 4. Corrupted by adding Gaussian noise. |
| **β** (warp strength) | 0 = no warp (each block is a plain Gaussian cluster), 0.5 = moderate, 1 = strong. The warp is reversible, so no information is lost. |
| **ρ** (dependence dial) | 1 = each row's numbers match its categories; 0 = categories redrawn at random; 0.5 = a coin flip per row decides. Changing ρ never changes what each data type looks like on its own. |
| **N** (steps) | Number of reverse steps used to generate a row, from pure noise to clean data. |
| **NFE** | Number of network calls per row. The fair way to compare samplers: some make one call per step, some two. |
| **Agreement** | Share of category entries that match the best label for the generated numbers. The target is the clean data's value (84.92% on the 5,000-row reference split used throughout; about 85.1% with very many rows), **not** 100%: going above it is also an error. |
| **Whole-vector agreement** | Share of rows where all 8 categories match at once. It catches errors that per-column averages hide. Reference at ρ = 1: 26.0% on the 5,000-row reference set (a 20,000-row estimate gives 27.2%). |
| **Sliced W1** | A distance between the generated and real clouds of 32-number rows (lower is better). It is compared with a **floor**: the distance between two genuine samples of the same size. |
| **VR** (variance ratio) | Generated spread divided by real spread, inside each category. 1 = right spread; 0.5 = half the spread is missing. |
| **Oracle** | A "perfect network" built from the exact math of the data, used in place of the trained network to separate sampler faults from learning faults. |
| **Raw / EMA weights** | The optimizer's weights, or a running average of them. See the box above. |

### What we found

All numbers below are for raw weights unless EMA is named (see the box above).

1. **Generating the categories first pairs them best; generating everything together keeps the numbers best.** At the central setting (β = 0.5, ρ = 1, 32 network calls), the categories-first *cascade* reaches 82.91% agreement and 21.80% whole-vector agreement, against 79.36% and 15.41% for generating everything together (*parallel*); the reference is 84.92% and 26.02%. But parallel has the lower continuous error (sliced W1 0.119 against 0.130). In fact, at equal cost parallel has the lowest W1 and the most spread in every setting tested, most likely because it gives the numbers twice as many steps (an inference, not tested directly) (§5.3, §6).
2. **A sampler only works if the network was trained for the conditions it creates.** Trained only on matched noise levels, the cascade reached 63.96% agreement (EMA); trained on a mixture that includes the cascade's conditions, 84.19% (EMA) (§2.4). Several other things changed with the training recipe, so this before/after number is suggestive, not clean proof.
3. **Labels can look right while the numbers are squeezed together, most of all at few steps.** At β = 0 and one step, the cascade reaches 96.77% agreement, far above the 84.92% target, with VR 0.000: every point sits at a cluster centre, which makes labels *too* easy (§5.3; at β = 0.5 with EMA weights, one step gives 96.75% and VR 0.10, §4).
4. **The missing spread had two causes, and only the first is real (§5).**
   - **Predicting an average at each step.** A network trained with squared error predicts the *average* clean row consistent with what it sees. Even a perfect average-predictor loses spread, most at few steps (VR 0.43 at 4 steps, 0.94 at 64). Drawing a clean row instead of averaging (exact posterior sampling) keeps VR at 1.00–1.01 at every step count.
   - **The averaged (EMA) weights.** The EMA model stalled at VR ≈ 0.54 (central setting; 0.39–0.65 over all settings) and made the continuous errors look 7–10 times the floor at β = 0.5 (4–11 times over all settings). Re-scored with raw weights, the trained network behaves like the perfect average-predictor at β = 0: its VR is within 0.02 of the oracle's and its agreement within 0.15 points, at every step count checked (N = 1, 4, 16, 32, 64). At β = 0.5 and 64 network calls it keeps 82–91% of the spread, and its W1 is 2.3–3.3 times the floor (at 32 calls: 72–84% and 3.2–5.3 times).
5. **Per-column scores miss whole-row failures.** A wrong way of drawing categories can match the per-column agreement (54.99% vs 55.01%) while destroying the whole-row structure (0.82% vs 13.89%) (§3).
6. **Strong nonlinearity breaks the joint structure, and this is a real failure that survives raw weights.** At β = 1, whole-vector agreement is about 1% against a 26% reference. At ρ = 1 it is *worse* with raw weights than with EMA, so it is not an EMA artefact; whether the network, the averaging step or both cause it is unknown. The continuous values also suffer at β = 1 (W1 4.2–6.4 times the floor at 64 network calls, against 1.6–2.2 at β = 0). Its cause is unknown (§5.3, §6).
7. **Standardising the inputs (which also changed the loss balance) makes almost no difference** once raw weights are scored: VR shifts by about −0.01 at β = 0 and about 0 at β = 0.5, on one training seed. The earlier "standardising loses spread" failure was the EMA (§7.3).

---

## 1. The data: building a table we fully understand

### 1.1 Eight categories and 32 numbers

Each row is made in three moves, all in `DatasetBGenerator.sample`:

1. **Pick a hidden cluster for each of the 8 groups.** For group $g$, draw $K_g$ uniformly from $\{0, 1, 2, 3\}$.
2. **Draw 4 numbers from that cluster.** Each (group, cluster) pair has its own Gaussian with mean $\mu_{g,k}$ and covariance $\Sigma_{g,k}$. Concatenating the 8 blocks gives a 32-number vector $Z$.
3. **Warp $Z$ into the observed $X$** with the reversible transform $F_\beta$ (§1.2). At $\rho = 1$ the category vector is the cluster vector, $C = K$.

In symbols, for each group $g = 1, \dots, 8$:

$$K_g \sim \mathrm{Uniform}\{0,1,2,3\}, \qquad Z_g \mid K_g = k \;\sim\; \mathcal{N}\big(\mu_{g,k},\, \Sigma_{g,k}\big), \qquad Z = (Z_1, \dots, Z_8) \in \mathbb{R}^{32}, \qquad X = F_\beta(Z).$$

The cluster parameters are drawn **once**, from parameter seed 42, and saved (`save_parameters` → `data/dataset_B/parameters.npz`). Means have scale 1. Each covariance starts from a random 4 × 4 matrix $A$ with independent $\mathcal{N}(0, 0.5^2)$ entries, and is rescaled to trace 4 ($I_4$ is the 4 × 4 identity matrix):

$$S = A A^\top + 0.25\, I_4, \qquad \Sigma_{g,k} = 4\, \frac{S}{\operatorname{tr} S}.$$

Below, $X_g \in \mathbb{R}^4$ means the 4 observed numbers of block $g$ (at β = 0, $X_g = Z_g$).

The $0.25\,I_4$ term keeps every covariance safely invertible. Trace 4 means every block has an average variance of about 1 per number, so the four clusters in a group **overlap**. This overlap matters: even on real data, some rows sit in another cluster's territory, so no labeller can be right 100% of the time.

The configuration and every seed (parameters, train, validation, test, reference) live in `configs/dataset_b_config.py`. Fixed evaluation splits are written once by `scripts/generate_dataset_b_splits.py`.

### 1.2 The warp β: harder geometry, same information

Real tables are not neat Gaussian blobs. To make the geometry harder without hiding any information, X = F_β(Z) passes Z through **four affine coupling layers** (`AffineCouplingTransform`). A coupling layer splits the vector in two, keeps one half fixed, and uses it to shift and scale the other half. Because the fixed half is still available, every layer can be undone exactly (`inverse_torch`), and its Jacobian (how much it stretches space) has a closed form.

Concretely (`forward_torch`), each layer permutes the 32 coordinates, splits them into halves $(u, v)$ of 16 each, and computes

$$s = \beta \cdot \mathrm{clip}\big(\mathrm{MLP}_s(u),\, -2,\, 2\big), \qquad t = \beta \cdot \mathrm{MLP}_t(u), \qquad v' = v \odot e^{s} + t, \qquad u' = u,$$

where $\mathrm{MLP}_s$ and $\mathrm{MLP}_t$ are small tanh networks with fixed random weights and $\odot$ is element-wise multiplication. Because $s$ and $t$ depend only on the unchanged half $u$, the layer is undone by $v = (v' - t) \odot e^{-s}$. Its stretch factor is $\log\lvert\det \partial v' / \partial v\rvert = \sum_{j=1}^{16} s_j$, and the four layers' factors add up to $\log\lvert\det \partial X/\partial Z\rvert$.

- **β = 0** is the identity: $s = t = 0$ in every layer, so X = Z.
- **β = 0.5 and β = 1** bend the clusters into curved, stretched shapes (Figure 11).

Two checks make this trustworthy. The inverse reconstructs Z to within about 1.5 × 10⁻¹⁴ (at β = 1) on 256 reference rows. And on four probe rows, the largest stretching ratio (condition number) grows from 1.0 at β = 0 to 11.9 at β = 0.5 and 363 at β = 1. So β = 1 really is much harder geometry, even though X still contains exactly the same information about the categories as Z.

### 1.3 The dependence dial ρ

We want to make the categories and numbers more or less related **without changing what either looks like on its own**. B does it with **one coin flip per row**: with probability ρ, keep the row's matching category vector; otherwise, redraw all 8 categories at random. The numbers are never touched, so the distribution of X is identical for every ρ, and so is the distribution of C. As a formula, the joint law is a mixture of the "paired" law and the product of the two marginals:

$$p_\rho(c, x) = \rho\, p_{\text{paired}}(c, x) + (1 - \rho)\, p_C(c)\, p_X(x).$$

Two consequences shape the rest of the report:
- **The reference agreement falls in a straight line with ρ.** A redrawn row is right by chance 25% of the time, so the expected agreement is

  $$A(\rho) = \tfrac14 + \rho \left(A(1) - \tfrac14\right):$$

  84.92% at ρ = 1, 54.96% at ρ = 0.5 (54.84% measured on the 5,000-row reference), and 25% at ρ = 0 (25.24% measured).
- **At ρ = 0.5 the columns become linked to each other.** Because one coin decides for the whole row, if one column matches its numbers, the others probably do too. A sampler that decides each column separately cannot reproduce that, even if each column on its own looks right. §3 shows this happening.

### 1.4 What we can compute exactly, and what we cannot

Because the warp is reversible, the **clean** data are fully known:
- The exact density of any row (`compute_clean_log_density_torch`): undo the warp, evaluate the Gaussians, multiply by the stretch factor.
- The best possible label for each column given the numbers (`bayes_optimal_predictions_torch`): undo the warp and pick the most likely cluster. This is what "agreement" compares against.
- The exact distribution of the whole category vector given the numbers, including the row-level coin (`compute_exact_posterior_c_given_x`).

In formulas: write $z = F_\beta^{-1}(x)$, $\phi_{g,k}$ for the Gaussian density of cluster $k$ in group $g$, and $J = \lvert\det \partial z/\partial x\rvert$ for the stretch factor of the inverse warp. Then

$$p_X(x) = J \prod_{g=1}^{8} \Big[\tfrac14 \sum_{k=0}^{3} \phi_{g,k}(z_g)\Big], \qquad p_{\text{paired}}(c, x) = J\, 4^{-8} \prod_{g=1}^{8} \phi_{g, c_g}(z_g).$$

Dividing the joint by $p_X$ gives the exact category distribution given the numbers, with per-group cluster weights $w_{g,k}$:

$$p_\rho(c \mid x) = \rho \prod_{g=1}^{8} w_{g, c_g}(z_g) + (1 - \rho)\, 4^{-8}, \qquad w_{g,k}(z_g) = \frac{\phi_{g,k}(z_g)}{\sum_{j=0}^{3} \phi_{g,j}(z_g)}.$$

The best label for column $g$ is $k^*_g(x) = \arg\max_k \phi_{g,k}(z_g)$. Note the shape of $p_\rho(c \mid x)$: the ρ sits *outside* the product. Multiplying per-column rules $\prod_g \big[\rho\, w_{g,c_g} + (1-\rho)/4\big]$ instead gives a different distribution whenever $0 < \rho < 1$. That is the "wrong rule" that §3 tests.

What we **cannot** compute is the exact answer for a *noisy* row once the warp is on: the Gaussian noise is added after the warp, and the result has no closed form. **Only at β = 0** (no warp) is the noisy-row answer exact. That is why the decisive oracle experiment in §5 is run at β = 0.

---

## 2. How noise is added, and how a row is generated

### 2.1 Adding noise (the forward process)

Diffusion models learn to undo noise, so training needs noisy versions of clean rows. B uses the same two noise processes as A (`DatasetBGenerator.corrupt`):

Write $X_0 = X$ and $C_0 = C$ for the clean row, and $q$ for the forward (noise-adding) distribution. Noise times run from $t = 0$ (clean) to $t = 1$ (pure noise).

- **Numbers** (`ContinuousNoiseProcess`): shrink the clean row and add Gaussian noise ($I_{32}$ is the 32 × 32 identity),

  $$X_{t_X} = \alpha_{t_X} X_0 + \sigma_{t_X}\, \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, I_{32}), \qquad \alpha_t = \cos\!\big(\tfrac{\pi t}{2}\big), \quad \sigma_t = \sin\!\big(\tfrac{\pi t}{2}\big).$$

  Because $\alpha_t^2 + \sigma_t^2 = 1$, this is "variance-preserving". At t = 0 the row is clean; at t = 1 it is pure noise.
- **Categories** (`DiscreteNoiseProcess`): each of the 8 entries independently keeps its value or becomes the mask token $[M]$,

  $$q\big(C_{t_C,g} = C_{0,g} \mid C_{0,g}\big) = 1 - t_C, \qquad q\big(C_{t_C,g} = [M] \mid C_{0,g}\big) = t_C, \qquad q\big(C_{t_C} \mid C_0\big) = \prod_{g=1}^{8} q\big(C_{t_C,g} \mid C_{0,g}\big).$$

  At t = 1 everything is masked.

The two types can be given **different noise times**, $t_X$ for the numbers and $t_C$ for the categories. That freedom is what makes the cascade possible, and what creates the training-support problem in §2.4.

### 2.2 The network

One network denoises both types: a **16.6-million-parameter Transformer with 40 tokens**, one per column (32 numbers + 8 categories) (`HybridTransformer`).
- Each token knows *which* column it is (its own input and output layers), so the network can treat columns differently.
- The two noise times enter every layer through AdaLN-Zero conditioning (`AdaLNTransformerBlock`): the times set a scale and shift for each layer's activations.
- **Outputs:** a guess of the clean numbers, and, for each category column, a probability for each of the 4 values.
- **Loss** (`HybridDiffusionLoss`): squared error on the numbers plus cross-entropy on all 8 category columns (masked or not), weighted equally.

With $\hat x_0$ the network's guess of the clean numbers and $\hat p_g$ its predicted probabilities for column $g$, the training loss per row is

$$\mathcal{L} = \frac{1}{32}\,\big\lVert \hat x_0(X_{t_X}, C_{t_C}, t_X, t_C) - X_0 \big\rVert^2 \;+\; \frac18 \sum_{g=1}^{8} -\log \hat p_g\big(C_{0,g} \mid X_{t_X}, C_{t_C}, t_X, t_C\big).$$

That loss choice has a consequence that runs through the whole report. Among all functions $f$ of the network's inputs, the one that minimises the expected squared error is the conditional average:

$$\arg\min_f\; \mathbb{E}\,\big\lVert f(X_{t_X}, C_{t_C}, t_X, t_C) - X_0 \big\rVert^2 \;=\; \mathbb{E}\big[X_0 \mid X_{t_X}, C_{t_C}, t_X, t_C\big].$$

So **a network trained with squared error learns to predict the average clean value consistent with the noisy input**, not a single plausible one. Remember this for §5.

### 2.3 Three ways to generate a row

All samplers live in `HybridTabularSampler`. Each starts from pure noise and masks, and takes N steps towards clean data.

| Sampler | How it works | Network calls |
| :--- | :--- | ---: |
| **Parallel** (`sample_parallel_factorized`) | At every step, update numbers and categories together from the same network call. | N |
| **Categories-first cascade** (`sample_sequential_cascade`) | First generate all categories over N steps, with the numbers still pure noise. Then generate the numbers over N steps with the finished categories held fixed. | 2N |
| **Interleaved** (`sample_interleaved`) | Within each step, first update the categories, then update the numbers given the new categories. | 2N |

Because the cascade (N calls per stage) and interleaved (two calls per step) samplers use 2N calls in total, the fair comparison is at **equal network calls**: parallel at N = 32 against the others at N = 16 is "NFE = 32" throughout.

Each reverse step uses the network's guess of the clean row to move one step back in time, from time $t$ to an earlier time $s = t - 1/N$.

**Numbers** (`reverse_step`, `reverse_posterior_parameters`). If the clean row $x_0$ were known, the exact distribution of $X_s$ given $X_t = x_t$ would be Gaussian:

$$q(X_s \mid x_t, x_0) = \mathcal{N}\!\big(a_{t,s}\, x_t + b_{t,s}\, x_0,\; v_{t,s}\, I\big),$$

$$\alpha_{t|s} = \frac{\alpha_t}{\alpha_s}, \quad \sigma_{t|s}^2 = \sigma_t^2 - \alpha_{t|s}^2 \sigma_s^2, \quad a_{t,s} = \frac{\alpha_{t|s}\, \sigma_s^2}{\sigma_t^2}, \quad b_{t,s} = \frac{\alpha_s\, \sigma_{t|s}^2}{\sigma_t^2}, \quad v_{t,s} = \frac{\sigma_{t|s}^2\, \sigma_s^2}{\sigma_t^2}.$$

The sampler plugs in the network's guess $\hat x_0$ for $x_0$ and draws $X_s$ from this Gaussian. At the last step, $s = 0$, the variance $v_{t,0}$ is zero and the step returns $\hat x_0$ itself. Keep this in mind for §5.1: the step's randomness comes only from $v_{t,s}$, never from uncertainty about $x_0$.

**Categories** (computed inline in each sampler, e.g. the `p_unmask` lines of `sample_parallel_factorized`; the same formula as `reverse_posterior_transition`). An already revealed entry stays as it is. A masked entry is revealed with probability

$$P(\text{reveal between } t \text{ and } s) = \frac{(1 - s) - (1 - t)}{1 - (1 - t)} = \frac{t - s}{t},$$

and, when revealed, takes a value drawn from the network's predicted probabilities. At $s = 0$ every remaining mask is revealed.

### 2.4 The training-support problem

A network can only be trusted on inputs like those it saw in training. The first B models were trained **synchronously**: both types always at the same noise time, $(t, t)$. But the cascade asks for very different inputs:
- while generating categories: numbers at full noise, categories partly masked, so $(t_X, t_C) = (1, t)$;
- while generating numbers: categories clean, so $(t, 0)$.

A synchronously trained network never saw either. So the training recipe was changed to an **asymmetric mixture** of noise times (`OnlineDatasetBStream.sample_times`):

| Share | Noise times $(t_X, t_C)$ | Why |
| ---: | :--- | :--- |
| 40% | $(u, u)$ | the matched case, used by parallel sampling |
| 30% | $(u, v)$, independent | general coverage |
| 10% | $(1, u)$ | the cascade's category stage |
| 15% | (u, 0) | the cascade's number stage |
| 5% | (1, 0) exactly | the hand-over between the two stages |

Here u and v are uniform on [0, 1). The exact endpoints need their own share because a uniform draw almost never lands exactly on 0 or 1.

**The result** (central setting, same training seed): the synchronous cascade reached 63.96% agreement, the asymmetric one 84.19%. That fits the idea that the cascade had been running on inputs it was never trained for. But the new recipe also changed how random streams, validation data and checkpoints were handled. The before/after comparison therefore bundles several changes. **The clean sampler comparisons in this report always use one set of trained weights.**

### 2.5 Training recipe, and the EMA setting

Every scientific model (`scripts/train_dataset_b.py`) used AdamW (peak learning rate 2.5 × 10⁻⁴, 1,000 warm-up steps, cosine decay to 5% of the peak, weight decay 10⁻⁴, gradient-norm clipping at 1.0), batch 512, **35,000 steps**, and fresh data drawn at every step.

It also kept an **EMA** copy of the weights with decay $d = 0.9999$ and **no warm-up** (`ModelEMA`, `warmup=False`). After every optimizer step $n$, with $\theta_n$ the current raw weights,

$$\theta^{\text{EMA}}_{n} = d\, \theta^{\text{EMA}}_{n-1} + (1 - d)\, \theta_n, \qquad \theta^{\text{EMA}}_0 = \theta_0 \ (\text{random start}).$$

Unrolling this, the random start keeps weight $d^{\,n}$, and step $m$'s weights get weight $(1-d)\,d^{\,n-m}$. After $n = 35{,}000$ steps the random start still has weight $0.9999^{35000} = e^{35000 \ln 0.9999} \approx 0.030$, about 3%, and a heavy share goes to early, half-trained weights: the most recent 10,000 steps carry only $1 - 0.9999^{10000} \approx 63\%$ of the total. The evaluation script loaded these EMA weights (`load_ema_model`). Nobody noticed the cost until §5. The warm-up option was added to `ModelEMA` afterwards and used from Dataset C on. It replaces the fixed decay with $\min\big(d,\ \tfrac{1+m}{10+m}\big)$, where $m = 0, 1, 2, \dots$ counts the updates already made (so the first update uses 0.1). The decay is small at first, so the average forgets the random start within the first few hundred steps.

Two more caveats: some training curves were still improving at step 35,000, so this is not proof of convergence; and the main 3 × 3 grid has **one training seed per setting**.

---

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT-part-2-of-3.md
