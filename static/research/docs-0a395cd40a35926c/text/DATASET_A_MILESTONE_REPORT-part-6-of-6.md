> Plain text version of "Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds", part 6 of 6. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-5-of-6.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_A_MILESTONE_REPORT.html)

### C. Where Architecture & Hyperparameters DO Matter

While standard tuning cannot fix factorized parallel sampling at $N=1$, specific architectural and algorithmic modifications *could* help (none was tested on Dataset A):

```mermaid
graph LR
    subgraph S1["Standard Parallel Architecture (Fails at N=1)"]
        In1["(X_t, C_t)"] --> Backbone1["Shared Backbone"]
        Backbone1 --> HeadX1["Head X_0"]
        Backbone1 --> HeadC1["Head C_0"]
        HeadX1 --> DrawX1["Draw X_s Independently"]
        HeadC1 --> DrawC1["Draw C_s Independently"]
    end

    subgraph S2["Autoregressive / Cascaded Architecture (coupled; N=1 also needs a multimodal X head)"]
        In2["(X_t, C_t)"] --> Backbone2["Shared Backbone"]
        Backbone2 --> HeadC2["Head C_0"]
        HeadC2 --> RealizeC["Sample C_0*"]
        RealizeC --> HeadX2["Conditional Head X_0(· | C_0*)"]
        HeadX2 --> DrawX2["Draw X_s Conditioned on C_0*"]
    end
```

1. **Autoregressive / Cascaded Prediction Heads (Oracle C Architecture) & Crucial Theoretical Caveat:**
   Instead of predicting $\hat{X}_0$ and $\hat{C}_0$ in parallel, an autoregressive head samples $\hat{C}_0$ first, feeds $\hat{C}_0$ back into a conditional cross-attention or projection block, and then predicts $\hat{X}_0 \mid \hat{C}_0$. Under exact analytical posteriors (Oracle C), this coupling gives ~100% agreement in a single step ($N=1$).
   
   > [!IMPORTANT]
   > **Theoretical Distinction Between Oracle C and a Neural Cascaded MSE Head at $N=1$:**  
   > While Oracle C achieves 100% agreement at $N=1$, a naive cascaded neural MSE head will **still fail at $N=1$** whenever a category maps to a symmetric multimodal continuous distribution:
   > - *Why Oracle C succeeds at $N=1$:* Oracle C is an analytical mixture oracle: after conditioning on realized category $C_0=0$, it explicitly samples a discrete mixture index $K^* \in \{\text{Quad I}, \text{Quad III}\}$ with probability $[0.5, 0.5]$ and draws $X_0$ around *one* mode $(\pm 2, \pm 2)$.
   > - *What a Neural MSE Head $\hat{X}_\theta(X_1, C_0=0)$ predicts at $N=1$:* Because Quadrants I and III are diametrically opposite across the origin, the Bayes-optimal MMSE estimate given $X_1 \approx (0,0)$ and $C_0=0$ is the symmetric mean:
   >   $$\mathbb{E}[X_0 \mid X_1 \approx (0,0), C_0=0] = \frac{1}{2}(+2, +2) + \frac{1}{2}(-2, -2) = (0, 0)$$
   >   The final step to $s=0$ has zero bridge variance, so the output is a near-point mass at the origin ($\mathcal{W}_1 \approx 1.97$, as measured for the parallel model).
   > - *Implication:* A cascaded neural architecture is expected to speed up parity lock-in at **$N=2$ to $N=4$ steps**, as soon as continuous diffusion breaks the $+2$ vs $-2$ symmetry. This was not tested on Dataset A. It should also work at $N=1$ if categories map to *unimodal* continuous clusters. For symmetric multimodal targets at $N=1$, single-step recovery requires either multi-step symmetry breaking ($N \ge 2$) or a multimodal/mixture continuous head.
2. **Asymmetric Noise Schedules:**
   Decoupling continuous and discrete schedules ($t_{\text{cont}} \ne t_{\text{cat}}$) so discrete noise clears earlier in the trajectory is expected to give continuous diffusion a stable conditional anchor. This was not tested on Dataset A, and asymmetric training did not improve continuous fidelity in Dataset B (see its report).
3. **Scaling to Datasets B and C:**
   While the 1.26M MLP is empirically sufficient for Dataset A (2 continuous dimensions + 1 categorical bit), scaling to **Dataset B** (32 continuous dimensions + 8 categorical columns) and **Dataset C** (graph adjacency matrices + node coordinates) introduces multi-variable dependencies where a **Bidirectional Transformer with Cross-Modality Attention** was the natural candidate to evaluate. Datasets B and C did use one (16.6 M parameters in B); see their reports.

---

## 6. Summary of Scientific Conclusions & Archival Sign-Off

| Diagnostic Question | Empirical Answer | Supporting Evidence |
| :--- | :--- | :--- |
| **Did the neural baseline succeed on Dataset A?** | **Yes, on the joint structure; a small continuous gap remains.** | Raw weights, 3 trained models × 4 sampling seeds: agreement 99.96% (N=16) and 99.99% (N=64); Joint TV 0.0143 and 0.0140 against a true-data floor of 0.0133; coordinate W1 0.0591 at N=64 against a floor of 0.0345; clusters mildly under-dispersed ($\widehat\sigma \approx 0.445$ at N=16 and 0.467 at N=64, against 0.50); 4/4 modes; ~3.81 minutes of training per seed. (The EMA validation agreement of 99.92% and the best-checkpoint Joint TV of 0.0088 come from the unwarmed EMA and from selecting the best of 10 checkpoints; see the note at the top and §3.) |
| **Is marginal fidelity sufficient for evaluation?** | **No.** | Oracle B at $N=1$ has near-zero marginal error ($\mathcal{W}_{1, \text{coord}} \approx 0.04$, categorical TV $\approx 0.001$–$0.012$, at the floor) but 50% joint collapse. |
| **Can hyperparameter tuning fix single-step collapse?** | **Not tested; unlikely.** | No hyperparameter sweep was run on Dataset A. Oracle B shows that exact factorized sampling loses the coupling at $N=1$ (a property of the sampler, independent of any network). The learned model's $N=1$ collapse is a separate effect: the MSE head outputs the mean. |
| **Does sequential conditioning make hybrid diffusion faster?** | **Not shown for learned models.** | Oracle C reaches 99.98% agreement (Joint TV 0.0065 single-seed, 0.013 over four seeds) in a single step, but so does Oracle A: because $\alpha_1 = 0$, any exact sampler draws the data law in one step. The informative contrast is with the factorized Oracle B. A learned cascade was never tested on A, and an MSE continuous head cannot represent the bimodal $p(X_0 \mid C_0)$ (§5), so it would also collapse at $N=1$. |

---

## 7. Strategic Role of Dataset A in the Hybrid Diffusion Research Program

### A. Analytical Sanity Check vs. Core Research Frontiers

To position this milestone appropriately within the broader hybrid diffusion agenda:

1. **Dataset A as an Analytically Tractable Sanity Check:**
   - Dataset A was intentionally designed to be analytically tractable: low continuous dimensionality ($D=2$), a single discrete bit ($K=2$ categories), and Gaussian mixture dynamics with closed-form Bayes posteriors.
   - Its primary role is diagnostic: it provides an exact testbed where Exact Joint (Oracle A), Factorized (Oracle B), and Sequential Conditional (Oracle C) samplers can be derived and verified in closed form.
   - The finding that Oracle B recovers most of the parity alignment by $N=4$ on Dataset A ($98.7\%$ over four sampling seeds, $99.8\%$ at $N=8$) is encouraging, but it also reflects the low geometric complexity of the 2D quadrant space: once continuous particles contract toward quadrant basins ($t \lesssim 0.5$, where the posterior weight $\max_k w_k$ is already about $0.93$), the categorical and continuous draws largely agree.

2. **The Challenge Ahead: High-Dimensional & Combinatorial Regimes (Datasets B & C):**
   - We hypothesize that higher-dimensional and combinatorially constrained mixed distributions may require more reverse steps or stronger conditional coordination. Datasets B and C tested whether these difficulties persist after schedule tuning, adequate training, and strong alternative samplers (see their reports).
   - In **Dataset B** (32 continuous dimensions, 8 discrete columns with nonlinear tabular constraints) and **Dataset C** (graph adjacency matrices coupled to continuous coordinates), cross-modality dependencies involve multi-variable interactions.
   - Dataset A validates our theoretical foundations, establishes sound metric protocols ($\mathcal{W}_{1, \text{coord}}$, $\mathcal{W}_{1, \text{sliced}}$, Joint Contingency TV), and shows with exact oracles that sequential conditioning removes the factorization collapse. For learned models, it also shows that one-step MSE mean prediction is a separate obstacle. Metric comparisons should always be made against floors at matched sample sizes, and should report which network weights (EMA or raw) were evaluated. These principles inform the experimental hypotheses and architectures for Datasets B and C.

**Archival Sign-Off:** All tasks, tests, and documentation for **Dataset A** are finalized, verified, and sealed, with these deferred items still open (`docs/REVIEW_2026-11-14.md`): the EMA warm-up and a retrain with warmed-up EMA, so the EMA weights remain unvalidated; and regenerated Figures 7B, 9 and 10 (see the note after Figure 9).

> End of the document.
