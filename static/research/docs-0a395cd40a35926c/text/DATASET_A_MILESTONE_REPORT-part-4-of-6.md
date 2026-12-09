> Plain text version of "Dataset A Milestone Archive & Scientific Report: Failure Mechanisms, Discretization Dynamics, and Representation Bounds", part 4 of 6. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-3-of-6.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-5-of-6.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_A_MILESTONE_REPORT.html)

#### 2. Comprehensive Layer-by-Layer Parameter Breakdown

Every submodule, layer transformation, tensor dimension, and exact trainable parameter count is itemized below:

| Component / Submodule | PyTorch Layer Name | Layer Type & Operation | Input Shape | Output Shape | Parameters |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Continuous Time Embedding** | `time_cont_embed` | `SinusoidalTimeEmbedding(dim=128)` | `[B]` | `[B, 128]` | $0$ (fixed sinusoidal frequencies) |
| **Categorical Time Embedding** | `time_cat_embed` | `SinusoidalTimeEmbedding(dim=128)` | `[B]` | `[B, 128]` | $0$ (fixed sinusoidal frequencies) |
| **Time MLP - Layer 1** | `time_mlp.0` | `nn.Linear(256, 256)` + `nn.SiLU()` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| **Time MLP - Layer 2** | `time_mlp.2` | `nn.Linear(256, 256)` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| *(Time MLP Subtotal)* | | | | | **$131{,}584$** |
| **Continuous Coordinate Input** | `cont_proj` | `nn.Linear(2, 256)` | `[B, 2]` | `[B, 256]` | $2 \times 256 + 256 = 768$ |
| **Categorical Input Embedding** | `cat_embedding` | `nn.Embedding(3, 256)` | `[B]` | `[B, 256]` | $3 \times 256 = 768$ |
| **Observation Mask Input** | `cond_proj` | `nn.Linear(2, 256)` | `[B, 2]` | `[B, 256]` | $2 \times 256 + 256 = 768$ |
| **Input Fusion Projection** | `input_fusion` | `nn.Linear(768, 256)` | `[B, 768]` | `[B, 256]` | $768 \times 256 + 256 = 196{,}864$ |
| *(Input Embeddings & Fusion Subtotal)* | | | | | **$199{,}168$** |
| **Residual Block 1** | `blocks.0.norm1` | `nn.LayerNorm(256)` | `[B, 256]` | `[B, 256]` | $256 \times 2 = 512$ |
| | `blocks.0.fc1` | `nn.Linear(256, 256)` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| | `blocks.0.time_proj` | `nn.Linear(256, 256)` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| | `blocks.0.norm2` | `nn.LayerNorm(256)` | `[B, 256]` | `[B, 256]` | $256 \times 2 = 512$ |
| | `blocks.0.fc2` | `nn.Linear(256, 256)` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| *(Residual Block 1 Subtotal)* | `blocks.0` | `ResidualBlock(256, 256)` | `[B, 256]` | `[B, 256]` | **$198{,}400$** |
| **Residual Block 2** | `blocks.1` | `ResidualBlock(256, 256)` | `[B, 256]` | `[B, 256]` | **$198{,}400$** |
| **Residual Block 3** | `blocks.2` | `ResidualBlock(256, 256)` | `[B, 256]` | `[B, 256]` | **$198{,}400$** |
| **Residual Block 4** | `blocks.3` | `ResidualBlock(256, 256)` | `[B, 256]` | `[B, 256]` | **$198{,}400$** |
| *(Residual Backbone Subtotal)* | `blocks` | $4 \times \text{ResidualBlock}$ | `[B, 256]` | `[B, 256]` | **$793{,}600$** |
| **Post-Backbone Normalization** | `final_norm` | `nn.LayerNorm(256)` | `[B, 256]` | `[B, 256]` | $256 \times 2 = 512$ |
| **Continuous Prediction Head** | `head_continuous.0` | `nn.Linear(256, 256)` + `nn.SiLU()` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| | `head_continuous.2` | `nn.Linear(256, 2)` | `[B, 256]` | `[B, 2]` | $256 \times 2 + 2 = 514$ |
| *(Continuous Head Subtotal)* | `head_continuous` | 2-layer MLP predicting $\hat{X}_0 \in \mathbb{R}^2$ | `[B, 256]` | `[B, 2]` | **$66{,}306$** |
| **Categorical Prediction Head** | `head_categorical.0` | `nn.Linear(256, 256)` + `nn.SiLU()` | `[B, 256]` | `[B, 256]` | $256 \times 256 + 256 = 65{,}792$ |
| | `head_categorical.2` | `nn.Linear(256, 2)` | `[B, 256]` | `[B, 2]` | $256 \times 2 + 2 = 514$ |
| *(Categorical Head Subtotal)* | `head_categorical` | 2-layer MLP predicting $\hat{z}_c \in \mathbb{R}^2$ | `[B, 256]` | `[B, 2]` | **$66{,}306$** |
| **Grand Total Model Parameters** | | | | | **$1{,}257{,}476$** |

#### 3. Mathematical Operations Inside Key Modules

1. **Sinusoidal Time Embedding (`SinusoidalTimeEmbedding`):**
   Continuous and categorical diffusion times $t \in [0, 1]$ are first scaled by $1000.0$ to match standard frequency bandwidths ($t_{\text{scaled}} = 1000 \cdot t$). For embedding dimension $D_{\text{time}} = 128$ and half-dimension $H = 64$:
   $$\omega_i = \exp\left(-\frac{\ln(10000) \cdot i}{H}\right), \quad i \in \{0, 1, \dots, H-1\}$$
   $$\text{Emb}(t) = \left[ \cos(t_{\text{scaled}} \cdot \omega_0), \dots, \cos(t_{\text{scaled}} \cdot \omega_{H-1}),\, \sin(t_{\text{scaled}} \cdot \omega_0), \dots, \sin(t_{\text{scaled}} \cdot \omega_{H-1}) \right] \in \mathbb{R}^{B \times 128}$$

2. **Dual Time Fusion (`time_mlp`):**
   The continuous and categorical embeddings are concatenated and projected through a 2-layer MLP with $\text{SiLU}$ activation:
   $$\tau = \left[ \text{Emb}(t_{\text{cont}}) \,\|\, \text{Emb}(t_{\text{cat}}) \right] \in \mathbb{R}^{B \times 256}$$
   $$e_{\text{time}} = W_2 \cdot \text{SiLU}(W_1 \tau + b_1) + b_2 \in \mathbb{R}^{B \times 256}$$

3. **Input Categorical Remapping & Fusion:**
   The absorbing mask token $[M] = -1$ is mapped to index $2$:
   $$\tilde{C}_t = \begin{cases} 2 & \text{if } C_t = -1 \\ C_t & \text{if } C_t \in \{0, 1\} \end{cases}$$
   The initial trunk feature $h_0$ is produced by concatenating three projections:
   $$h_{\text{cont}} = W_{\text{cont}} X_t + b_{\text{cont}} \in \mathbb{R}^{B \times 256}$$
   $$h_{\text{cat}} = \text{Embedding}(\tilde{C}_t) \in \mathbb{R}^{B \times 256}$$
   $$h_{\text{cond}} = W_{\text{cond}} M_{\text{cond}} + b_{\text{cond}} \in \mathbb{R}^{B \times 256} \quad (\text{with } M_{\text{cond}} = [1, 1]^\top \text{ for unconditional synthesis})$$
   $$h_0 = W_{\text{fuse}} [h_{\text{cont}} \,\|\, h_{\text{cat}} \,\|\, h_{\text{cond}}] + b_{\text{fuse}} \in \mathbb{R}^{B \times 256}$$

4. **Residual Block Internal Dynamics (`ResidualBlock`):**
   Each of the four residual blocks updates features $h$ using Layer Normalization, affine transformations, $\text{SiLU}$ non-linearities, and additive time conditioning:
   $$u_1 = \text{LayerNorm}_1(h)$$
   $$u_2 = W_{\text{fc1}} \cdot \text{SiLU}(u_1) + b_{\text{fc1}}$$
   $$u_3 = u_2 + W_{\text{time}} \cdot \text{SiLU}(e_{\text{time}}) + b_{\text{time}}$$
   $$u_4 = \text{LayerNorm}_2(u_3)$$
   $$u_5 = W_{\text{fc2}} \cdot \text{Dropout}(\text{SiLU}(u_4)) + b_{\text{fc2}}$$
   $$h_{\text{out}} = h + u_5$$

5. **Dual Head Readouts:**
   Following the 4 residual blocks, features pass through final layer normalization $h_{\text{trunk}} = \text{LayerNorm}_{\text{final}}(h_4) \in \mathbb{R}^{B \times 256}$, and branch into:
   $$\hat{X}_0 = W_{x,2} \cdot \text{SiLU}(W_{x,1} h_{\text{trunk}} + b_{x,1}) + b_{x,2} \in \mathbb{R}^{B \times 2}$$
   $$\hat{z}_c = W_{c,2} \cdot \text{SiLU}(W_{c,1} h_{\text{trunk}} + b_{c,1}) + b_{c,2} \in \mathbb{R}^{B \times 2}$$

### Target Parameterization & Hybrid Loss Objective
In continuous diffusion, standard DDPM architectures typically predict noise $\epsilon$. However, in discrete diffusion (e.g., D3PM), score-matching cannot be defined because categorical state transitions have no continuous derivative.

To establish a mathematically unified hybrid objective, our network is parameterized to predict **clean data targets** $(\hat{X}_0, \hat{z}_{c_0})$ directly from noisy states $(X_t, C_t)$:
$$\mathcal{L}_{\text{total}} = \lambda_{\text{cont}} \cdot \tfrac{1}{D}\|\hat{X}_0 - X_0\|_2^2 + \lambda_{\text{cat}} \cdot \text{CrossEntropy}(\hat{z}_c, C_0), \quad (\lambda_{\text{cont}} = 1.0, \lambda_{\text{cat}} = 1.0)$$
- **Continuous Objective:** Mean Squared Error (MSE) driving $\hat{X}_0$ toward the conditional expectation $\mathbb{E}[X_0 \mid X_t, C_t]$.
- **Categorical Objective:** Multi-class cross-entropy driving $\hat{z}_c$ toward the true clean class posterior logits $\log p(C_0 \mid X_t, C_t)$.

### Neural Reverse Sampling Mechanics (`NeuralHybridSampler`)
During inference, sample generation is governed by `NeuralHybridSampler`. It takes $N$ reverse steps across the time grid $t_m = 1.0 - m/N$ ($t \to s = t - \Delta t$):
1. **Model Evaluation:** Evaluates both prediction heads in parallel:
   $$(\hat{X}_0, \hat{z}_c) = f_\theta(X_t, C_t, t, t)$$
2. **Continuous Reverse Step:** Computes the analytical Gaussian posterior mean $\mu_s(X_t, \hat{X}_0)$ and variance $\tilde\sigma_{t,s}^2 = \sigma_{t \mid s}^2\sigma_s^2/\sigma_t^2$ (the posterior variance, not the schedule noise $\sigma_s^2 = \sin^2(\pi s/2)$ used in $\mu_s$), then samples:
   $$X_s \sim \mathcal{N}\left(\mu_s(X_t, \hat{X}_0),\, \tilde\sigma_{t,s}^2 I_2\right), \quad \mu_s = \frac{\alpha_{t \mid s} \sigma_s^2}{\sigma_t^2} X_t + \frac{\alpha_s \sigma_{t \mid s}^2}{\sigma_t^2} \hat{X}_0$$
3. **Categorical Reverse Step:** Draws a candidate clean label stochastically:
   $$C_0^* \sim \text{Categorical}(\text{Softmax}(\hat{z}_c))$$
   - If $C_t \neq [M]$, the token remains unmasked: $C_s = C_t$.
   - If $C_t = [M]$, it unmasks to $C_0^*$ with probability $p_{\text{unmask}} = \frac{\beta(s) - \beta(t)}{1 - \beta(t)}$; at the boundary $s = 0.0$, $p_{\text{unmask}} = 1.0$, unmasking all remaining tokens stochastically from the predicted posterior. (Note: Deterministic `argmax` decoding is not used during generative sampling to prevent suppressing minority categories; stochastic sampling preserves exact categorical diversity).

> [!IMPORTANT]
> **Distinguishing Neural Reverse Sampling from Oracle B:**  
> Both use factorized reverse updates, but the neural sampler additionally approximates the continuous reverse marginal using a predicted clean-data estimate $\hat{X}_0 = \mathbb{E}_\theta[X_0 \mid X_t, C_t]$ and a specified Gaussian transition $\mathcal{N}(\mu_s(X_t, \hat{X}_0),\, \sigma_s^2 I_2)$, whereas Oracle B integrates over the full multimodal posterior mixture distribution $p(X_0 \mid X_t, C_t)$. Early in the reverse trajectory, when $X_t$ could belong to multiple modes, $\hat{X}_0$ averages across modes toward the origin before branching into individual quadrant basins. The neural and Oracle B step-scaling curves in Figure 9 look alike, with ~50% agreement at $N=1$ and recovery by $N \ge 4$. But the two $N=1$ collapses have **different causes**:
> - **Oracle B** fails because of factorization: its marginals are correct, but categories and quadrants are paired at random.
> - **The learned model** at $N=1$ outputs $\hat{X}_0 \approx \mathbb{E}[X_0] \approx (0,0)$, because $X_1$ carries no information. The final step to $s=0$ returns $\hat{X}_0$ with zero added noise. The result is a point mass near the origin (mean absolute coordinate $\approx 0.03$, W1 ≈ 1.96–1.97, 0/4 modes), and ~50% agreement is just the sign of near-zero coordinates.
> - A coupled (cascaded) MSE model would fail the same way at $N=1$, so the learned $N=1$ result is not evidence about factorization.

### Training Dynamics & Optimization Telemetry (20,000 Steps on Colab Tesla T4 GPU)
- **Environment & Hardware:** Google Colab Tesla T4 GPU (14.56 GB VRAM, PyTorch 2.11.0+cu130, Python 3.13)
- **Batch Size:** 1,024 (`OnlineDatasetAStream`)
- **Total Observations Processed:** $20,000 \times 1,024 = 20,480,000$ (20.48 million continuous-discrete pairs per seed)
- **Optimizer:** AdamW ($\\text{LR}_{\\max} = 2.00 \\times 10^{-4}$, weight decay $10^{-4}$, linear warmup 500 steps from $4.00 \\times 10^{-7}$, cosine decay to $1.00 \\times 10^{-5}$)
- **Throughput:** ~78,000 – 100,800 samples/sec (~10.2 – 13.1 ms/step) at steady state (starting from about 3,100–3,300 s/s at the initial uncompiled step)
- **Wall-Clock Training Times:**
  - Seed 22: **219.62 seconds (3.66 minutes)**
  - Seed 10: **234.77 seconds (3.91 minutes)**
  - Seed 99: **230.64 seconds (3.84 minutes)**
  - **3-Seed Average:** **228.34 seconds (3.81 minutes)**

![Figure 7A: Training Dynamics and Multi-Seed Validation Curves](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig7_training_and_validation_curves.png)
*Figure 7A: Empirical training and validation dynamics across 20,000 steps on Colab Tesla T4 GPU across three independent seeds (10, 22, 99). Panel A: Training loss decomposition into Continuous MSE and Categorical Cross-Entropy alongside Categorical Accuracy. Panel B: Category-geometry agreement climbing from chance (50%) to the theoretical Bayes ceiling (99.99%). Panel C: Joint contingency total variation error falling to the finite-sample floor, with per-seed minimums of 0.0075–0.0110 (stars). Panel D: Continuous Wasserstein distance contracting monotonically, alongside the step-6,000 phase transition achieving full 4/4 mode acquisition.*

**Plot-Specific Explanations (Figure 7A Training & Validation Dynamics):**
- **Panel A (Training Loss Decomposition):** Continuous MSE ($\mathcal{L}_{\text{cont}}$, dashed blue) plummets from $\sim 4.2$ at step 1 to about $1.2$ within the first 500 steps and stays there (the exact Bayes value is $1.19$ per coordinate), while Categorical Cross-Entropy ($\mathcal{L}_{\text{cat}}$, dot-dashed red) drops from $\sim 0.70$ to $\approx 0.22$, with categorical accuracy (dotted green, right axis) climbing rapidly to $\approx 86.9\%$ (the Bayes value). Total loss ($\mathcal{L}_{\text{total}}$, purple) smoothly converges toward its irreducible floor of $\approx 1.41$ (exact Bayes sum $1.406$; single-batch values at step 20,000 are $1.431$–$1.432$).
- **Panel B (Validation Parity Agreement):** Evaluated every 2,000 steps ($N=16$), agreement climbs dramatically from initial mode averaging ($\approx 49\% - 75\%$ at step 2,000) to $94\%$–$96\%$ by step 4,000 ($93.95\%$ to $96.05\%$ across the three seeds) and $96.7\%$–$98.2\%$ by step 6,000. From step 16,000 on, agreement is at least $99.75\%$ ($99.9\%$–$99.95\%$ from step 18,000), close to the theoretical Bayes ceiling ($99.9937\%$, crimson dashed line).
- **Panel C (Joint Contingency Total Variation Distance):** Joint TV error drops precipitously from initial factorization breakdown ($\approx 0.47 - 0.70$ at step 2,000) down to $<0.10$ by step 4,000. All three seeds reach the finite-sample floor. Per-seed minimum checkpoints are **0.0075** (Seed 10, step 16k), **0.0110** (Seed 22, step 16k) and **0.0080** (Seed 99, step 20k), marked with gold stars.
  - Each star is the minimum of 10 noisy 2,000-vs-2,000 evaluations. For exact data the single-evaluation floor is $0.0247 \pm 0.0086$ and the best of 10 is $0.0124 \pm 0.0035$, so the minima are biased downward.
  - The crimson 0.0110 line is a single oracle draw at a different sample size, not a threshold.
  - These validation metrics use the EMA model.
- **Panel D (Continuous Transport & Mode Discovery):** Continuous Wasserstein distance $\mathcal{W}_1$ contracts monotonically from $\approx 1.90$ (step 2,000) down to $\approx 0.41 - 0.44$ (step 20,000). The right axis (purple step curve) marks a qualitative transition **between steps 4,000 and 6,000** (validation runs every 2,000 steps; step 6,000 is the first evaluation with all four quadrant modes above the $5\%$ occupancy threshold), and $4/4$ coverage holds at every later evaluation.

<!-- MULTI_SEED_BENCHMARK_START -->
### Multi-Seed Empirical Verification Summary

- **Benchmark Run Timestamp:** October 31, 2026 (12:54 UTC)
- **Evaluated Random Seeds:** `['10', '22', '99']`
- **Evaluation Batch:** 4,000 generated particles per seed against 10,000 immutable reference samples.

| Seed | Final Agreement | Best Joint TV (Step) | Cont $\\mathcal{W}_{1,\\text{coord}}$ ($N=16$) | Cont $\\mathcal{W}_{1,\\text{coord}}$ ($N=64$) | Mode Coverage | Final Loss | Wall-Clock Runtime |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | 99.95% | **0.0075** (Step 16k) | 0.0963 | 0.0508 | 4 / 4 | 1.4321 | 234.77s (3.91 min) |
| **22** | 99.9% | **0.0110** (Step 16k) | 0.0852 | 0.0279 | 4 / 4 | 1.4317 | 219.62s (3.66 min) |
| **99** | 99.9% | **0.0080** (Step 20k) | 0.0853 | 0.0438 | 4 / 4 | 1.4314 | 230.64s (3.84 min) |
| **Mean ± Std** | **99.92% ± 0.03%** | **0.0088 ± 0.0019** | **0.0889 ± 0.0063** | **0.0408 ± 0.0118** | **4 / 4 (100%)** | **1.4317 ± 0.0004** | **228.34s (3.81 min)** |

> [!NOTE]
> **Two networks in this table.** The *Final Agreement* and *Best Joint TV* columns come from training-time validation with the **EMA** model. The W1 columns come from the original Phase 4 run (one sampling seed per model, Colab GPU), which loads the **raw** weights of `best.pt` (step 16,000 for seeds 10 and 22, step 20,000 for seed 99).
> - This explains the gap between the EMA validation W1 of about 0.41–0.44 (Figure 7A, Panel D) and the Phase 4 W1 of 0.03–0.10.
> - The neural sampler has no posterior-variance correction; the bridge correction (§2.3 and the section "Resolution of Continuous Posterior Variance" in §4) applies to Oracle A only.
> - The original GPU runs cannot be replayed bit-for-bit on CPU, because the random streams differ. The multi-seed re-evaluation below supersedes the W1 columns of this table.

### Phase 4 Multi-Seed Re-Evaluation (raw vs EMA weights)

Each trained model (`latest.pt`, step 20,000) was re-evaluated with four sampling seeds (42, 11001, 22002, 33003), giving 12 runs per budget. Every run uses 4,000 generated samples against the fixed 10,000-row reference, with raw weights, on CPU. Finite-sample floors come from 300 exact-vs-exact replicates at the same sample sizes. The EMA weights were evaluated once per model (sampling seed 42) for comparison. Reproduce with:
```bash
bash scripts/diagnostics/run_dataset_a_multiseed_eval.sh
python scripts/diagnostics/summarize_dataset_a_multiseed.py
python scripts/diagnostics/dataset_a_metric_floors.py
```

| Weights | $N$ | Agreement | Joint TV | Coordinate $\mathcal{W}_1$ | Sliced $\mathcal{W}_1$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Raw (12 runs) | 1 | 49.79% ± 0.62% | 0.5021 ± 0.0062 | 1.9623 ± 0.0009 | 1.7758 ± 0.0012 |
| Raw (12 runs) | 4 | 97.50% ± 0.30% | 0.0316 ± 0.0050 | 0.2823 ± 0.0056 | 0.2563 ± 0.0050 |
| Raw (12 runs) | 16 | 99.96% ± 0.02% | 0.0143 ± 0.0031 | 0.0854 ± 0.0069 | 0.0789 ± 0.0050 |
| Raw (12 runs) | 64 | 99.99% ± 0.01% | 0.0140 ± 0.0061 | 0.0591 ± 0.0068 | 0.0547 ± 0.0057 |
| EMA (3 runs) | 16 | 99.90% | 0.0205 | 0.4108 | 0.3926 |
| EMA (3 runs) | 64 | 99.98% | 0.0253 | 0.5933 | 0.5527 |
| **Exact-data floor** | — | 99.99% | **0.0133 ± 0.0054** | **0.0345 ± 0.0118** | **0.0392 ± 0.0107** |

± is the SD over the 12 runs (3 trained models × 4 sampling seeds).

**Findings:**
- **Joint structure is recovered.** With raw weights at $N \ge 16$, agreement is at the Bayes ceiling and Joint TV is at the exact-data floor.
- **A small continuous discrepancy remains.** At $N=64$, coordinate and sliced W1 are about 1.4–1.7× the floor mean, consistently across all 12 runs (range 0.048–0.068 coordinate). The original single-seed N=64 value of $0.0408 \pm 0.0118$ was a favourable draw.
- **The EMA weights are much worse on continuous fidelity** (W1 0.41–0.59, getting *worse* with more steps), even though their agreement is still near the ceiling. Agreement alone does not reveal this. With decay 0.9999, no warmup and 20,000 steps, the EMA still carries about 13.5% of its random initialization. Future runs should use an EMA warmup or decay ≈ 0.999 before relying on EMA weights.
- **Mode coverage:** 4/4 modes are occupied in all runs at $N \ge 2$, with per-mode frequencies of about 0.23–0.27 within the 1.2-radius window.
<!-- MULTI_SEED_BENCHMARK_END -->
### Empirical Analysis: Why Generation Quality Dramatically Improved

During early iterative development, generated samples exhibited blurry inter-quadrant artifacts and occasional parity mismatch. In the final Phase 4 benchmark (raw weights), generated samples achieve clean clustering and 99.96% agreement at $N=16$. Three factors plausibly contributed (no ablation was run), and a fourth commonly assumed one (EMA) did not:

1. **Bug Resolution in Neural Reverse Sampler (`neural_sampler.py`):**
   - *Time Tensor Signature:* Earlier un-synced sampler versions omitted `t_cat` in the final boundary cleanup pass at $t=0$, degrading categorical resolution. The unified call `model(xt, ct, t_cont, t_cat)` restored full time conditioning.
   - *Vectorized Posterior Unmasking:* The reverse categorical transition explicitly evaluates the closed-form unmasking probability:
     $$p_{\text{unmask}}(s \mid t) = \frac{\beta(s) - \beta(t)}{1 - \beta(t)}$$
     with the analytical boundary guarantee that at $t_{\text{next}} = 0.0$, $p_{\text{unmask}} = 1.0$, ensuring all particles unmask stochastically according to the predicted posterior distribution $C_0^* \sim \text{Categorical}(\text{Softmax}(\hat{z}_c))$ without deterministic argmax truncation. (Deterministic `argmax` decoding is reserved strictly for mode-seeking evaluation).
2. **Full 20,000-Step GPU Training Budget:**
   - In small smoke runs (1,000–2,000 steps), the network had only seen $\sim 1\text{M}$ samples; the continuous heads had not yet crisply separated the four quadrant modes.
   - At 20,000 steps ($B=1024$), the model ingests **20.48 million training observations**, allowing the AdamW optimizer to place the mode centers $(\pm 2, \pm 2)$ accurately (generated cluster means lie within about 0.1 of the true centres).
3. **Discretization Budget Scaling ($N = 16$ Steps):**
   - Single-step reverse sampling ($N=1$) collapses to $\sim 50\%$ agreement. For the learned model, the MSE head outputs the global mean at $t=1$, producing a point mass near the origin.
   - Multi-step reverse sampling ($N=16$) gives continuous particles enough steps to contract gradually into quadrant basins while discrete tokens unmask in lockstep.
4. **Exponential Moving Average ($\alpha = 0.9999$) — not a contributor here:**
   - The Phase 4 results use the raw weights.
   - With decay 0.9999 and no warmup, the EMA average after 20,000 steps still carries about $e^{-2} \approx 13.5\%$ weight on the random initialization. The EMA model is markedly underdispersed (coordinate W1 0.41 at N=16 and 0.59 at N=64).
   - A shorter EMA horizon (e.g. decay 0.999) or an EMA warmup schedule would be needed for EMA weights to be useful at this training length.

---

> End of part 4 of 6. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-5-of-6.md
