> Plain text version of "Dataset B Specification: Nonlinear Mixed Tables with Controlled Dependence and Invertible Coupling", part 1 of 2. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-2-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_SPEC.html)

# Dataset B Specification: Nonlinear Mixed Tables with Controlled Dependence and Invertible Coupling

**Dataset Identifier:** Dataset B (Nonlinear Mixed Tabular Benchmark)  
**Status:** **ACTIVE / READY FOR IMPLEMENTATION**  
**Preceding Milestone:** Dataset A ([`docs/DATASET_A_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_A_MILESTONE_REPORT-part-1-of-6.md) — 100% Completed & Archived)  
**Hardware Target:** Google Colab Tesla T4 / A100 GPU  
**Date:** October 30, 2026  

---

## 1. Scientific Bridge: From Dataset A to Dataset B

### What We Learned from Dataset A
In Dataset A (the 2D parity Gaussian mixture), we established the foundational diagnostic baseline by decoupling algorithmic sampling errors from neural denoiser approximation errors:

1. **The Single-Step Factorization Collapse ($N=1$):**
   When sampling in a single reverse step ($t=1.0 \to 0.0$), factorizing the reverse transition into independent marginal draws collapses category-geometry agreement to **49.9% (pure chance)** and inflates Joint TV to **0.501**, even with *mathematically exact marginal posteriors* (Oracle B).
2. **The Marginal Fidelity Illusion:**
   At $N=1$, both continuous coordinates and discrete tokens exhibit near-zero marginal error (Mean Coordinate-wise $\mathcal{W}_{1, \text{coord}} \approx 0.0298$, Sliced $\mathcal{W}_{1, \text{sliced}} \approx 0.0392$, Categorical TV $\le 0.012$), matching the empirical two-sample Monte Carlo reference noise floor. Standard 1D marginal metrics completely conceal catastrophic failure in joint cross-modality coupling.
3. **Recovery via Multi-Step Sampling and Sequential Conditioning:**
   - Multi-step reverse sampling ($N \ge 16$) closes the factorization lag, achieving **100.00% ± 0.00% validation agreement** and **Joint Contingency TV = 0.0213 ± 0.0010** across three independent random seeds.
   - Exact sequential conditioning (Oracle C) restores **100.0% agreement and Joint TV = 0.016 in a single step ($N=1$)** by applying the exact probability chain rule $p(C) \cdot p(X \mid C)$ to condition continuous updates on newly realized discrete states.
4. **Limits of Scaling on Toy Geometry:**
   Network capacity scaling and hyperparameter tuning cannot overcome the mathematical conditional independence assumption at $N=1$ within factorized models. However, because Dataset A is low-dimensional ($d=2, K=2$) with wide cluster separation ($4\sigma$), parallel factorized sampling recovers parity alignment in just $N=4$ steps. Dataset A is asymptotically solved.

### The Scientific Imperative for Dataset B
Dataset A investigated a single binary parity bit coupled to 2D continuous coordinates. In contrast, real-world mixed-type tabular data (e.g. medical records, financial transactions, industrial telemetry) features:
- **High-dimensional combinatorial discrete spaces:** Multiple categorical columns with multiple levels ($K^G \gg 2$).
- **Nonlinear continuous manifold geometry:** Continuous variables are not simple isotropic Gaussians, but complex nonlinearly coupled manifolds.
- **Asymmetric cross-modality dependencies:** Categorical states govern continuous subgroup distributions, while continuous coordinates carry signals about discrete classes.

**Primary Research Question for Dataset B:**  
*Does the single-step factorization collapse and discretization lag discovered in Dataset A amplify in high-dimensional mixed tables? When continuous coordinates undergo nonlinear transformations, can standard parallel diffusion models faithfully capture joint cross-modality dependencies, or do sequential conditional cascades ($p(C) p(X \mid C)$) and cross-attention architectures become mandatory?*

---

## 2. Mathematical Formulation & Ground Truth Law

Dataset B defines a high-dimensional tabular distribution over 8 categorical columns $C \in \{0, 1, 2, 3\}^8$ and 32 continuous dimensions $X \in \mathbb{R}^{32}$.

```mermaid
flowchart LR
    subgraph S1["1. Discrete Latents"]
        C1["C_1 ~ Cat(pi_1)"]
        Cdots["C_2 ... C_7"]
        C8["C_8 ~ Cat(pi_8)"]
    end

    subgraph S2["2. Group Continuous Draws"]
        Z1["Z_1 ~ N(mu_1, Sigma_1) in R^4"]
        Zdots["Z_2 ... Z_7"]
        Z8["Z_8 ~ N(mu_8, Sigma_8) in R^4"]
    end

    subgraph S3["3. Concatenation and Invertible Coupling"]
        Z["Z = (Z_1, ..., Z_8) in R^32"]
        Transform["Nonlinear Coupling F_beta(Z)"]
        X["X in R^32"]
    end

    subgraph S4["4. Controlled Dependence"]
        Pair["(C, X) with prob rho"]
        Uncouple["(C_indep, X) with prob 1 - rho"]
    end

    C1 --> Z1
    Cdots --> Zdots
    C8 --> Z8
    Z1 --> Z
    Zdots --> Z
    Z8 --> Z
    Z --> Transform
    Transform --> X
    X --> Pair
    X --> Uncouple
```

### A. Discrete Latents
For group $g \in \{1, \dots, 8\}$, the discrete variable $C_g$ is drawn independently from a uniform categorical distribution over $K=4$ levels:
$$C_g \sim \text{Categorical}(\pi_g), \quad \pi_g = [0.25, 0.25, 0.25, 0.25]$$
The full discrete configuration vector is $C = (C_1, \dots, C_8) \in \{0, 1, 2, 3\}^8$, representing $4^8 = 65,536$ unique categorical states.

### B. Group-Conditioned Continuous Gaussians
Conditional on category $C_g = k \in \{0, 1, 2, 3\}$, the 4-dimensional continuous latent vector $Z_g \in \mathbb{R}^4$ is sampled from a group-specific multivariate Gaussian:
$$Z_g \mid (C_g = k) \sim \mathcal{N}(\mu_{g,k}, \Sigma_{g,k}), \quad Z_g \in \mathbb{R}^4$$

- **Fixed Parameter Initialization:**  
  The cluster means $\mu_{g,k} \in \mathbb{R}^4$ and covariance matrices $\Sigma_{g,k} \in \mathbb{R}^{4 \times 4}$ are generated **once** using a dedicated parameter seed (`param_seed = 42`) and saved to `data/dataset_B/parameters.npz`.
- **Positive-Definiteness & Trace Regularization Guarantee:**  
  Each covariance matrix is constructed via regularized Wishart-style blocks with trace normalization:
  $$S_{g,k} = A_{g,k} A_{g,k}^T + \delta I_4, \quad \Sigma_{g,k} = 4 \cdot \frac{S_{g,k}}{\operatorname{tr}(S_{g,k})}$$
  where $A_{g,k} \sim \mathcal{N}(0, 0.5^2)$ and $\delta = 0.25$, ensuring strict positive definiteness ($\lambda_{\min}(S) \ge 0.25$) while preserving isotropic average group variance ($\operatorname{tr}(\Sigma_{g,k}) = 4$).

The latent continuous vector is formed by concatenation:
$$Z = [Z_1, Z_2, \dots, Z_8] \in \mathbb{R}^{32}$$

### C. Invertible Nonlinear Coupling Transform ($F_\beta$)
To create complex, non-Gaussian continuous geometries with closed-form density evaluation and exact reconstruction, $Z$ is transformed via an **invertible affine coupling map**:
$$X = F_\beta(Z), \quad X \in \mathbb{R}^{32}$$
where $\beta \in [0.0, 1.0]$ is the nonlinearity control parameter:
- **$\beta = 0.0$ (Linear Baseline):** $F_{\beta=0}(Z) = Z$ (Identity transform).
- **$\beta > 0.0$ (Nonlinear Manifold):** Composition of $L = 4$ alternating affine coupling layers ($F_\beta = f_4 \circ f_3 \circ f_2 \circ f_1$). For each layer $l \in \{1, \dots, 4\}$ with fixed pseudo-random channel permutation $\pi_l$:
  Permute $\widetilde{Z} = \pi_l(Z^{(l-1)})$ and split into $(\mathbf{u}, \mathbf{v})$ with $\mathbf{u} \in \mathbb{R}^{16}, \mathbf{v} \in \mathbb{R}^{16}$.
  $$\mathbf{u}' = \mathbf{u}$$
  $$\mathbf{v}' = \mathbf{v} \odot \exp(\beta \cdot s_l(\mathbf{u})) + \beta \cdot t_l(\mathbf{u})$$
  where $s_l, t_l: \mathbb{R}^{16} \to \mathbb{R}^{16}$ are fixed, deterministic 2-layer MLPs (hidden dimension 64, tanh activations). The layer output is $Z^{(l)} = \pi_l^{-1}([\mathbf{u}', \mathbf{v}'])$.
- **Exact Analytical Inverse ($F_\beta^{-1} = f_1^{-1} \circ f_2^{-1} \circ f_3^{-1} \circ f_4^{-1}$):**
  Each layer inverse in reverse order:
  $$\mathbf{u} = \mathbf{u}'$$
  $$\mathbf{v} = (\mathbf{v}' - \beta \cdot t_l(\mathbf{u})) \odot \exp(-\beta \cdot s_l(\mathbf{u}))$$
- **Invertibility Verification Requirement:**
  Automated tests must strictly assert:
  $$\|F_\beta^{-1}(F_\beta(Z)) - Z\|_\infty < 10^{-6} \quad \forall Z \in \mathbb{R}^{32}$$

### D. Dependence Parameter Control ($\rho$)
To study model failure modes as a function of discrete-continuous coupling strength, we introduce correlation control parameter $\rho \in [0.0, 1.0]$:
$$p_\rho(C, X) = \rho \cdot p_{\text{paired}}(C, X) + (1 - \rho) \cdot p(C) \cdot p(X)$$
- **Implementation Mechanism:**  
  For each observation $(C_0, X_0)$, sample a Bernoulli indicator $B \sim \text{Bernoulli}(\rho)$:
  - If $B = 1$: retain the paired configuration $(C, X = F_\beta(Z))$.
  - If $B = 0$: replace the entire categorical vector $C$ with an independently drawn configuration $C' \sim p(C)$, while preserving $X$.
- **Strict Invariance Invariant:**  
  For all $\rho \in [0.0, 1.0]$:
  1. The marginal continuous law $p(X)$ is **strictly identical**.
  2. The marginal categorical law $p(C)$ is **strictly identical** (each column uniform over 4 levels).
  3. Only the joint mutual information $I(C; X)$ sweeps from zero ($\rho = 0.0$) to maximal dependence ($\rho = 1.0$).

---

## 3. Experimental Factorial Design

The primary benchmark evaluates a $3 \times 3$ factorial sweep:
1. **Coupling Nonlinearity:** $\beta \in \{0.0 \text{ (Linear)}, 0.5 \text{ (Moderate Nonlinearity)}, 1.0 \text{ (High Nonlinearity)}\}$
2. **Joint Dependence:** $\rho \in \{0.0 \text{ (Independent)}, 0.5 \text{ (Partial Coupling)}, 1.0 \text{ (Deterministic Coupling)}\}$

```
Factorial Sweep Grid (9 Benchmark Conditions):
                rho = 0.0 (Uncoupled)   rho = 0.5 (Intermediate)   rho = 1.0 (Full Coupling)
beta = 0.0      [Linear, Indep]         [Linear, Partial]          [Linear, Full]
beta = 0.5      [Moderate, Indep]       [Moderate, Partial]        [Moderate, Full]
beta = 1.0      [Nonlinear, Indep]      [Nonlinear, Partial]       [Nonlinear, Full]
```

### Diagnostic Questions:
1. Does joint error rise systematically with dependence $\rho$ when continuous geometry $\beta$ is held constant?
2. Does increasing continuous nonlinearity $\beta$ degrade categorical recovery even when the discrete noise process is identical?
3. What is the minimum reverse step budget $N$ needed to resolve joint dependencies in 32 dimensions compared to 2 dimensions?

---

## 4. Models, Architectures, and Baselines

Dataset A used a 1.26M-parameter Residual MLP with a single input projection. In Dataset B, there are 8 categorical columns and 32 continuous dimensions. This tabular structure demands a dedicated representation strategy that reflects the set-like, permutation-symmetric nature of tabular features.

---

### A. Architectural Principles & Scientific Inductive Biases

#### 1. Why 1D Sequence Positional Encodings Are Excluded (No RoPE, No 1D Sinusoidal)
In sequence modalities (NLP, audio, 1D trajectories), token $i$ is temporally or linguistically contiguous with token $i+1$. Standard 1D positional encodings (sinusoidal, learned 1D, or RoPE) impose a metric decay bias where attention is penalized for larger index differences $|i - j|$.  
In tabular data, the ordering of columns in memory or CSV format is **entirely arbitrary**. Continuous variable $X_0$ is not "closer" to $X_1$ than to $X_{31}$. Applying 1D sequence position embeddings injects a spurious, non-physical inductive bias that degrades tabular modeling. Therefore, **the main baseline strictly avoids sequence positional encodings (RoPE or 1D sinusoidal)**.

#### 2. Why Ground-Truth Group Structure Must NOT Be Leaked into the Baseline
In the synthetic Dataset B generator, variables are generated in 8 groups of $(C_g, Z_g \in \mathbb{R}^4)$. However, in real-world tabular data (e.g., patient EHR, census tables, financial telemetry), continuous and discrete columns do not arrive with pre-labeled clustering tags indicating which continuous features depend on which categorical column.  
- If our baseline model grouped $(X_{4g \dots 4g+3}, C_g)$ into pre-fused tokens or applied block-diagonal attention masks, the model would receive the exact synthetic data-generating partition for free, trivializing the benchmark.  
- **Scientific Goal:** The baseline model must discover the cross-modality couplings dynamically through all-to-all bidirectional self-attention across an unstructured set of features.  
- Group-aware embeddings are relegated strictly to an **optional ablation** to quantify the marginal value of knowing true feature groups.

#### 3. Separate 40-Token Set Representation
Each of the 32 continuous scalars and 8 categorical variables is treated as an **individual token**, yielding a sequence length of:
$$L = 32 \text{ (continuous)} + 8 \text{ (categorical)} = 40 \text{ tokens}$$
With $L = 40$, the bidirectional self-attention matrix requires only $40 \times 40 = 1,600$ entries per head, executing in microseconds on GPU while providing an unconstrained receptive field between all feature pairs.

---

### B. Formal Mathematical Formulation: The 40-Token Feature-Identity Transformer

Let the noisy input state at diffusion time $(t_{\text{cont}}, t_{\text{cat}})$ be:
$$X = [x_0, x_1, \dots, x_{31}] \in \mathbb{R}^{32}$$
$$C = [c_0, c_1, \dots, c_7] \in \{0, 1, 2, 3, \text{MASK}\}^8, \quad \text{MASK} = -1 \text{ (remapped to index 4)}$$
and model hidden dimension $D = 384$.

```mermaid
flowchart TD
    subgraph Inputs["1. Raw Observations (40 Channels)"]
        x0["x_0 (scalar)"]
        x31["x_31 (scalar)"]
        c0["c_0 (category)"]
        c7["c_7 (category)"]
    end

    subgraph FeatureTokenization["2. Feature-Specific Projections"]
        p0["w_0 * x_0 + b_0"]
        p31["w_31 * x_31 + b_31"]
        e0["E_0(c_0)"]
        e7["E_7(c_7)"]
    end

    subgraph Identities["3. Additive Inductive Biases"]
        u_cont["Feature IDs: u_0 ... u_31"]
        u_cat["Feature IDs: u_32 ... u_39"]
        m_cont["Modality: m_cont"]
        m_cat["Modality: m_cat"]
    end

    subgraph Tokens["4. Initial Token Sequence (L = 40)"]
        z0["z_0 in R^D"]
        z31["z_31 in R^D"]
        z32["z_32 in R^D"]
        z39["z_39 in R^D"]
    end

    subgraph Backbone["5. Bidirectional Transformer Encoder (6 Blocks, AdaLN-Zero)"]
        Blocks["Full 40 x 40 Self-Attention + MLP<br/>Conditioned on t_cont, t_cat via AdaLN"]
    end

    subgraph Heads["6. Feature-Specific Dual Prediction Heads"]
        out_cont["32 Linear Heads to x0_hat in R^32"]
        out_cat["8 Linear Heads to logits_c0 in R^(8 x 4)"]
    end

    x0 --> p0
    x31 --> p31
    c0 --> e0
    c7 --> e7

    p0 --> z0
    u_cont --> z0
    m_cont --> z0

    p31 --> z31
    u_cont --> z31
    m_cont --> z31

    e0 --> z32
    u_cat --> z32
    m_cat --> z32

    e7 --> z39
    u_cat --> z39
    m_cat --> z39

    z0 --> Blocks
    z31 --> Blocks
    z32 --> Blocks
    z39 --> Blocks
    Blocks --> out_cont
    Blocks --> out_cat
```

#### 1. Continuous Scalar Tokenization ($i \in \{0, \dots, 31\}$)
Each continuous variable $x_i \in \mathbb{R}$ possesses its own feature-specific linear projection:
$$\mathbf{h}_i^{\text{cont}} = x_i \cdot \mathbf{w}_i^{\text{cont}} + \mathbf{b}_i^{\text{cont}} \quad \in \mathbb{R}^D$$
where $\mathbf{w}_i^{\text{cont}}, \mathbf{b}_i^{\text{cont}} \in \mathbb{R}^D$ are dedicated learnable parameters for feature $i$.  
Each token then receives its unique learnable feature identity and continuous modality indicator:
$$\mathbf{z}_i^{(0)} = \mathbf{h}_i^{\text{cont}} + \mathbf{u}_i^{\text{feat}} + \mathbf{m}_{\text{cont}} \quad \in \mathbb{R}^D$$
where:
- $\mathbf{u}_i^{\text{feat}} \in \mathbb{R}^D$ is the learnable feature-identity vector for continuous channel $i \in \{0, \dots, 31\}$.
- $\mathbf{m}_{\text{cont}} \in \mathbb{R}^D$ is the global continuous modality embedding.

#### 2. Categorical Value Tokenization ($j \in \{0, \dots, 7\}$)
Each categorical variable $c_j \in \{0, 1, 2, 3, 4\}$ (with index 4 representing the absorbing MASK token) indexes into its dedicated categorical embedding dictionary:
$$\mathbf{h}_j^{\text{cat}} = \mathbf{E}_j^{\text{cat}}[c_j] \quad \in \mathbb{R}^D, \quad \mathbf{E}_j^{\text{cat}} \in \mathbb{R}^{5 \times D}$$
Each categorical token receives its unique learnable feature identity and discrete modality indicator:
$$\mathbf{z}_{32 + j}^{(0)} = \mathbf{h}_j^{\text{cat}} + \mathbf{u}_{32 + j}^{\text{feat}} + \mathbf{m}_{\text{cat}} \quad \in \mathbb{R}^D$$
where:
- $\mathbf{u}_{32 + j}^{\text{feat}} \in \mathbb{R}^D$ is the learnable feature-identity vector for categorical channel $j \in \{0, \dots, 7\}$.
- $\mathbf{m}_{\text{cat}} \in \mathbb{R}^D$ is the global categorical modality embedding.

#### 3. Diffusion Time Conditioning (AdaLN-Zero)
Continuous and discrete noise levels are embedded independently via sinusoidal encoders and fused:
$$\mathbf{e}_{\text{time}} = \operatorname{MLP}_{\text{time}}\big([\operatorname{Sinusoidal}(t_{\text{cont}}) \,\|\, \operatorname{Sinusoidal}(t_{\text{cat}})]\big) \quad \in \mathbb{R}^D$$
Inside each Transformer encoder block $l \in \{1, \dots, N_{\text{blocks}}\}$, condition vector $\mathbf{e}_{\text{time}}$ predicts 6 dimension-wise modulation parameters via a linear projection with zero-initialized final layer (AdaLN-Zero):
$$(\boldsymbol{\gamma}_1, \boldsymbol{\beta}_1, \boldsymbol{\alpha}_1, \boldsymbol{\gamma}_2, \boldsymbol{\beta}_2, \boldsymbol{\alpha}_2) = \operatorname{Linear}(\mathbf{e}_{\text{time}}) \quad \in \mathbb{R}^{6D}$$
The block updates representations across all $L=40$ tokens via:
$$\widetilde{\mathbf{z}}_k = \mathbf{z}_k^{(l-1)} + \boldsymbol{\alpha}_1 \odot \operatorname{Attention}\Big((1 + \boldsymbol{\gamma}_1) \odot \operatorname{LayerNorm}(\mathbf{z}_k^{(l-1)}) + \boldsymbol{\beta}_1\Big)$$
$$\mathbf{z}_k^{(l)} = \widetilde{\mathbf{z}}_k + \boldsymbol{\alpha}_2 \odot \operatorname{MLP}\Big((1 + \boldsymbol{\gamma}_2) \odot \operatorname{LayerNorm}(\widetilde{\mathbf{z}}_k) + \boldsymbol{\beta}_2\Big)$$

#### 4. Dual Prediction Heads
From the final layer representations $\mathbf{Z}^{(N_{\text{blocks}})} \in \mathbb{R}^{B \times 40 \times D}$:
- **Clean Continuous Coordinate Prediction ($\hat{X}_0 \in \mathbb{R}^{32}$):**  
  Each continuous token $i \in \{0, \dots, 31\}$ is projected to a scalar via its own linear head:
  $$\hat{x}_{0, i} = (\mathbf{w}_i^{\text{out}})^T \mathbf{z}_i^{(N_{\text{blocks}})} + b_i^{\text{out}} \in \mathbb{R}$$
- **Clean Categorical Logit Prediction ($\hat{\mathbf{L}}_0 \in \mathbb{R}^{8 \times 4}$):**  
  Each categorical token $32 + j \in \{32, \dots, 39\}$ is projected to 4-class logits:
  $$\hat{\mathbf{l}}_{0, j} = \mathbf{W}_j^{\text{logits}} \mathbf{z}_{32 + j}^{(N_{\text{blocks}})} + \mathbf{b}_j^{\text{logits}} \in \mathbb{R}^4$$

---

### C. Permutation Equivariance Property & Mathematical Verification

Because the architecture utilizes full bidirectional self-attention and index-free feature-identity vectors (without 1D sequence positional embeddings), it satisfies exact **channel-wise permutation equivariance**.

#### Mathematical Statement:
Let $\pi$ be an arbitrary permutation of the 40 feature channels acting on the inputs, feature identities, and per-feature projection weights:
1. Permute continuous inputs: $X_\pi = \pi_{\text{cont}}(X)$
2. Permute categorical inputs: $C_\pi = \pi_{\text{cat}}(C)$
3. Permute feature identities: $\mathbf{u}_{\pi}^{\text{feat}} = \pi(\mathbf{u}^{\text{feat}})$
4. Permute tokenizers and heads accordingly: $\mathbf{w}_\pi^{\text{cont}} = \pi(\mathbf{w}^{\text{cont}})$, $\mathbf{E}_\pi^{\text{cat}} = \pi(\mathbf{E}^{\text{cat}})$.

Then, the output predictions satisfy:
$$\hat{X}_0(\pi(X), \pi(C), \pi(\mathbf{u}^{\text{feat}})) = \pi_{\text{cont}}(\hat{X}_0(X, C, \mathbf{u}^{\text{feat}}))$$
$$\hat{\mathbf{L}}_0(\pi(X), \pi(C), \pi(\mathbf{u}^{\text{feat}})) = \pi_{\text{cat}}(\hat{\mathbf{L}}_0(X, C, \mathbf{u}^{\text{feat}}))$$

**Invariance Verification Requirement for Implementing Agents:**  
In `tests/test_model_and_overfit.py`, incoming agents must assert that permuting the channel order together with the feature identity indices produces identical numerical predictions within float32 tolerance:
$$\left\| \pi^{-1}\Big(\operatorname{Model}\big(\pi(X), \pi(C), \pi(\mathbf{u})\big)\Big) - \operatorname{Model}(X, C, \mathbf{u}) \right\|_\infty < 10^{-6}$$

---

### D. Modular Architecture & Experimental Ablation Matrix

The architecture must decouple the **Tokenization/Embedding Layer**, the **Backbone**, and the **Diffusion/Sampling Processes** so representation choices can be swapped via configuration flags without changing reverse diffusion algorithms.

| Variant | Token Count | Continuous Encoding | Categorical Encoding | Inductive Bias / Hypothesis |
| :--- | :---: | :--- | :--- | :--- |
| **Baseline (Proposed)** | **40** | Scalar projection $\mathbf{w}_i^{\text{cont}} x_i + \mathbf{u}_i^{\text{feat}} + \mathbf{m}_{\text{cont}}$ | Embedding $\mathbf{E}_j^{\text{cat}}[c_j] + \mathbf{u}_{32+j}^{\text{feat}} + \mathbf{m}_{\text{cat}}$ | **Permutation-symmetric tabular baseline.** Column identities learned; zero spatial/group leakage. |
| **Ablation 1: Sequence Positional Encoding** | 40 | $\mathbf{w}_i x_i + \operatorname{PE}_{\text{1D}}(i) + \mathbf{m}_{\text{cont}}$ | $\mathbf{E}_j[c_j] + \operatorname{PE}_{\text{1D}}(32+j) + \mathbf{m}_{\text{cat}}$ | Tests whether 1D sequence distance $\lvert i-j \rvert$ harms tabular generation quality. |
| **Ablation 2: Group-Aware Embeddings** | 40 | $\mathbf{w}_i x_i + \mathbf{u}_i^{\text{feat}} + \mathbf{g}_{\lfloor i/4 \rfloor} + \mathbf{m}_{\text{cont}}$ | $\mathbf{E}_j[c_j] + \mathbf{u}_{32+j}^{\text{feat}} + \mathbf{g}_j + \mathbf{m}_{\text{cat}}$ | Quantifies the performance gain if the model is artificially given true synthetic group IDs. |
| **Ablation 3: Group-Fused Tokenization** | 8 | Linear projection $\mathbb{R}^4 \to \mathbb{R}^D$ | Added to continuous group embedding | Forces continuous block $Z_g$ and discrete $C_g$ into a single fused token prior to self-attention. |

---

### E. Baseline Algorithmic Samplers for Comparison
1. **Parallel Factorized Sampler (Standard Diffusion):**
   Predicts $\hat{X}_0$ and $\hat{C}_0$ in parallel at each step, sampling continuous and discrete reverse updates independently:
   $$q(X_s \mid X_t, \hat{X}_0) \cdot q(C_s \mid C_t, \hat{C}_0)$$
2. **Sequential Conditional Cascade Sampler ($p(C) \to p(X \mid C)$):**
   Inspired by Oracle C from Dataset A:
   - Denoise categorical tokens $C$ across diffusion steps first (or unmask early).
   - Feed realized discrete categories $\hat{C}_0$ as hard conditioning tokens into the continuous denoiser to guide continuous particle trajectories.
3. **Continuous Latent Baseline (All-Continuous Embedding):**
   Embeds discrete categories into continuous latent simplexes with Gaussian diffusion, comparing discrete absorbing diffusion against continuous relaxation.

---

## 5. Evaluation Metrics & Diagnostic Protocols

In high-dimensional tabular data, simple 2D quadrant scatter plots are insufficient. Evaluation requires a rigorous multi-tier diagnostic protocol implemented across marginal, joint cross-modality, information-theoretic, and downstream utility dimensions:

### 1. Marginal & Continuous Manifold Fidelity Metrics

#### A. Continuous Mean Coordinate-wise Wasserstein-1 Distance ($\overline{\mathcal{W}}_{1, \text{coord}}$)
Evaluates the marginal distribution shape and scale across all 32 continuous dimensions against the immutable reference test set:
$$\overline{\mathcal{W}}_{1, \text{coord}} = \frac{1}{32} \sum_{d=1}^{32} \int_{-\infty}^\infty \left| F_{\text{gen}, d}(x) - F_{\text{ref}, d}(x) \right| dx$$
where $F_{\text{gen}, d}$ and $F_{\text{ref}, d}$ are 1D empirical cumulative distribution functions (CDFs) for dimension $d \in \{1, \dots, 32\}$.
- **Role:** Measures whether continuous marginals match ground truth along independent coordinate axes.
- **Bounding Target:** Near empirical two-sample Monte Carlo standard error ($\le 0.05$).

#### B. Continuous 32D Sliced Wasserstein-1 Distance ($\mathcal{W}_{1, \text{sliced}}$)
As established during the Dataset A peer review, coordinate-wise 1D marginals can be identical between two distributions even when spatial orientation, cross-coordinate correlations, or multi-dimensional manifold geometries differ fundamentally. Sliced Wasserstein evaluates the expectation of 1D Wasserstein distances projected across $P=100$ random uniformly distributed unit directions on the unit hypersphere $\mathbb{S}^{31}$:
$$\mathcal{W}_{1, \text{sliced}}(P_X, Q_X) = \frac{1}{P} \sum_{p=1}^P \mathcal{W}_1\left(\theta_p^T X_{\text{gen}},\, \theta_p^T X_{\text{ref}}\right), \quad \theta_p \sim \text{Uniform}(\mathbb{S}^{31})$$
- **Role:** Directly assesses full 32-dimensional spatial joint geometry beyond independent coordinate axes.
- **Bounding Target:** Tracks empirical two-sample reference baseline ($\le 0.08$).

#### C. Exact Continuous Log-Likelihood Diagnostic via Invertible Latent Pullback
Because $F_\beta$ is an invertible affine coupling map, any generated continuous observation $X_{\text{gen}} \in \mathbb{R}^{32}$ can be pulled back to the latent space via $Z = F_\beta^{-1}(X_{\text{gen}})$. By the change-of-variables theorem, the exact clean continuous log-density is tractable:
$$\log p_X(X) = \log p_Z(F_\beta^{-1}(X)) + \log \left| \det J_{F_\beta^{-1}}(X) \right| = \log p_Z(F_\beta^{-1}(X)) - \beta \sum_{l=1}^4 \sum_{i=1}^{16} s_l(\mathbf{u}_l)_i$$
where $\mathbf{u}_l$ represents the passive half-vector at coupling layer $l$, and $p_Z(Z) = \prod_{g=1}^8 \left( \frac{1}{4} \sum_{k=0}^3 \mathcal{N}(Z_g; \mu_{g,k}, \Sigma_{g,k}) \right)$ is the exact 8-group Gaussian mixture prior.
- **Role:** Provides an analytical clean continuous likelihood diagnostic, directly verifying whether generated continuous particles lie on the true nonlinear manifold support.
- **Diagnostic Behavior:** Mode collapse or off-manifold generation yields sharp negative log-likelihood penalties ($\mathbb{E}[-\log p_X(X_{\text{gen}})] \gg \mathbb{E}[-\log p_X(X_{\text{ref}})]$).

> End of part 1 of 2. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_SPEC-part-2-of-2.md
