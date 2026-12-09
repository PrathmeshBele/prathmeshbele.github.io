> Plain text version of "Dataset B Final Milestone Report: Nonlinear Mixed Tabular Diffusion", part 4 of 4. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20-part-3-of-4.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_B_MILESTONE_REPORT_TECHNICAL_2026-11-20.html)

### 13.2 What this means

- **The sampler mathematics is not the bottleneck; the learned denoiser and its objective are.** With an exact denoiser, the unchanged sampler and noise code reproduce the target exactly (posterior-sampling VR 1.00). Every remaining deficit in B is either the deterministic choice of a mean-predicting kernel (W4) or a property of what the network learns (W5–W7).
- **Getting categories right is easy; getting continuous dispersion right is hard, and the two compete.** Agreement near reference coexists with about half the target conditional variance. Improving one modality has so far moved the other in the wrong direction (W3, W6).
- **Sampling order matters only when it is supported.** Discrete-first is best in B when it is trained for, but no ordering is uniformly best across cells and metrics.

### 13.3 Candidate thesis problems

These are ranked by how directly the evidence supports them. Each is a research question, not a claimed contribution. A literature review is needed before claiming novelty, especially for P1 and P2, since learned reverse variances and loss weighting have been studied for single-modality diffusion.

1. **P1: Calibrated dispersion in hybrid diffusion (W4 + W5 + W6).** Why does a jointly trained continuous–discrete denoiser under-disperse its continuous output, and why does more sampling make it worse? How should the modality losses be balanced, or the reverse kernel be given a posterior-covariance correction, so that both modalities are calibrated together? *Why it is strong:* the problem is measured precisely, it has an exact oracle at β0 that bounds the achievable result (VR 0.94 at N=64), and it is robust across three controlled variations. *Next experiments:* a loss-weight sweep in standardized units; a learned or analytic reverse-variance head; per-step VR traces against the oracle to locate where the contraction happens.
2. **P2: Support without fidelity cost (W2 + W3).** How can one network support all the conditionals an ordered or flexible sampler needs, without degrading the joint marginal? Candidates are time-mixture design, modality-specific capacity, and separate heads for different conditioning regimes. Dataset D's alternating structure would stress this most.
3. **P3: Joint structure under strong nonlinearity (W7).** What drives the near-total loss of whole-vector structure at β1? Dataset C (a geometry–topology coupling with hard constraints) is the natural testbed. An exact or tractable oracle should be built there before modelling.
4. **P4 (methodological): Oracle-anchored evaluation of hybrid generators (W8).** This includes two-sided agreement, whole-vector metrics, conditional-variance ratios and finite-sample floors. It is a likely chapter or benchmark contribution rather than a stand-alone thesis.

### 13.4 Implications for Datasets C and D

- **Test P1 first.** Measure VR or an equivalent conditional-dispersion metric (for example, bond-length spread given topology in C) from the first run, against an exact or tractable oracle.
- **Standardize anyway, and record the effective modality loss weights.** Standardization is good hygiene, but it is not the fix for W5. Treat the weights as a declared, swept hyperparameter, not a fixed 1:1.
- **Declare training support for every sampler before training.** Change one protocol variable at a time (W2/W3).
- **Use joint metrics in addition to per-column ones.** In C these are the whole-graph topology match and constraint satisfaction given topology; in D, the decision–trajectory consistency across horizons.
- Dataset C spec §7.8/§7.9 predate the oracle and whole-vector results and should be revised accordingly before implementation.

> End of the document.
