> Plain text version of "Dataset E Oracle-Phase Report: Action Plans with Amounts and Anticipatory Motion", part 2 of 2. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT_pre-uniform_20261201-part-1-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_ORACLE_REPORT_pre-uniform_20261201.html)

## 7. Limits and open items

- **Sampler configuration (added 2026-11-29, `EXP-20261129-E-DDIM`).** Every sampler result here uses stochastic DDPM steps on a uniform time grid. That is the worst case of the configurations later checked in closed form (exact Gaussian mean, plan resolved): it keeps 0.17–0.18 of the motion noise at N = 16.
  - On a grid dense near t = 0, a second-order deterministic sampler (Heun) keeps 0.94–0.99 at 31 network calls.
  - At about 16 calls no tested configuration keeps more than about two thirds, and stochastic DDPM at most 0.48.
  - So the missing-motion-noise finding is specific to the low-NFE regime and to this sampler configuration. It does not hold for well-configured deterministic samplers at about 30 calls in that idealised case.
- **Oracle-exact, not learned.** Every result is for exact oracles. Whether a trained network shows them is stage 3's question.
- **One family of tasks.** Positions integrate steps, choices are probit in a few features, and there are four lean settings with H = 4. The size of the over-dispersion depends on the integrator.
- **The block_dec closed-form gap is resolved** (`EXP-20261128-E-UNTILTED`): it came from the closed form's target, not the sampler.
- **Pre-registration flaws on record:**
  - P-E5a's typ null was misscaled away from the law's value;
  - P-E1's two-mode surrogate scored the wrong quantity;
  - P-E7's per-plan algebra assumed a resolved plan.
- **Not done:** J-weak, J-strong, J-sharp, J-soft and the long horizon (data exist for the first four); the causal pyramid and partial cascade samplers; B2c-f.

## 8. The learned phase (stage 3): done

The learned phase was trained and evaluated on 2026-11-28/29. Its story, results and limits are in [`DATASET_E_LEARNED_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md), and its log entries are `EXP-20261129-E-LEARNED` and `EXP-20261129-E-FOLLOWUP`.
- **In short:** all four pre-registered hypotheses fail as written.
  - The trained mean model reproduces B0's missing motion noise wherever it is accurate. With 1–2 calls per block, its own error takes over.
  - The order × anticipation contrast appears, but at 39–77% of B0's size at N = 2.
  - A direct test finds no leak at λ = 0.
  - The coordinate-space variance fixes over-disperse motion 9–327×.
- **The design limit stated here held:** no arm learned the correct covariance, so the bridging of exact B1 was not testable with a network.

> End of the document.
