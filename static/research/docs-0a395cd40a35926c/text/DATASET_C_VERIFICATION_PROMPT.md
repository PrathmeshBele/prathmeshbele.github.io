> Plain text version of "Prompt: independent verification of the Dataset C work", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_VERIFICATION_PROMPT.html)

# Prompt: independent verification of the Dataset C work

You are an independent reviewer. Check whether the Dataset C milestone report is supported by the code that produced it and by the stored result files. Nobody expects you to agree with the report. A finding that the report is wrong, overstated, or rests on a bug is the most useful thing you can produce.

## Ground rules

- **Do not execute anything.** No Python, no shell commands that compute, no tests, no notebooks, no re-running of scripts. You may only read files: open them, search them, list directories.
- **Work from three sources only:** the code, the result files, and the written documents. Do not rely on outside knowledge of what "should" happen, except standard statistics and diffusion-model theory, which you may use to judge whether a method is sound.
- **Every claim you make must cite its evidence** as `path:line`, or `path` plus the JSON key or JSONL record that holds the number.
- **Separate what you checked from what you inferred.** If a number cannot be confirmed from a stored file without computing it, say "not verifiable without execution". Do not guess.
- **Simple arithmetic you may do by hand,** for example a difference, a ratio, or the mean of three numbers copied from a file. Show the numbers you used.

## Repository

Root: `ToyExpt/hybrid_diffusion_research/`. All paths below are relative to it.

**Documents (what is claimed):**
- `docs/DATASET_C_MILESTONE_REPORT.md`: the report under review.
- `docs/DATASET_C_SPEC.md`: the binding specification. §8 (with the §8.8 amendment) defines experiments E0–E5, decisions D1–D9, pre-registered verdict rules, and metrics.
- `RESEARCH_LOG.md`: the Dataset C entries (search for `-C-`) hold pre-registered predictions, plans, audits and corrections, with dates.
- `docs/DATASET_B_MILESTONE_REPORT.md` §13: defines the weak links W1–W8 and problems P1–P4 that the C report refers to.

**Code (how it was produced):**
- Data: `datasets/dataset_c.py`, `datasets/dataset_c_fixed_topology.py`, `scripts/generate_dataset_c_pools.py`, `scripts/generate_dataset_c_splits.py`, `scripts/audit_dataset_c_generator.py`.
- Model and training: `models/graph_transformer.py`, `models/ema.py`, `scripts/train_dataset_c.py`.
- Samplers and oracles: `samplers/graph_samplers.py` (parallel, C-first and X-first cascades, micro-cascade, interleaved), `samplers/graph_bank_oracle.py` (mean and sampling bank oracles).
- Metrics: `evaluation/graph_metrics.py` (validity, chord collapse, struct / topology / contingency TV, CDR, W1 metrics, finite-sample floors), `evaluation/graph_task3.py` (Task 3, p(C | X)).
- Evaluation and summaries: `scripts/run_dataset_c_oracle_sweep.py`, `scripts/eval_dataset_c_learned.py` (including the `summarize` subcommand and the E5 trigger test), `scripts/analyze_dataset_c_followups.py`.
- Cluster wrappers (only to see which settings were run): `scripts/submit_c_*.sh`.
- Tests: `tests/` (read them to judge what is and is not covered; do not run them).

**Results (what was measured):**
- `outputs/dataset_c/e0/`: oracle sweeps (`sweep_*`, `task2_*` JSONL), gate `gate_G0.json`, floors `floors_n5000.json`, ESS `ess_bank*.json`.
- `outputs/dataset_c/eval/<run>/`: per-run learned results (`task1_{raw,ema}.jsonl`, `task2_*.jsonl`, `task3_*.jsonl`) and `samples/`.
- `outputs/dataset_c/eval/summary_*.json` and `summary_*.txt`: aggregated tables. The three-seed summaries are `summary_e1.json`, `summary_e2_lam{0.1,0.3,3}_3seeds.json` and `summary_e4_rho0.5_3seeds.json`.
- `outputs/dataset_c/train/<run>/`: `run_config.json`, training summaries and logs.

## What to check

Work through these in order. For each, give a verdict: **confirmed**, **wrong** (with the correct value or reasoning), **overstated**, **unsupported**, or **not verifiable without execution**.

### 1. Code correctness against the specification

1. **Data generator.** Does `datasets/dataset_c.py` implement the spec's constraints (bond length $\ell_0 = 1 \pm \varepsilon_{\text{tol}}$, clearance $d_{\min}$, the $\rho$ mixture of coupled and decoupled rows)? Is the $\rho < 1$ marginal correct, so that the decoupled half really has independent geometry? Does the relaxation explain the "bond-length fingerprint" that the report relies on (most bonds within 0.005 of ideal length)?
2. **Validity and the constraints.** Is `whole_graph_validity` in `evaluation/graph_metrics.py` the same rule as the generator's? Is the edge indexing (`EDGE_PAIRS`, `topology_codes`) consistent across data, metrics, samplers and Task 3?
3. **Forward process and training mixture.** Does `scripts/train_dataset_c.py` draw $(t_X, t_C)$ from the time mixture in the spec (diagonal, interior, boundaries, including the 15% clean-geometry draws the report mentions)? Is $\lambda_{\text{edge}}$ applied where the report says?
4. **Samplers.** For each sampler in `samplers/graph_samplers.py`, does it do what the report says (order of updates, evaluations per step for the NFE accounting: 1 for parallel, 2 for the others)? Could any sampler be evaluated off its training support in a way the report does not admit?
5. **Oracles.** In `samplers/graph_bank_oracle.py`, is the mean oracle the exact posterior mean over the bank, and the sampling oracle an exact posterior draw over the bank? Are they computed with the same noise schedule as the learned model? Does the report's caveat (the oracle snaps to bank items at low noise) follow from the code?
6. **Metrics and floors.** Are CDR, struct TV, contingency TV and chord collapse computed as the report defines them? Are the finite-sample floors (q95 over repeated reference subsamples) built at the same $n$ as the cells they are compared with? Is the E5 test (a one-sided exact conditional binomial test on pooled counts) implemented correctly?
7. **Task 3.** Is the distribution-level argument in `evaluation/graph_task3.py` sound: if $C \sim p(C \mid X)$ at reference $X$, then $(C, X)$ has the reference joint law? Are "phantom bonds" and "off-support" defined so that their target is exactly zero at $\rho = 1$, and not at $\rho < 1$?
8. **Raw versus EMA.** Are both weight sets scored, with raw primary, as spec §8.8 requires? Is the EMA warm-up implemented in `models/ema.py`?

### 2. Numbers in the report against the result files

Check at least these, by finding the value in a stored file:
- §5 (oracle-only): mean-oracle validity at N = 1, 2, 4 and 16; the matched-NFE table in §5.3, including the N = 128 rows.
- §6.1: the claim that learned CDR matches the mean oracle in 18 of 20 large-budget cells (see `readings` in `summary_e1.json`).
- §6.2: the N = 64 table (validity, struct TV, angle W1, CDR for all five samplers), and the top6 validity values.
- §6.3: the Task 3 table at ρ = 1, and the ρ = 0.5 table by N (`task3.learned.raw["reference|0.0|<N>"]` in `summary_e4_rho0.5_3seeds.json`).
- §6.4 and §7: the E5 event counts and p-values (`task1.readings.e5`, `task2.readings.e5`).
- §7: every cell of the E2 table at λ = 0.1, 0.3, 1 and 3.
- §9: the E4 tables at ρ = 0.5 and ρ = 0, and the Task-2 ρ = 0.5 table.
- Appendix A: the counts of models, cells and tests.

Some numbers in the report come from analyses that were run but not saved, for example the share of bonds within 0.005 of ideal length and the top6 split by hub mode. For those, check that the code in `scripts/analyze_dataset_c_followups.py` and `evaluation/graph_task3.py` computes the stated quantity, and mark the value itself as "not verifiable without execution".

### 3. Conclusions against the evidence

For each of the following, judge whether the evidence supports the claim at the strength it is stated, and whether a simpler explanation fits equally well:
1. **W4 is supported:** the posterior-mean reverse step collapses multimodal geometry even with an exact denoiser, and its cost grows as ρ falls.
2. **W5 is absent:** the learned model does not under-disperse beyond the mean oracle (raw weights). Is the bank oracle a fair stand-in for an exact mean denoiser here?
3. **The learned weak link is fine-scale geometric precision, not the edge readout.** Weigh the Task 3 readout result, the jitter probe, the readout on oracle X-first geometry, and the E2 dose–response between λ_edge and bond precision. Is "precision" the cause, or could it be a correlate of something else (for example the last reverse steps, the noise schedule near t = 0, or the bank's advantage at low noise)?
4. **H1 is budget-dependent:** parallel sampling wins at matched NFE up to 32, and the C-first cascade wins on topology at 128. Is NFE counted correctly for each sampler?
5. **W6 is "inconclusive, leaning contradicted".** Apply the pre-registered rule in the spec and the log exactly. Is that the right verdict, or should it be "contradicted"?
6. **W3 not confirmed and W2 confirmed (E3).** Note that E3 has only one training seed.
7. **E4: at ρ = 0.5 the failure is learned, and at N = 64 it is in the generated geometry, not in p(C | X).** Does the Task 3 convergence with N support this?
8. **E5 was correctly not run.** The test's form was fixed after one seed's data had been seen. Does that change the conclusion? Are the λ = 3 counts handled consistently with the rule?

Also check the report's own corrections (the ρ = 0.5 Task 3 correction in §6.3, the CDR shrinkage in §7, and the audit corrections listed in Appendix A) against the log.

### 4. Process and reporting

- Were the pre-registered predictions in `RESEARCH_LOG.md` written before the results, judging by entry order and dates? Do the report's verdicts match the pre-registered rules, or were rules changed after seeing data without saying so?
- Are evaluation seeds, training seeds and floors used consistently? Is any comparison made at mismatched n, ρ, N or weights (raw vs EMA)?
- Are the limitations in §13 complete? List any important ones that are missing.

## Output

Write a report with these sections:

1. **Verdict in brief:** three to six sentences. Is the report's main story supported?
2. **Findings table:** one row per issue, ranked from most to least serious. Columns: severity (critical / major / minor), report section, claim, what the evidence shows (with `path:line` or file key), and your verdict.
3. **Confirmed claims:** a short list of the main claims you confirmed, each with its evidence.
4. **Not verifiable without execution:** what would need running, and why.
5. **Recommended fixes:** concrete edits to the report or the code, in priority order.

Severity guide:
- **critical:** a bug or error that would change a main conclusion;
- **major:** a number or verdict that is wrong or overstated, or a missing control that weakens a conclusion;
- **minor:** wording, a small numeric slip, or a missing caveat.

Be specific and terse. Do not restate the report. If you find nothing wrong in a section, say so in one line.

> End of the document.
