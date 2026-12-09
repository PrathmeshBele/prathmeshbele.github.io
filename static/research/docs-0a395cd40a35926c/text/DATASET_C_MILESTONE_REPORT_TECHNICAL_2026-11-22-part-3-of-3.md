> Plain text version of "Dataset C: Graph Topology and Continuous Geometry", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_C_MILESTONE_REPORT_TECHNICAL_2026-11-22.html)

## Appendix A. Coverage, evidence and review

| Experiment | Runs | What was evaluated |
|:--|:--|:--|
| E0 | oracles, GPU profile, 30k-step pilot | G0 at every ρ; mean-oracle sweeps on Tasks 1 and 2; bank doubling; N = 128 |
| E1 | e1_seed42 / 43 / 44 | Tasks 1–3, raw + EMA; parallel N = 128; readout and precision checks; saved Task-2 samples |
| E2 | λ_edge 0.1 / 0.3 / 3, seeds 42–44 (+ E1) | Tasks 1–3, raw + EMA; saved Task-2 samples |
| E3 | e3_diagonal_seed42 / 43 / 44 (+ E1) | Tasks 1–2, raw + EMA |
| E4 | ρ = 0.5 seeds 42–44; ρ = 0 seed 42 | Tasks 1–2 (Task 3 and tuned readout at ρ = 0.5); same-ρ oracles and floors |
| E5 | — | trigger not met (post-hoc test form) |

**Volume.** 19 trained models (100k steps each) and 7,980 learned-model cells (Task 1 and Task 2, raw and EMA). 989 oracle cells, plus 4 bank-doubling cells.

**Review process.** The programme and this report were checked several times:
- an audit after E0;
- an audit against the specification and result files;
- an independent read-only verification of the report against code and results (DATASET_C_INDEPENDENT_REVIEW.md);
- two external scientific reads.

No check found a code error that changes a verdict. Each led to corrections and further analyses, which are included above. The full history of corrections, pre-registrations and decisions is in the research log, under the Dataset C entries. Code checks include a behaviour fingerprint that is bit-identical across a refactor, bitwise-exact training resume, and the full test suite (198 tests).

**Figures** (`figures/`; each sampled figure has a matching `.npz`):

| Figure | Content |
|:--|:--|
| fig37, fig37g | Forward corruption as used in training, along the paths the samplers reverse |
| fig32 / fig32g (per sampler) | Reverse trajectories from one prior draw for the sampling oracle, mean oracle and learned model |
| fig33 / fig33g (per sampler) | Final samples at N = 1, 2, 4, 16 and 64 |
| fig34, fig35, fig36 | Task-1, Task-2 and E2/E3 metrics against N, with floor bands |

**Records.** Results are in `outputs/dataset_c/eval/summary_*.json` (tables in `summary_*.txt`), oracle sweeps in `outputs/dataset_c/e0/`, and the follow-up analyses in `outputs/dataset_c/eval/` (`precision_c5_n64.json`, `top6_modes.json`, `causes_*.json`, per-run `precision_checks_raw.jsonl` and `task*_rtx*_raw.jsonl`).

---

## Appendix B. Reproduction and compute

Run from the repository root. Cluster jobs are submitted from the login node; push and pull with `scripts/soc_push_dataset_c.sh` and `scripts/soc_pull_dataset_c.sh`.

```bash
python -m pytest -q tests/                                   # tests

# Oracles, training and evaluation (cluster)
sbatch scripts/submit_c_e0.sh                                 # E0 oracles and gate
scripts/submit_c_e1_e4.sh                                     # E1-E4 training runs
scripts/submit_c_followup.sh                                  # replication runs
scripts/submit_any_gpu.sh --opt --cpus-per-task=16 --opt --mem=96G \
  scripts/submit_c_eval.sh pack <run> [<run> ...]            # full evaluation
scripts/submit_any_gpu.sh --opt --cpus-per-task=24 --opt --mem=128G \
  scripts/submit_c_eval.sh followup <run> [<run> ...]        # Task 3, N = 128, saved samples
scripts/submit_c_checks.sh                                    # precision check + tuned readout

# Summaries and analyses (local)
python -m scripts.eval_dataset_c_learned summarize --label e1 --runs e1_seed42 e1_seed43 e1_seed44
python -m scripts.analyze_dataset_c_followups {nfe,ess,precision,top6,causes,readout} ...
python -m scripts.c_precision_checks summary --runs e1_seed42 e1_seed43 e1_seed44
python -m visualization.plot_dataset_c_reverse
```

**Compute** (from job logs):

| Item | Cost |
|:--|:--|
| Training, per run | 22–28 min on one A100 (100k steps at 12.6–16.4 ms/step) |
| Training, all 19 runs | about 8 GPU-hours |
| Full evaluation | about 29 min per run; 37 min for 4 runs packed on one GPU |
| Follow-up checks | about 35 GPU-minutes in total (two jobs) |

**Main code:**
- model: `models/graph_transformer.py`;
- training: `scripts/train_dataset_c.py`;
- samplers and oracles: `samplers/graph_samplers.py`, `samplers/graph_bank_oracle.py`;
- metrics: `evaluation/graph_metrics.py`, `evaluation/graph_task3.py`;
- evaluation: `scripts/eval_dataset_c_learned.py`, `scripts/analyze_dataset_c_followups.py`, `scripts/c_precision_checks.py`;
- figures: `visualization/plot_dataset_c_reverse.py`.

> End of the document.
