> Plain text version of "Dataset E: Action Plans with Amounts and Anticipatory Motion", part 5 of 5. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-4-of-5.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_MILESTONE_REPORT.html)

## Appendix B. Code map

| Piece | File |
| :--- | :--- |
| configuration and calibration | `configs/dataset_e_config.py`, `scripts/calibrate_dataset_e.py` |
| generator, choice factors, innovations, densities | `datasets/dataset_e.py` |
| splits and audit | `scripts/generate_dataset_e_splits.py`, `scripts/audit_dataset_e.py` |
| exact oracles (all rungs), layout, standardiser | `samplers/oracle_samplers_e.py` |
| samplers | `samplers/sequence_samplers_e.py` |
| metrics, floors, gate | `evaluation/sequence_metrics_e.py` |
| closed-form analyses (B0/B1 algebra, shapes, DDIM/Heun) | `evaluation/closed_form_e.py`, `evaluation/anticipation_e.py` |
| oracle grid and stage 1 | `scripts/run_dataset_e_oracle.py`, `scripts/run_dataset_e_step4b.py` |
| network, patterns, loss, training | `models/sequence_transformer_e.py`, `processes/token_patterns_e.py`, `losses/sequence_loss_e.py`, `scripts/train_dataset_e.py` |
| learned arms and evaluation | `samplers/learned_denoiser_e.py`, `scripts/eval_dataset_e_learned.py` |
| follow-ups | `scripts/run_dataset_e_followups.py`, `scripts/run_dataset_e_percall.py` |
| verdicts (torch-free) | `scripts/dataset_e_oracle_verdicts.py`, `scripts/dataset_e_step4b_verdicts.py`, `scripts/dataset_e_learned_verdicts.py` |
| trajectories for §7 | `scripts/run_dataset_e_trajectories.py`, `visualization/plot_dataset_e_trajectories.py`; there and back and round trips: `scripts/run_dataset_e_roundtrip.py`, `visualization/plot_dataset_e_roundtrip.py` (92–93) |
| masking against uniform (§9) | oracle grid `scripts/run_dataset_e_uniform.py`; row bootstrap `scripts/boot_dataset_e_cells.py`; comparison rule `scripts/dataset_e_kernel_compare.py`; verdicts `scripts/dataset_e_uniform_full_verdicts.py`; jobs `scripts/submit_e_uniform_all.sh`; confirmation run `scripts/run_dataset_e_uniform_confirm.py`, `scripts/dataset_e_uniform_confirm_verdicts.py` |
| figures | `visualization/plot_dataset_e.py` (50–57), `plot_dataset_e_results.py` (60–67), `plot_dataset_e_step4b.py` (68–70), `plot_dataset_e_story.py` (71–78), `plot_dataset_e_trajectories.py` (79–82), `plot_dataset_e_kernels.py` (83–91, 94), `plot_dataset_e_roundtrip.py` (92–93) |

## Appendix C. Figures

| Figure in this report | File | What it shows |
| :--- | :--- | :--- |
| E1 | `fig50_episode_J-core_PUSH-PULL-GRASP-PLACE.png` | one episode |
| E2 | `fig53_readout.png` | prepared arm by next action (law rows) |
| E3 | `fig52_actions.png` | action and plan shares per setting |
| E4 | `fig71_forward_noising.png` | forward noising of one row |
| E5 | `fig72_noise_schedules.png` | what each sampler shows the denoiser |
| E6 | `fig74_motion_noise.png` | motion noise against calls, oracle and network |
| E7 | `fig73_row_density.png` | whole-row log-density, oracle and network |
| E8 | `fig77_plan_collapse.png` | plan collapse in block_seg N = 1 |
| E9 | `fig78_training.png` | training curves |
| E10 | `fig75_order_contrast.png` | order × anticipation contrast D(N) |
| E11 | `fig76_percall.png` | one call's error against the exact mean |
| E12 | `fig92_there_and_back.png` | noising and denoising on one axis: object jitter and action shares |
| E13 | `fig93_round_trip.png` | round trips: real rows noised to t0 and brought back |
| E14 | `fig79_denoising_J-core.png` (and `_J-no-anticipation`) | one row denoised through plan_seq N = 20 |
| E15 | `fig80_block_seg_J-core.png` (and `_J-no-anticipation`) | one row through block_seg N = 1 |
| E16 | `fig81_readout.png` | prepared arm before each decision, per arm |
| E17 | `fig82_step_draws.png` | recovered step draws per arm |
| E18 | `fig89_kernel_forward.png` | adding noise to the actions under both kinds of noise |
| E19 | `fig83_kernel_summary.png` | how often masking and uniform noise agree |
| E20 | `fig84_kernel_joint.png` | the joint sampler's trade-off between the two kinds of noise |
| E21 | `fig85_kernel_plan_first.png` | plan_first under both kinds of noise |
| E22 | `fig88_kernel_side_by_side.png` | both kinds of noise side by side, per sampler (J-core) |
| E23 | `fig86_kernel_scatter.png` | uniform network against masking network, cell by cell |
| E24 | `fig87_kernel_training.png` | training under both kinds of noise |
| E25 | `fig90_kernel_actions.png` | the actions the denoiser sees, call by call, masking against uniform |
| E26 | `fig91_kernel_denoising.png` | the motion estimate, call by call, masking against uniform |
| E27 | `fig94_kernel_confirm.png` | the plan_first confirmation run, per setting |

Further figures in the companion reports: `fig51` (galleries), `fig54`–`fig57` (amounts, calibration, paths, time courses), `fig60`–`fig67` (oracle phase and closed forms), `fig68`–`fig70` (stage 1). All are in `figures/dataset_e/`, each with an `.npz` of its plotted numbers.

## Appendix D. Main log entries

| Entry | What |
| :--- | :--- |
| `REV-20261123-E-SPEC`, `DOC-20261123-E-SPEC-V2` | spec review and v2 (laws F and J) |
| `AUDIT-20261124-E-DATA` | data stage and audit |
| `EXP-20261125-E-2B-GATE`, `EXP-20261126-E-2C`, `EXP-20261126-E-2D` | gates, plan_seq/B2c, closed form |
| `PLAN-20261126-E-ORACLE`, `EXP-20261126-E-ORACLE` | oracle-phase predictions and verdicts |
| `EXP-20261127-E-STEP4A`, `-R2`, `EXP-20261128-E-STEP4B-PRE` | covariance shapes in closed form |
| `DEC-20261128-E-SCOPE` | scope: diagnosis, no covariance-head method |
| `PLAN-20261128-E-STEP4B`, `EXP-20261128-E-STEP4B` | stage 1 (exact B1 and variance fixes) |
| `PLAN-20261128-E-LEARNED`, `AMEND-20261128-E-LEARNED-EVAL` | learned-phase plan and binding amendment |
| `EXP-20261129-E-LEARNED` | learned-phase verdicts |
| `EXP-20261129-E-FOLLOWUP`, `EXP-20261129-E-PERCALL` | follow-ups and per-call test |
| `EXP-20261129-E-DDIM` | sampler-configuration check |
| `PLAN-20261130-E-UNIFORM`, `EXP-20261130-E-UNIFORM` | first 16-cell oracle test of uniform noise |
| `PLAN-20261130-E-UNIFORM-FULL`, `IMPL-20261130-E-UNIFORM-FULL` | the full repeat with uniform noise: predictions and code |
| `AMEND-20261201-E-UNIFORM-NA`, `EXP-20261201-E-UNIFORM-FULL-ORACLE`, `EXP-20261201-E-UNIFORM-FULL` | its amendment, oracle verdicts and final verdicts |
| `DOC-20261201-E-UNIFORM-REPORTS`, `DOC-20261201-E-UNIFORM-TRAJ`, `DOC-20261202-E-ROUNDTRIP` | figures and report updates (§7.1–7.2, §9) |
| `PLAN-20261201-E-UNIFORM-CONFIRM` (+ `-R1`, `-R2`), `EXP-20261202-E-UNIFORM-CONFIRM` | the plan_first confirmation run (§9.9) |

> End of the document.
