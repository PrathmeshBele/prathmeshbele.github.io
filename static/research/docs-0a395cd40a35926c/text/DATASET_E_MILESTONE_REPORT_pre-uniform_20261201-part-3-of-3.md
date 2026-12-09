> Plain text version of "Dataset E: Action Plans with Amounts and Anticipatory Motion", part 3 of 3. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT_pre-uniform_20261201-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_MILESTONE_REPORT_pre-uniform_20261201.html)

## 7. Denoising, step by step

The sections above score finished rows. This section opens the sampler and looks at what happens in between. A small illustration job (`scripts/run_dataset_e_trajectories.py`, job 1230170, 14 CPU tasks, all tests passed) ran J-core and J-no-anticipation through six cells: plan_seq N = 20 and 4, block_seg N = 1 and 8, block_dec N = 2, joint N = 8. It used the oracle rungs B0, B1, B2c and B3 and the seed-0 network's mean (EMA) and diag arms. Every arm in a cell starts from the **same initial noise**. For 4 rows the job records each call's noisy input, clean estimate and actions (`TracingSampler`); for 300 rows it keeps the finished rows with their recovered step draws and prepared-arm readouts. It has no hypothesis and cannot change any result above. Its motion-noise values reproduce the oracle grid: B0 at plan_seq N = 4 keeps 0.051 (grid 0.051), and B1, B2c and B3 sit at 0.99–1.01 in every cell but one: B1 in J-core block_seg N = 1 gives 1.22, the bridging of §5.3.

![Denoising one row, plan_seq N = 20](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig79_denoising_J-core.png)

**Figure E12. One J-core row through plan_seq N = 20.** Each panel row is an arm; the columns are the call's clean estimate at t = 1, 0.75, 0.5 and 0.25, and the finished row. Light dots are the noisy input, the blue line the gripper path of the estimate, the dashed line the object. The plan is drawn in the first four calls. B0, B1 and both network arms draw the same plan from the same noise (PUSH > REACH > PUSH > PUSH); B3 draws its plan from the exact posterior's own random stream and gets a different one.
- **B3** (top) shows a complete, realistic episode already at t = 1, because each call draws a full exact sample; later calls only refine it.
- **B0 and the network mean** are almost indistinguishable: straight, smooth segments from the first call to the last. This is the missing motion noise of §5.1 and §6.3 seen directly.
- **B1** follows the same plan with small wiggles: the motion noise is put back.
- **diag** (bottom) is a tangle at t = 1 and still visibly jittery at the end: independent per-coordinate noise.

![Denoising one row, block_seg N = 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig80_block_seg_J-core.png)

**Figure E13. One J-core row through block_seg N = 1:** the clean estimate after each block call (each block is finished in that one call). The actions above each panel are those drawn so far. Look at the transition at the end of each block: it must prepare for an action that is not drawn yet. B0 and the network mean draw the same row and the same plan (PUSH > REACH > REACH > ...), the plan B0 collapses onto in Figure E8. B1 and B3 draw a GRASP > PLACE plan with law-like motion in this row; the 300-row readout below shows where B1 goes wrong.

![Prepared arm before each decision](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig81_readout.png)

**Figure E14. Where the arm is before decisions 2–4, coloured by the action that follows** (300 rows per panel; top J-core, bottom J-no-anticipation). This is the clearest picture of the order × anticipation error:
- **Law rows** (left): one tight cluster per next action in J-core; one neutral cluster (plus the closed grip before PLACE) without anticipation.
- **B0, block_seg N = 1:** every row is at **one point**. The transition is finished in one mean step before the next action exists, so all rows prepare for the same thing: the collapse of §5.3.
- **B1, block_seg N = 1:** the clusters are smeared and bridged. The one Gaussian puts rows between pre-poses, which is why 52–70% of its rows were impossible.
- **B3, block_seg N = 1:** the law's clusters. The order is not the problem for an exact sampler; it is the problem for a mean or Gaussian step.
- **Network mean, block_seg N = 1:** collapsed to one point, like B0.
- **Network mean, block_dec N = 2:** each transition follows its action, so the clusters come back, but they are tighter than the law's: the missing motion noise again.
- **J-no-anticipation** (bottom): there is nothing to anticipate, so B1 and B3 match the law; B0 and the network still shrink the cloud to a point, the missing noise without the order error.

![Recovered step draws](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig82_step_draws.png)

**Figure E15. The hidden random draws behind each row's motion, J-core plan_seq N = 4.** Left: histograms of the recovered step draws (log scale); right: their root mean square (law = 1). Law rows, B1 and B3 lie on the same standard-normal curve (rms 1.00). B0 is a narrow spike (rms 0.23, that is 0.051 of the variance), and the network mean is a little wider (rms 0.37). The diag arm is flat and wide (rms 7.8, many draws beyond ±5). This is the motion-noise metric of §4, drawn as a picture.

## 8. How general is the main failure? The sampler-configuration check

E's samplers all use stochastic DDPM steps on an evenly spaced grid. A closed-form check (`EXP-20261129-E-DDIM`; exact Gaussian mean, plan already decided) compared other configurations at matched calls (`ddim_variance_map`, `heun_variance_map`):
- E's configuration is the **worst** tested: 0.17–0.18 of the motion noise at N = 16.
- A deterministic second-order sampler (Heun) on a grid dense near t = 0 keeps **0.94–0.99 at 31 calls**.
- At about 16 calls, no configuration tested keeps more than about two thirds; stochastic DDPM at most 0.48.

So the missing-motion-noise finding is real **in the few-call regime** and for E's sampler configuration. It does not hold for a well-configured deterministic sampler at about 30 calls, at least in this idealised case. The order × anticipation error (§5.3) and the wrong shape of per-coordinate variance fixes (§5.5) do not depend on this caveat: they are about the order and about the covariance's shape, not about the grid.

---

## 9. What E taught us

### 9.1 The main lessons

1. **The posterior-mean step's loss of spread (the "W4" weak link of Datasets A–C) is now measured on trajectories, with exact oracles, and transfers to trained networks.** On E it shows as missing *fine* motion noise: rows that are too smooth to be real, a failure that per-coordinate or decision-only metrics would not see.
2. **Few-call networks fail differently from the exact mean.** With one or two calls per block, a trained network adds its own deterministic error, magnified on low-noise coordinates. Scoring it against "law noise = 1" can make that error look like success. Exact recovery of the hidden draws, together with the impossible-row share, tells the two apart.
3. **Order matters when continuous tokens anticipate a discrete choice.** Finishing the anticipating motion before the choice forces a mixture posterior that neither a mean step nor any Gaussian step handles. Draw the choice first (block_dec, plan_seq), or give the motion enough steps for the modes to separate.
4. **Variance fixes must match the data's correlation structure.** For integrated quantities like trajectories, independent per-coordinate noise is catastrophically wrong (every row impossible), even while action calibration improves. The structure that is missing is local in time and plan-dependent.
5. **"Calibrated given the past" is not "right distribution".** A sampler can make every decision correctly given its own history and still produce the wrong plan frequencies, if that history is wrong.

### 9.2 Process lessons

- A review before any data caught a verdict that could never have passed (it read a cell the evaluation never made).
- Pre-registered numeric rules can be too blunt (H-E1). The honest response is to leave the verdict as written and explain it, which this report does.
- A loss measured against the clean row cannot isolate network error per pattern; comparing with the exact posterior mean on the same input can (§6.5).
- Exact recovery of the hidden draws is a powerful diagnostic. It turned "the motion looks fine" into a number, and it located the error by coordinate and phase.

### 9.3 What E hands on

A problem statement in three tiers is drafted ([problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)): (1) measure within-mode fine-variability loss at 16 calls or fewer on real data; (2) measure its consequence for discrete-decision calibration and feasibility; (3) only if both hold, a method. It is framed beyond robotics (robotics first, plus a second domain), and it waits for the user's confirmation and the approval of a Phase 3.0 audit. The literature review found the mechanism itself to be prior art; its "not found" verdicts are limited by a budget-stopped search.

---

## 10. Limits and loose ends

- **A toy with linear-Gaussian motion.** E shows which failures *can* happen when everything is known. It cannot show how large they are on real robot data: contact and holding switch by step index, not geometry, and there are no images.
- **Sampler configuration** (§8): the missing-noise failure is a few-call failure of stochastic DDPM on a uniform grid.
- **Seeds:** three network seeds in J-core, one each in F-core, J-no-anticipation and open-loop.
- **The few-call error's cause** is only partly established: one high-noise call, magnified by the object's noise scale. Whether block patterns need more training share would need a retraining.
- **No covariance-correct learned arm** was trained (scope decision `DEC-20261128-E-SCOPE`), so what a correctly shaped learned step would do on trajectories is open.
- **Not run:** J-weak, J-strong, J-sharp and J-soft (data exist), the long horizon, the causal-pyramid and partial-cascade samplers, a grammar-masked sampler.
- **Pre-registration flaws on record:** P-E5a's floor null was mis-scaled; P-E1's two-mode surrogate scored the wrong quantity; P-E7's algebra assumed a decided plan; H-E1's rule could not separate added error from restored noise.

---

## Appendix A. Reproducing and checking

All serious compute runs on the cluster; figures and verdict scripts may run locally on pulled results.

```bash
# push code (check `squeue -u <user>` first: a pending job runs the new code)
scripts/soc_push_dataset_e.sh
# data (CPU): calibration, splits, audit
STAGE=data sbatch --partition=long scripts/submit_e_phase1.sh
# oracle grid and stage 1 (CPU)
sbatch --partition=long --exclude=xcng1 scripts/submit_e_oracle.sh
sbatch --partition=long --exclude=xcng1 scripts/submit_e_step4b.sh
# learned phase: train (GPU), sample (GPU), score (CPU)
sbatch --export=ALL,STEPS=100000 --array=0-5 scripts/submit_e_train.sh runs
sbatch --export=ALL,RUN=<run> scripts/submit_e_eval_sample.sh
sbatch --partition=long --exclude=xcng1 --array=<4r>-<4r+3> scripts/submit_e_eval_metrics.sh
# denoising trajectories for §7 (CPU, illustration only)
sbatch --partition=long --exclude=xcng1 --array=0-13 scripts/submit_e_trajectories.sh
# pull, then verdicts and figures locally
scripts/soc_pull_dataset_e.sh
python -m scripts.dataset_e_oracle_verdicts
python -m scripts.dataset_e_step4b_verdicts
python -m scripts.dataset_e_learned_verdicts
python -m visualization.plot_dataset_e_story
python -m visualization.plot_dataset_e_trajectories
```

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
| trajectories for §7 | `scripts/run_dataset_e_trajectories.py`, `visualization/plot_dataset_e_trajectories.py` |
| figures | `visualization/plot_dataset_e.py` (50–57), `plot_dataset_e_results.py` (60–67), `plot_dataset_e_step4b.py` (68–70), `plot_dataset_e_story.py` (71–78), `plot_dataset_e_trajectories.py` (79–82) |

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
| E12 | `fig79_denoising_J-core.png` (and `_J-no-anticipation`) | one row denoised through plan_seq N = 20 |
| E13 | `fig80_block_seg_J-core.png` (and `_J-no-anticipation`) | one row through block_seg N = 1 |
| E14 | `fig81_readout.png` | prepared arm before each decision, per arm |
| E15 | `fig82_step_draws.png` | recovered step draws per arm |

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

> End of the document.
