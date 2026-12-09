> Plain text version of "Option 2 plan: calibrated cross-modal readout and pairing abstention", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/OPTION2_PLAN.html)

# Option 2 plan: calibrated cross-modal readout and pairing abstention

**Status (9 Dec 2026): DRAFT for the user.**
- Desk work only. Nothing has run. Predictions are frozen in `PLAN-20261209-OPT2`.
- Lower priority than Dataset F and the meeting figures. **Update (the user, 9 Dec): only A1 may run this week, in idle time.** A2, A3 and T1–T3 come after the meeting.
- No GPU training and no new toy datasets.
- No reviewer has checked this plan yet, because Gemini's quota is exhausted.

**The question in one sentence.** When a model reads one modality off another that it generated itself, two things need deciding:
- what noise level it should be told the generated part has (bonds read from geometry; gripper or phase decisions read from a trajectory);
- when it should abstain because a generated (decision, continuous) pair is invalid together, even though each part looks valid.

**What we already know** (repo facts, with sources in the log):
- **C (`EXP-20261122-C-CHECKS`):** telling the network that its generated geometry is slightly noisy (t_X = 0.03, tuned on a holdout) cut topology error 4×: struct TV 0.052 against 0.209 at N = 64. Validity dropped a little (0.929 against 0.962). The report calls the level "an effective, tuned value, not a model of the error". No rule predicts it.
- **D (`EXP-20261123-D-ORACLE`):** stating a generated past as noisy lowered calibration error (0.033 → 0.020–0.024) but raised per-row inconsistency (0.014 → 0.032–0.041). So the readout level is a trade-off, not a free gain.
- **The pairing literature:** one verified result (Counterfactual Pairing Cycles, 2610.23248) shows that any additive per-part score scores ½ on swapped pairs. FIPER (an entropy-plus-conformal failure predictor) is cited only in unverified text, so it is a design reference, not evidence.

---

## T1. Robomimic: reading gripper or phase decisions off generated motion

- **Question.** In a hybrid policy, decisions are read off the policy's own motion. Does reporting that motion at a calibrated noise level, instead of as exact (t = 0), give better-calibrated decisions and fewer invalid (decision, motion) pairs at deployed call counts? And does it do better than generating both jointly, or than Diffusion Policy's continuous gripper with a threshold?
- **Data.**
  - Can PH first: subtask tokens, 2 phases, which passed the replay audit at 99–100%.
  - Square PH second, with gripper segments, since its subtask labels failed the audit.
  - The replay audit, tokens and exports are reused (`outputs/realdata/`).
- **Model.**
  - A hybrid policy: Diffusion Policy's backbone with a discrete phase/gripper token head, trained with masked tokens (adapted from HDP, a planned Phase 3 baseline).
  - It is **not built yet.** GO 0 has only the closed-form continuous arm HDP-cont.
  - Reference: Diffusion Policy (released checkpoints if their action space fits, else trained).
- **Arms** (each at N ∈ {4, 8, 10} calls, matched):
  1. motion first, decisions read off the motion reported as exact (t = 0);
  2. motion first, decisions read off the motion at a calibrated level t_X, by two rules:
     - **tuned:** C's rule, on held-out demos;
     - **predicted, no tuning:** σ(t_X) set to the policy's own RMS denoising error of the motion at its last step, measured on held-out demos (the A1 rule);
  3. joint generation of motion and tokens;
  4. Diffusion Policy with a threshold on its continuous gripper (non-hybrid reference).
- **Metrics, each with a floor from held-out demos against training demos at the same counts:**
  - **Decision calibration:** ECE (10 equal-count bins) and log score of the decision probability, against demo labels.
    - Where the simulator allows, sim-reset Monte Carlo labels are added: `env.reset_to` on a held-out demo state, K = 16 rollouts per decision, label = task success.
    - **Caveats:** the gripper command ramp is not part of the MuJoCo state, and the one-step dynamics check (RF0) is not yet scored. So the Monte Carlo labels are secondary until RF0 passes.
  - **Pairing validity:** the share of generated gripper-close (or phase-switch) commands that fall where the demos' motion supports them. The support region is the 99% region of the demo (end-effector-to-object distance, speed, phase) at close events. The floor is held-out demos.
  - **Success rate:** 50 rollouts per arm and task.
- **Predictions** (in the log):
  - **P-T1a (60%):** at N ≤ 10, the calibrated readout lowers decision ECE by at least 30% (relative) against the t = 0 readout.
  - **P-T1b (55%):** it raises pairing validity by at least 0.05 (absolute) against t = 0.
  - **P-T1c (50%):** joint generation is worse than the calibrated readout on pairing validity at N = 4.
  - **P-T1d (60%):** the no-tuning level lands within a factor of 2 of the tuned level.
- **Kill rule:** T1 loses its premise if, at N ≤ 10:
  - the t = 0 readout is already within the floor on both ECE and pairing validity; or
  - joint generation matches the calibrated readout within the floor on both.
- **Compute:**
  - **GPU:** 5–10 GPU-h per hybrid policy (Phase 3.1 scoping note), × 2 seeds × Can = 10–20 GPU-h; Square adds the same. Diffusion Policy needs under 1 GPU-h with released checkpoints, or 4–10 GPU-h per model if trained.
  - **Rollouts:** CPU, about 2–4 task-hours per task.
  - **Missing piece:** a rollout harness does not exist yet (about 1 day of code).
- **Before 16 Dec:** desk only (this section, and the support-region definition from the exports). **After:** training, after the meeting and with the user's GPU approval.

## T2. FlowMol3: bonds read off generated geometry

- **Question.** When FlowMol3's bond tokens are read off generated geometry, does reporting the geometry at a small t > 0 instead of clamping it as exact improve bond–geometry consistency? Compare against joint generation and FlowMol3's own re-masking.
- **Data and model:** GEOM-Drugs, the pretrained FlowMol3 (tag v3.1.0 = `40b42309`; checkpoint `trained_models_v3.1/flowmol3/checkpoints/last.ckpt`, ETag recorded), in a separate environment.
- **Desk check first** (from the domain audit):
  - Positions take a deterministic Euler step. Atom types, charges and bonds follow a masked CTMC that re-masks committed tokens.
  - One time grid serves all modalities, and **no graph-fixed mode** exists.
  - What T2 needs is the reverse, a geometry-fixed mode: hold the coordinates while bonds denoise.
  - Proposed: a hook in a copy of the integration loop (never in the pinned repo) that overwrites the positions at every step, by either:
    - (i) the final generated coordinates (clamped, t = 0), or
    - (ii) those coordinates noised to t_X with fresh noise, while the bond, atom-type and charge tokens start masked and run the CTMC.
  - A3 checks that this hook runs.
- **Arms:**
  1. joint (default sampler, default re-masking);
  2. geometry from arm 1, then bonds re-generated against geometry clamped at t = 0;
  3. the same with the geometry reported at t_X ∈ {0.01, 0.03, 0.1}, plus a no-tuning t_X from the model's coordinate denoising RMS (A1 rule);
  4. joint with re-masking turned off (stochasticity 0), to isolate FlowMol3's own revision.
- **Metrics** (floor: the same metrics on GEOM-Drugs test molecules):
  - **Bond–geometry consistency:** the share of bonds whose length falls in the training range for their (element pair, bond order), and bond-order TV conditional on the length bin;
  - **Validity:** RDKit sanitisation and connectivity;
  - **A PoseBusters-style physical check:** bond lengths, angles, internal clashes.
- **Predictions:**
  - **P-T2a (55%):** at t_X = 0.03, consistency beats the t = 0 clamp by at least 0.03.
  - **P-T2b (65%):** the t = 0 clamp beats joint generation on consistency (bonds see a finished geometry).
  - **P-T2c (50%):** FlowMol3's re-masking (arm 1 against arm 4) improves validity by at least 0.02.
- **Kill rule:** T2 loses its premise if the t = 0 clamp is already within the floor on consistency, or if no t_X beats it by more than the floor's d_null.
- **Compute:** inference only.
  - A3: 200 molecules, under 1 GPU-h.
  - T2: 4 arms × 3 levels × 1,000 molecules, about 3–5 GPU-h.
  - Metrics on CPU.
- **Before 16 Dec:** A3 at most. **After:** T2.

## T3. Pairing abstention

- **Question.** Can a pointwise-mutual-information score flag generated (decision, continuous) pairs that are invalid together though each part is valid, where per-modality scores cannot? The score is log p(c | x) − log p(c); the per-modality scores are FIPER-style decision entropy plus an OOD score of x alone.
- **Exact versions, on existing laws only:**
  - **E, open-loop law** (exact log p(a | x) and log p(a) from `DatasetEOracle.components`, all tokens clean or unobserved).
    - Valid-together pairs: law rows.
    - Valid apart, invalid together: a law row's motion paired with a different grammar plan of similar prior probability. These are "swaps", plus "near misses": a plan that differs in one action whose pre-pose is closest.
  - **C** (exact validity via `whole_graph_validity`; posteriors from the exact-for-bank oracle): geometry and topology swapped between rows with the same atom count and each part valid alone.
- **Scores:**
  - **PMI** (exact);
  - **per-modality:**
    - decision entropy H(p(c | x));
    - an OOD score of x (−log p(x) under the law);
    - an OOD score of c (−log p(c));
  - the best monotone combination of the per-modality scores (logistic, fitted on a calibration split).
- **Calibration:** split conformal on valid law pairs sets the abstention threshold at α = 0.05. Report:
  - the realised false-abstention rate (should be ≤ α within binomial error);
  - the true-abstention rate on invalid pairs;
  - AUROC with bootstrap CIs.
- **Predictions:**
  - **P-T3a (85%):** on swaps, the combined per-modality AUROC is ≤ 0.75, and PMI's is ≥ 0.95, in both E and C. Swaps keep both marginals exactly, as the verified pairing result implies.
  - **P-T3b (55%):** on near misses in E, PMI's AUROC is at least 0.10 above the per-modality combination.
- **Kill rule (the user's):** if the per-modality scores reach AUROC ≥ 0.95 on these pairs, the abstention leg loses its premise. It is checked separately for swaps and near misses; the leg survives only if it holds for near misses.
- **Compute:** exact laws, CPU, about 1–2 task-hours. It can run before 16 Dec only if F's jobs leave a gap; otherwise after.
- **Learned follow-up (after):** PMI estimated by a trained network's decision head (E's networks, C's networks) against the exact PMI.

## Cheap analyses on existing checkpoints (only in gaps before 14 Dec)

- **A1 (C): is t_X ≈ 0.03 predictable?**
  - **Method:**
    - On held-out rows, generate with the X-first cascade (N = 64, raw weights, e1 seeds 42–44).
    - For each generated row, measure the RMS distance from its geometry to the exact-for-bank posterior given its topology (the nearest posterior mode; σ floor 0.01 noted).
    - Predicted level: t_X^pred = (2/π) arcsin(RMS / 0.64), since the stated SD is 0.64 sin(πt/2).
    - Report struct TV and validity at t_X^pred next to the tuned 0.03.
  - **Prediction P-A1 (55%):** t_X^pred lies in [0.015, 0.06], and its struct TV is within 0.02 of the tuned level's.
  - **Compute and risks:** a short GPU sampling job, under 1 GPU-h. The checkpoints are on cluster scratch only and may already have been purged (trained around 18–20 Nov). If they are gone, A1 cannot run without retraining, which is out of scope.
- **A2 (E): C's readout test on trajectories.**
  - **Method:** continuous-first order: motion over N steps with all actions masked, then the actions decided from the motion reported as exact or at a calibrated level. Scored by plan TV and decision calibration against the exact law.
  - **Two versions:**
    - **exact:** B1 motion with an exact-oracle readout;
    - **learned:** E's networks, on cluster scratch only, with the same purge risk.
  - **Caveat:** no E training pattern has all motion clean with all actions masked. So the learned readout is off its training support, and a failure there may come from that and not from the level. The exact version separates the two.
  - **Prediction P-A2 (60%):** in J-core with the exact oracle at N = 4, the calibrated readout lowers decision calibration error against t = 0 without raising plan TV by more than 0.02.
  - **Compute:** CPU, about 2–3 task-hours.
- **A3 (FlowMol3 feasibility only):**
  - **Steps:** install at the tag in a separate environment (a Slurm job with a connectivity check), generate about 200 molecules with the pretrained model, and confirm that the clamp hook runs.
  - **Prediction P-A3 (75%):** it installs and the clamp runs without changing the network.
  - **Compute:** under 1 GPU-h. No measurement yet.

## What can run when

| Item | Before 16 Dec (gaps only) | After 16 Dec |
|:--|:--|:--|
| This plan | yes (now) | review, approval |
| A1 | if C's checkpoints still exist | otherwise needs retraining (out of scope) |
| A2 | exact version, CPU | learned version |
| A3 | install + 200 molecules + clamp check | — |
| T1 | desk (support region, label protocol) | training (GPU, needs approval), rollouts |
| T2 | — | inference runs |
| T3 | exact laws, CPU, if a gap remains | learned PMI follow-up |

**Open points for the user:**
1. The T1 decision label. Demo labels are primary. Sim-reset Monte Carlo labels wait for the RF0 rerun.
2. Whether F's exact law (now built) may serve as a third exact testbed for T3. It is an existing law, not a new dataset.
3. GPU budget for T1: 10–20 GPU-h for Can.

> End of the document.
