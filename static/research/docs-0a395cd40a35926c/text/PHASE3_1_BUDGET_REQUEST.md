> Plain text version of "Phase 3.1 budget request: Can, Diffusion Policy only, about 3 weeks", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_1_BUDGET_REQUEST.html)

# Phase 3.1 budget request: Can, Diffusion Policy only, about 3 weeks

**The ask.** Approve Phase 3.1 as scoped below, capped at about 3 weeks, **80 A100 GPU-hours** and about 150 CPU-hours. It would start after the meeting. No cluster GPU is used before 14 Dec noon in any case. The scope follows branch (b), fixed before GO 0 was read, because Can has binding Tier A GO arms:
- DP-DDIM-lead in abs at 8, 10 and 16 calls;
- DP-DDIM-lead in native at 8 and 10 calls.

Under branch (b), 3.1 runs GO 1 and GO 2, and GO 2 decides.

**Scope.**
- **Task:** Can PH.
- **Policy:** Diffusion Policy's low-dim CNN U-Net, with its own config (100 training steps, horizon 16, 8 executed steps).
- **Models:** abs and native actions, 3 seeds each.
- **Call counts:** N ∈ {4, 5, 8, 10, 16, 32, 100}.
- **Not in scope:** other policy families, Square, chunk-delta and step-increment actions (their GO 0 warnings fire but do not bind), and the method stage.

**Step 0 (CPU, days 1–2).**
- Check DP's released Can PH low-dim checkpoints: their action space and normaliser, from the config only (< 1 GB).
- Run a warmed-up 1,000-step training benchmark (about 0.2 GPU-h). Its timings replace the estimates below before any main job.

**Why we would still train our own:** DP holds out only 2% of demos (`val_ratio: 0.02`, 4 of 200). With its checkpoints, GO 1 would run on training states or on those 4 demos. Training our own with a larger held-out split is the cleaner choice, and the cap assumes it.

| Item (estimates, before the benchmark) | GPU-h |
|:--|:--|
| Train 6 policies (abs and native × 3 seeds), about 5–10 h each | 30–60 |
| GO 1 sampling: about 2,000 held-out states × 32 chunks × 7 N × 6 samplers × 6 models | 2–4 |
| GO 2 rollouts: 50 episodes × 5 samplers × 5 N × 6 models, plus the 100-call references | 8–15 |
| **Total** | **40–79 (cap 80)**; 25–49 if released checkpoints were used for one action space |

CPU: the finite-sample floor simulation for the thresholds, nearest-demo switch rates, and the data-side estimator.

**GO 1: is there a within-mode deficit with learned weights?** It uses the increment-variance ratio of generated chunks: first differences, executed steps, position and rotation, at N ≤ 16. The problem statement's rule has two branches:
- the ratio is ≤ 0.5 against *both* PH data and the same model at 100 calls;
- or the spread-skill ratio is ≤ 0.7, with a U-shaped rank histogram and no dominant CRPS accuracy error.

Thresholds are frozen in the 3.1 plan after a finite-sample floor simulation. The two references measure different things:
- **against the same model at 100 calls:** the few-step part, F̂_N. Both sides are generated, so this part needs no estimator.
- **against the data:** the total, R̂_N = R̂_100 × F̂_N, which includes the schedule's noise floor. It uses GO 0's estimator: a GO can be trusted, a NO-GO is weak.

**Prediction from GO 0's closed form (perfect network), Can, primary cell:**

| | total, vs data | few-step, vs 100 calls |
|:--|:--|:--|
| abs, N 8 / 10 / 16 | R_N 0.29 / 0.30 / 0.35 | F_N 0.62 / 0.63 / 0.74 |
| native, N 8 / 10 / 16 | R_N 0.63 / 0.66 / 0.77 | F_N 0.67 / 0.70 / 0.82 |

So **GO 1 as written is predicted to fail for DP in both action spaces**: the few-step part never reaches 0.5. In abs only the total passes, and that loss is mostly the floor, present even at 100 calls. Learned-network error can move these numbers either way, and GO 1 measures it.

**Decision for the meeting: which loss is 3.1 about?**
- **(A) Few-step loss only:** keep GO 1 as written. It is predicted to fail. GO 2 still runs, since it decides under branch (b), but a GO 1 failure rules out any few-step claim.
- **(B) The loss DP has at deployment, whatever its cause (recommended):** GO 1 reads the total against the data, with the few-step part reported beside it.
  - Predicted: passes in abs (0.29–0.35), fails in native (0.63–0.77).
  - A pass supports a narrower claim: "DP's deployed sampler loses fine variability, mostly through its schedule floor". It does not support "few steps lose it".
  - (B) changes the problem statement's GO 1 for 3.1, so it needs approval. GO 2 is unchanged.

**GO 2: does the loss cost anything? This test decides.** At a deployed N ≤ 16, compared with the same model at 100 calls, GO 2 passes if any of these holds:
- **decision calibration** of generated chunks gets worse by more than 2× its matched floor. It is scored on the timing of the gripper-close command within the executed steps (log score, Brier score, ECE), against the 16 nearest demos' switch rates.
- **coverage** gets worse by more than 2× its matched floor. It is scored by the spread part of the energy score and by feasibility exceedance against human percentiles.
- **in closed loop,** success drops by at least 5 points, pooled over the 3 seeds (150 episodes per cell). The contact switch is read here from the simulator, because contact is a state event, not an action. The exact interval rule goes in the plan.

The floor part's cost is read separately: the 100-call model against held-out demo pairs.

Prior from the demos (report §8):
- contact switches show anticipation in the pre-switch actions;
- Can's close does not;
- timing is uncertain in most pre-switch states, so there is something to calibrate.

**Competitors: the solver/schedule gate (GO 3), same weights.**
- **GO 1 runs six samplers:**
  - the deployed DDIM (leading spacing);
  - DDIM on a quadratic grid;
  - DDIM on Karras grids with ρ 7 and ρ 10 (GO 0's held-out choices);
  - Heun;
  - DPM-Solver++ (2M).
- **GO 2 rollouts run five:** the same set with one Karras grid (ρ 10).
- In native, the quadratic and Karras grids are the primary competitors, because they carry the binding warnings.
- **Rule** (problem statement, solver part): the deficit and its cost survive if no competitor removes them at matched calls while keeping success. Native is the delta parameterisation tested.

**Open question: flow Euler on a quadratic grid.** It carries a binding native warning on Can. It needs a flow-matching policy: 3 more models and about 20–30 GPU-h, outside the one-family scope. Its DP analogue, DDIM on the quadratic grid, is included either way. **Recommendation:** leave it out, record it as a limit, and revisit only if GO 2 passes.

**Stop rule (fixed before GO 0).**
- If GO 2 fails, the dispersion thread closes as a write-up.
- If GO 2 passes, results are reported, and the method stage needs separate approval.

**Timeline.**
- Week 1: step 0 and training.
- Week 2: GO 1 sampling and rollouts.
- Week 3: GO 2, the gate, and the report.

**Not settled by this page:** exact thresholds and floors, the held-out split and the rollout seeds. These go in the 3.1 plan, with predictions written before any data.

> End of the document.
