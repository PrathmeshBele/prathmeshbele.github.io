> Plain text version of "Phase 3.1 scoping note: decision calibration (gate 2) and a task with real branching", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_1_SCOPING_NOTE.html)

# Phase 3.1 scoping note: decision calibration (gate 2) and a task with real branching

Status: scoping only, no code, nothing approved. Written 2026-12-09, while the GO 0 chain runs unchanged. Log entry: `NOTE-20261209-P3-1-SCOPING`.

> **Superseded in part by the user's decisions** (`DEC-20261209-STEERING`, `PREREG-20261209-AFTER-GO0`):
> - Phase 3.1 starts only if a Tier A arm is GO on Can PH.
> - It is then limited to GO 1 and GO 2 on **Can only**, with Diffusion Policy plus the Heun/DPM-Solver gate, about 3 weeks and an approved GPU budget. GO 2 decides; if it fails, the thread closes.
> - If no Tier A arm is GO, the dispersion thread closes as a write-up.
> - The branching-task part (b) now feeds the Blueprint 1 gate (Dataset F, desk spec first), not Phase 3.1.
> - Section (a) below stays as the gate-2 (GO 2) design input, restricted to Can.

## Why this note

The research direction is open between two candidates (log `PROP-20261209-PROBLEM-DIRECTION`):
- **Within-mode variance direction.** Few-step samplers lose fine within-mode variability. Gate 1 is GO 0, which measures the loss on real data. Gate 2 asks whether the loss costs anything in the discrete decisions read from generated trajectories.
- **Anticipation direction ("Blueprint 1").** Earlier continuous segments carry information about a later discrete choice, and few-step Gaussian or factorised kernels cannot represent the per-choice mixture. Its kill test is the oracle-only Dataset E study.

Both need two things Phase 3.0 does not give:
- a measurement of decision calibration under few-step sampling (gate 2);
- a task where the discrete decision really branches. Square and Can each have one plan, so their switches differ only in timing.

## (a) Gate 2: are gripper and phase decisions read from generated trajectories miscalibrated at 4–16 calls?

**Question.** Generate action chunks for held-out states with a trained policy at N = 4, 5, 8, 10 and 16 calls, plus a many-call reference (100 calls). Are the discrete decisions read from those chunks calibrated against the data's conditional law? The decisions are:
- the gripper command and when it switches;
- the phase switch (Can's grasp token; Square's gripper segments).

**Policy, cheapest first:**
1. **Diffusion Policy's released low-dim CNN checkpoints** for Square and Can, PH and MH. Step 3.0a found them still listed and did not download them; which action space and normaliser they use is unverified. They need no training. Their own training data (the DP files) are the GO 0 data.
2. **If unusable** (wrong action space, missing files): train DP's low-dim UNet with its own config (5,000 epochs, batch 256), for abs and native-delta, on Square and Can PH.

**Measurements**, per state, task, parameterisation, sampler and N, with K chunks per state:
- **Switch-time calibration:** the generated chunks' probability of a gripper or phase switch within the executed span (horizon indices 1–8), against the empirical rate from the 16 nearest demos (as in T4 / c1–c3 of `AMEND-20261209-P3-REPORT-ANTICIPATION`). Scored by Brier score, reliability (ECE in 10 bins) and log-score, against the many-call reference and against held-out demo pairs (the floor).
- **Validity:** switches the data never show from that state, e.g. an open command mid-transport, or a close far from any contact state.
- **Report-only:** closed-loop success at each N (the plan's RF2/RF3b and 3.1 evaluation; simulator effects as RF0 decides).

**Gate 2 passes** for the variance direction if, at N ≤ 16, switch calibration is worse than the many-call reference beyond the floor's 95% band in at least one task, in a parameterisation where GO 0 found a within-mode loss. The exact rule is written with predictions before any data.

**Compute:**
- Released checkpoints: under 1 GPU-hour of sampling (about 2,000 held-out states × K = 32 chunks × 5 call counts × 2–4 checkpoints), plus a CPU job for the nearest-demo rates.
- Training instead: about 4–10 GPU-hours per model on an A100 (DP's 5,000 epochs on about 30,000–80,000 steps of data, with fewer rollouts). For 2 tasks × 2 parameterisations × 1 seed that is about 20–40 GPU-hours.

## (b) A task with real branching decisions

**Requirements:**
- several valid discrete choices from the same state (which object, which bin, which order);
- continuous motion that anticipates the choice;
- ideally a known law, so plan TV and out-of-support mass can be scored exactly, as in Dataset E.

| Candidate | Branching | Anticipation | Law known? | Data | Cost to start |
|---|---|---|---|---|---|
| **Scripted bin sorting** (own generator; a robosuite or MuJoCo pick-and-place scene, or HDP's scripted sorting scenes as a template) | which object, which bin, in which order, with set probabilities | reach and transport bend toward the chosen bin; set lead time and strength | **yes**: we set the plan probabilities and the within-plan noise. HDP's own demos are noise-free waypoints (desk check H1), so we add noise with a known law | generated, any size | 1–2 weeks to build; generation a few CPU-hours |
| **OGBench Scene / Puzzle** | several valid orders and goals (drawers, buttons, cubes; light puzzles) | some | approximately: scripted noisy experts, the law not written down | public, large, state-based | days; training a policy several GPU-hours per task |
| **LIBERO-10** | some tasks allow either pick order | weak | no (human demos, 50 per task) | public; vision optional | days; training 5–20 GPU-hours per task |

**Recommendation:** scripted bin sorting first. It is the only option with an exact law, so both directions can be scored the way Dataset E was:
- **anticipation direction:** the barrier and the kill-test fixes on a simulated robot;
- **variance direction:** gate 2 with known decision probabilities.

Then OGBench Scene/Puzzle as the public benchmark, then LIBERO-10 if a human-data case is needed.

**Compute for the bin-sorting task:**
- building the generator: engineering time;
- data: a few CPU-hours;
- oracle measurements as in E: tens of CPU-hours;
- one trained hybrid policy per variant: about 5–10 GPU-hours each.

## Order

1. **GO 0, unchanged:** sanity pass, budget approval, production runs, verdict script frozen with the report-only anticipation additions, verdicts. Gate 1 of the variance direction, and the within-mode control for the anticipation direction.
2. **The Dataset E kill test** for the anticipation direction (oracle-only, CPU), as soon as its plan is approved. It does not depend on GO 0.
3. **Gate 2 on Square/Can** with DP's released checkpoints, if gate 1 shows a within-mode loss somewhere. First check the checkpoints' action space (desk check plus one download of under 1 GB).
4. **Scripted bin sorting:** a plan, then the generator, then oracle measurements. Built if either direction survives its first test, since both need it.
5. OGBench Scene/Puzzle, then LIBERO-10, only after step 4 has a result.

**Not decided here:** which direction leads. That is the user's decision, following the two-test rule in `PROP-20261209-PROBLEM-DIRECTION`.

> End of the document.
