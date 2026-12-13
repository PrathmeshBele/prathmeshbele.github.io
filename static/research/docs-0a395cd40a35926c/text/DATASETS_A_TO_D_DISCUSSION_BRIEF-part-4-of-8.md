> Plain text version of "Hybrid Diffusion Research: Final Report on All Experiments", part 4 of 8. [Previous part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-3-of-8.md) | [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-5-of-8.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASETS_A_TO_D_DISCUSSION_BRIEF.html)

### 7.3 What we found

1. **The average step bunches the motion, exactly as derived.** The spread of the decision-relevant position keeps 0.384 / 0.567 / 0.724 / 0.823 of the truth at N = 4 / 8 / 16 / 32, against the closed form's 0.384 / 0.567 / 0.718 / 0.834 (within 0.011). At 4–16 steps, 92–98% of rows are more typical than the data's top 0.1% (mean log-density 204–213 against 167.3).
2. **Getting the branch weights right does not help; getting the spread right does.** The step that knows the exact branch weights but not the spread inside each branch (B2) is as bunched as the plain average. Adding the spread (B2c) matches the exact sampler at τ ≥ 0.25.
3. **Blending the two futures was not the main failure** (hypothesis H1 fails). The average step has *fewer* impossible rows than the data (0–0.0002 against 0.001). Extra impossible rows appear only at 1–2 steps in the joint and causal samplers (core joint N = 2: 0.0046; sharpest setting, joint N = 1: 0.52), and in the deliberately wrong rungs B1 and B2c-f at N ≤ 4. Success and failure lead to futures that are too similar and settle too early for averaging to show at realistic budgets.
4. **Bunched motion makes the decisions that read it over-confident, close to the predicted amount.** Calibration error above the floor at N = 4: 0.047 at τ = 0.05 (predicted 0.063) and 0.040 at τ = 0.1 (predicted 0.055). The order τ = 0.05 > 0.1 > 0.25 holds at N = 4, 8 and 16.
5. **Telling the decision step its input is noisy trades one error for another.** Reporting the generated block as noisy lowers the calibration error across the dataset (core N = 4: 0.033 → 0.020–0.024) and raises the per-row inconsistency between each decision and its own motion (0.014 → 0.032–0.041). With an exact history, no noise level helps, and every level of 0.05 or more raises the per-row error at τ ≤ 0.1. At N = 4 the best level was the top of the grid (0.2), so the optimum lies above it.
6. **Causal decisions barely react to the noise level** (0.0620 → 0.0612 over levels 0 → 0.2, against 0.0329 → 0.0234 block by block). The derivation covers block-by-block sampling only; the explanation for the pyramid is unconfirmed.
7. **At matched calls, joint generation gives the lowest calibration error** at every budget up to 32 in all settings. Deciding all events first with fewer steps than events breaks the sequence distribution (with H = 4 events and N = 2 steps: sequence TV 0.18 against a floor of 0.027).

**Predictions written in advance:** held: the variance law, the size and order of the miscalibration, the placement of the effect in the core setting, the over-concentration, B2c ≈ B3 at τ ≥ 0.25, the per-event readout, the decisions-first behaviour, no drift at H = 8; failed: H1 (blending), one context arm, B2c-f beyond N = 4, the τ ordering of blending, and the claim that block-by-block or decisions-first wins at high budgets; held partly: the context-noise derivation (block by block yes, causal no) and the level-matching part of the variance law (only where the effect is resolvable, N ≤ 8).

### 7.4 What it means, and why D was closed

- In sequences too, the average step's missing spread is the dominant error. It reaches the discrete tokens as miscalibration of a predictable size. Only a step with the right spread fixes both calibration and per-row consistency, the same lesson as A–C.
- **D could not test coupling.** Its decisions are outcomes of the motion; the motion never depends on a later decision; and the two futures are alike.
- **What we actually care about is choices:** several actions (reach, push, grasp, pull, place), each with continuous amounts, where the choice depends on the motion and the motion prepares for actions that come later. D's binary outcomes could not provide that. So D was closed on 23 November and replaced by Dataset E, which adds very different futures for different actions and motion that anticipates the next action, while keeping the law exactly solvable.

---

## 8. Dataset E: robot-arm plans with amounts and anticipating motion

### 8.1 What we asked

1. Does a few-step hybrid sampler keep the **fine motion noise** of robot-like episodes, or smooth it away?
2. Does the **order** of generating actions and motion matter, in particular when the motion prepares for an action that comes later?
3. Does a network trained the usual way behave like the exact average step, and do the standard **variance fixes** help?
4. Does it matter whether the data are generated forward in time (decide, then move) or jointly (plan and motion shape each other)?

### 8.2 How it works

<span class="preread">Pre-read</span> **One row is a short table-top episode:** a scene, an 8-step approach, then four actions from {REACH, PUSH, PULL, GRASP, PLACE}. Each action has two continuous **amounts** (how far to push, how hard to grip, where to place) and 16 motion steps of the gripper (position, opening) and the object (position). That is 4 action tokens and 372 numbers. A grammar (after GRASP only PLACE is allowed) leaves **142** possible plans.

**Anticipation.** Each 16-step segment has three phases: align (4 steps), act (6 steps) and **transition** (6 steps). During the transition the arm moves to the **next** action's starting pose. So the motion "knows" the next action before that action's token appears.

**Figure E1. One episode.** Left: the gripper path (light to dark over time), the object (dashed) and the goal (yellow). Right: the gripper opening and the gripper position relative to the object over 72 steps. Blue shading marks the transitions, where the arm prepares for the next action. Source: E report, Figure E1 (file fig50).

![One Dataset E episode](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig50_episode_J-core_PUSH-PULL-GRASP-PLACE.png)

**Every probability is exact.** Given the plan, the dynamics, targets and amounts are all linear with Gaussian noise, so every continuous quantity is jointly Gaussian. Each choice is a probit (the best of several utilities after Gaussian noise), and its comparisons depend linearly on the state.
- **Law F** (forward): each action is chosen from the object's position, then the arm moves. It can be sampled forward in time.
- **Law J** (joint): the choice also leans towards whatever pose the arm is already in. No forward simulator exists, so rows are drawn by exact rejection (acceptance 4.5% in the main setting). A knob β sets the lean; J-core flips 42% of choices compared with F.

**Fine motion noise is tiny.** The object moves by 0.005 per step when untouched, against positions of order 1. This small, real randomness is what the results are about.

**Settings:** J-core (main), F-core, and two controls: J-no-anticipation (transitions go to a neutral pose) and open-loop (choices ignore the state).

**Five sampler orders, compared at matched calls:**

| Sampler | Order | Calls per row |
| --- | --- | ---: |
| joint | everything at one noise time; actions are revealed as t falls | N |
| plan_seq | the four actions first, one per call, with the motion at full noise; then all motion over N steps | 4 + N |
| plan_first | all actions over N steps, then all motion over N steps | 2N |
| block_seg | block by block; each segment's transition is finished **before** the next action is chosen | 5N + 4 |
| block_dec | block by block; each transition is drawn **after** the action it prepares for (law F's own order) | 5N + 4 |

**Oracles:** the ladder of §2.4 (B0, B1, B2c, B3), made exact with a probit "tilt" computed by quasi-Monte Carlo. A pre-registered check confirmed that B3 is exact (whole-row log-density within ±0.04 nats in every setting).

**Networks:** a 9.78-million-parameter Transformer over 81 tokens, with a separate noise time per token, trained 100,000 steps (EMA with warm-up). Six networks (three seeds in J-core), and six more for the repeat with uniform action noise. Each network gives four "arms": its mean with raw or EMA weights, the mean plus its learned per-coordinate variance (**diag**), and the mean plus Analytic-DPM's single variance per call (**adpm**).

**Motion noise score.** Given a row and its plan, every hidden random draw behind the motion can be recovered exactly. Their mean square is 1 for law rows (measured 0.997–1.002). An error of 0.005 in an object position already counts as one whole unit.

### 8.3 Result 1: the average step throws away the fine motion noise

- **Closed form** (one plan, already decided): B0 keeps 0.000 / 0.015 / about 0.05 / 0.10 / 0.17 / 0.27 of the law's step variance at N = 1 / 2 / 4 / 8 / 16 / 32.
- <span class="preread">Pre-read</span> **Measured:** at up to 84 calls per row, no B0 cell with a resolved plan keeps more than **0.452**; the block orders keep at most 0.18. In cells with under 5% grammar breaks, every row is too smooth to be real (log-density 99–190 nats above the law).
- <span class="preread">Pre-read</span> **Fix:** B2c restores it in all 40 of its cells (0.996–1.005). Exact B1 restores it (0.997–1.006) wherever each call's posterior has one main mode.
- **Trained networks** reproduce B0 wherever they are accurate (at most 0.48 kept). With one or two calls per block, their own error replaces the missing noise, but as *wrong* motion: up to 51% of rows impossible.

**Figure E2. Motion noise kept, J-core** <span class="preread">Pre-read</span> (log scales; law = 1). Blue: exact average step; green: exact Gaussian draws; orange: trained network; pink and yellow: the variance fixes. These are EMA weights. Source: E report, Figure E6 (file fig74).

![E motion noise against calls](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig74_motion_noise.png)

**Figure E3. There and back: where the noise is lost.** Real rows are noised (left half), then sampled back (right half); joint sampler, 24 steps, 300 rows. The top panels follow the object's jitter while untouched (real rows = 1). All samplers retrace the forward curve until the **last step**. There the exact sampler lands on the law's value (median 1.01), while the average step lands at 0.23–0.24 and the network at 0.27: about a quarter of the jitter, or 5–7% of its variance. Bottom: the action tokens; left masking, right uniform noise. Source: E report, Figure E12 (file fig92).

![E there and back](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig92_there_and_back.png)

**Round trips** (E report §7.2): starting from real rows noised to t0 = 0.25 or 0.5, every sampler brings back the plan in 99–100% of rows, but the brought-back rows keep only 0.11–0.12 of the motion noise with the average step and 0.16–0.18 with the network, against 0.99–1.01 for the exact sampler. Starting closer to the clean row does not help, because the loss happens in the last step.

**Figure E4. One J-core row, call by call** <span class="preread">Pre-read</span> (plan_seq, 20 motion calls; every arm starts from the same noise). Columns: the call's clean estimate at t = 1, 0.75, 0.5 and 0.25, and the finished row. The exact sampler B3 shows a realistic, wiggly episode from the first call. The exact average step B0 and the network mean draw straight, smooth segments from first call to last: the missing motion noise seen directly. B1 puts the wiggles back; the diagonal variance fix is a tangle. Source: E report, Figure E14 (file fig79).

![E one row denoised call by call](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig79_denoising_J-core.png)

**Animation E-A. The same kind of run played back as a robot episode** (plan_seq, 20 motion calls, J-core, traced row 0: the row of Figure E4). Rows: exact sampler B3, average step B0, trained network mean; columns: the call's clean estimate at t = 1, 0.75, 0.5 and 0.25, and the final row. Each column plays the call's clean estimate as the robot's motion: "if we stopped at this noise level and used the guess, the robot would have moved like this". Black fingers: the gripper; grey square: the object; star: the goal; path colours follow the action being carried out. **Light dots** (blue: gripper, grey: object) are the noisy row the denoiser receives at that call, in table units. For a real row noised to level t, each would be the true position pulled towards the dataset's average point (keeping a share cos(πt/2) of its distance) plus jitter of size spread × sin(πt/2). Inside the sampler the noisy row is the arm's own running state, which only for the exact sampler is spread exactly like that. At t = 1 it is the shared starting noise: pure noise around the average, the same for every arm. Later they gather around a shrunken copy of the path, not the path itself. At t = 0.25 the object's jitter (about 0.18) is still about 36 times its real wiggle (0.005), so the input never shows the fine motion noise (the gallery's §1.1 explains this with an example). The actions are the same in every column, because plan_seq draws the plan before any motion call. The exact sampler keeps its wiggles; the average step and the network draw smooth, straight segments. Nothing is simulated again: the generated numbers are drawn as they are. Source: E report §7.4 (Animation E-A); all 60 animations are in the [rollout gallery](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ROLLOUT_GALLERY-part-1-of-2.md).

![E rollout animation, plan_seq N = 20, J-core](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-core_row0.gif)

### 8.4 Result 2: finishing the preparation before the decision collapses the plan

- <span class="preread">Pre-read</span> **Average step.** In block_seg with one step per block, B0 puts **95%** of J-core rows on one plan (plan TV 0.94; F-core 0.75, open-loop 0.98). The prediction written in advance expected blending; it failed, because with five actions the blended mean sits closest to one mode, so it **collapses** onto it.
- **With more steps the collapse fades fast.** The extra plan error over choosing the action first (J-core) is 0.43, 0.23, 0.02 and 0.03 at 1, 2, 4 and 8 steps per block (Figure E7, in §8.7).
- <span class="preread">Pre-read</span> **Even a perfect single Gaussian fails.** Exact B1 in block_seg makes rows impossible because one Gaussian bridges the next-action modes:

| B1 in block_seg | F-core | J-core | open-loop |
| --- | --- | --- | --- |
| impossible rows at N = 1 / 2 / 4 / 8 | 0.52 / 0.13 / 0.01 / 0.00 | 0.70 / 0.24 / 0.02 / 0.00 | 0.69 / 0.46 / 0.12 / 0.01 |
| plan TV at N = 1 (B2c) | 0.39 (0.05) | 0.53 (0.06) | 0.60 (0.08) |

- **The control is clean:** without anticipation the same sampler has 0.1% impossible rows and plan TV 0.037.
- <span class="preread">Pre-read</span> **Escapes:** choosing the action first (block_dec, plan_seq) or about 8 steps per block (44 calls per row). B1 with block_dec is an exact sampler at N = 1, 2 and 4 in F-core and open-loop.
- <span class="preread">Pre-read</span> **Trained networks** show the full effect at one step per block (block_seg: 81% of rows on one plan, plan TV 0.89–0.92 over three seeds) and 39–77% of it at two. In block_dec they do not collapse, but their plans still drift (plan TV 0.51–0.52), because one step per block gives motion too smooth to decide from.

**Figure E5. Plan shares in J-core with one step per block.** <span class="preread">Pre-read</span> The average step collapses onto one plan; B1 spreads rows onto the wrong plans; B2c matches the law. Source: E report, Figure E8 (file fig77).

![E plan collapse](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig77_plan_collapse.png)

**Figure E6. Where the arm is before decisions 2–4, coloured by the action that follows** <span class="preread">Pre-read</span> (300 rows per panel; top J-core, bottom J-no-anticipation). Law rows form one cluster per next action. B0 in block_seg puts every row at one point; B1 smears and bridges the clusters; B3 matches the law. The network in block_dec brings the clusters back but too tight: the missing motion noise again. Source: E report, Figure E16 (file fig81).

![E prepared arm before each decision](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig81_readout.png)

**Animation E-C. Final rows of block_seg with one call per block, played back** (J-core, traced row 0): exact sampler B3, average step B0, one exact Gaussian per call B1, trained network mean. Over the four traced J-core rows, B0 draws the same plan every time (PUSH > REACH > REACH > REACH, the plan of Figure E5), and the network repeats one plan too; B3 and B1 vary. A single B1 row can look reasonable; its failure (70% impossible rows) shows clearly only over many rows (Figure E6). Source: E report §7.4 (Animation E-C).

![E rollout animation, block_seg N = 1, J-core](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_block_seg_J-core_row0.gif)

### 8.5 Sampler order at matched cost, and the other oracle verdicts

All with the exact average step, J-core, 9–84 calls per row:
- joint, plan_seq and block_dec never pick a next action the law calls inconsistent, at any budget; only block_seg does (N ≤ 4).
- **Low budgets (9–24 calls) trade two errors.** block_dec is calibrated given its own past (by construction) but gets the plan frequencies wrong (plan TV 0.51 / 0.25 / 0.18 at N = 1 / 2 / 4, against a floor of 0.139), because its motion is too smooth to decide from. plan_seq gets the plan frequencies right but its decisions are miscalibrated given its too-smooth motion.
- **High budgets (44–84 calls):** calibration and plan TV reach the floor for joint, plan_seq and block_dec; joint and plan_seq keep 2.5–3.2 times more motion noise than the block orders. plan_first is beaten by plan_seq at every budget.
- **joint keeps a separate discrete error** even with exact B1: 3.9–6.9% grammar violations at N = 4, because several actions are revealed at once, each from its own probabilities.

| Oracle-phase prediction | Verdict | In plain words |
| --- | --- | --- |
| X (B3 is exact) | holds | the oracle is exact |
| P-E1 (blending window) | fails | collapse instead of blending; the window is wider than predicted |
| P-E3 (calibration) | fails (one part) | under open-loop, calibration ends up testing plan frequencies |
| P-E4 (matched calls) | fails | the dispersion order flips at 2 of 20 budget pairs |
| P-E5 (ladder) | fails (one part) | a floor's null was mis-scaled; no sampler error found |
| P-E6 (law F against law J) | holds | consistency does not depend on the law |
| P-E7 (dispersion algebra) | fails | the per-plan algebra assumed the plan was already decided |
| stage-1 predictions (B1 and the variance fixes) | all hold | |

### 8.6 Result 3: per-coordinate variance fixes have the wrong shape

- <span class="preread">Pre-read</span> Diagonal and single-number variance fixes make the motion steps **8.9–339 times** too noisy and **every row impossible** (18 of 18 cells).
- The diagonal and single-number fixes copy the covariance shape of published methods that learn or estimate the reverse step's variance: one variance per coordinate (Improved DDPM's learned variance, SN-DPM) or one number per step (Analytic-DPM); a third, one variance per row (isotropic), is a simple baseline. Each is used at its best, with exact moments.
- Yet the diagonal fix's decision calibration looks fine (0.015 / 0.017, against B0's 0.050 / 0.063). A decision-only check would call it a success.
- **Why:** positions add up the steps. The motion's posterior is strongly correlated along time. Independent noise per coordinate is small in each position but huge next to the 0.005-sized step increments.
- **What works:** covariances in the plan's own basis, or local in time (about two earlier steps plus a few anchors), give 1.00–1.04. The missing structure is **local in time and depends on the plan** (a diagnosis, not a method).
- **Learned versions** repeat this: 9–327 times too noisy, every row impossible.

### 8.7 The learned phase: four hypotheses written in advance

| Hypothesis | Rule | Verdict | What happened |
| --- | --- | --- | --- |
| H-E1: the network loses motion noise like B0 | < 0.5 × law and ≥ 50% too-smooth rows | **fails** (27 of 96 checks) | holds in all 60 checks where the network is accurate; fails in the coarsest cells, where its own error adds jitter |
| H-E2: the order × anticipation error appears | contrast ≥ 0.10 with anticipation, near 0 without | **fails** (1 of 12) | present everywhere with anticipation, absent in the control, but smaller than the oracle's; one arm reached 0.089 |
| H-E4: no invented anticipation | learned rows not more decisive than B0's | **fails** (2–3 of 12 tests) | one coarse measure moved; the measures that check the action did not; a direct test finds no leak (under 1% of real anticipation) |
| H-FIX: fixes over-disperse but halve calibration error | ≥ 3× motion noise; calibration ≤ ½ | **fails** (adpm, J-core) | 9–327× too noisy; diag halves the calibration error, adpm reaches only 0.505–0.57 |

All four fail as written, each for an understood reason. The directions mostly hold; the numeric rules were too blunt or too tight.

**Figure E7. The order × anticipation contrast** D(N) = plan TV(block_seg) − plan TV(block_dec), oracle B0 (blue) against the networks' mean arms (orange). With one step per block the networks show the full oracle effect (J-core 0.37–0.41 against 0.43; open-loop 0.84 against 0.84); with two, 39–77% of it. At 4 and 8 steps the contrast is small for the average step (at most 0.07) and for the networks in J-core and F-core (at most 0.06); the open-loop network still shows 0.13–0.15 at 4 steps and about 0.05 at 8. The control without anticipation stays within ±0.06. D is a difference between two orders, so it shows the extra error of preparing before choosing, not block_seg's whole error: in F-core D is smaller at one step than at two because block_dec is also far off at one step. Source: E report, Figure E10 (file fig75).

![E order x anticipation contrast](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig75_order_contrast.png)

**Where the network's error comes from** (per-call test). 500 law rows are noised exactly as a sampler would, and the network is compared with the exact posterior mean on the same input.
- One high-noise call (t = 1) already gives 2–4 times the law's object motion noise (learned-phase report; about 2–3 times for a single block call). So the few-call failure comes from one call, not from errors building up.
- The object is not predicted worse in model units; its tiny noise scale only makes the same error look larger.
- The error falls 6–24 times by t = 0.25. Block calls err 5–25 times more than plan_seq calls at t = 1, which fits their small share of training (about 1.4% each).

**Figure E8. One network call against the exact posterior mean, J-core.** Left: squared difference by noise time (block_dec calls orange, plan_seq grey). Right: the same error read as object motion noise. Source: E report, Figure E11 (file fig76).

![E per-call error](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig76_percall.png)

### 8.8 How general is it?

- <span class="preread">Pre-read</span> **Sampler configuration** (closed form, plan decided). E's samplers (stochastic steps, even grid) are the worst tested: 0.17–0.18 of the motion noise at N = 16. A deterministic second-order sampler (Heun) on a grid packed near t = 0 keeps 0.94–0.99 at about 31 calls. But at about 16 calls no configuration tested keeps more than about two thirds (stochastic steps at most 0.48). So the missing-noise finding holds in the **few-call regime**. The order and variance-shape results do not depend on this.
- **Masking against uniform action noise.** E was repeated in full with actions replaced at random instead of hidden: the oracle grid, six new networks, every learned cell.
  - 0 differences in 1,118 oracle comparisons where the law is the same, and 0 in 280 for the three J-core networks.
  - They differ only when actions are revealed gradually with few steps (joint, plan_first, N up to about 12): 93 of 336 such comparisons differ, in both directions. The joint sampler shows a clear trade-off:

| Joint sampler, exact average step | Masking | Uniform |
| --- | --- | --- |
| impossible action orders, N = 2 | 0.20–0.27 | 0.03–0.15 |
| impossible action orders, N = 4 | 0.07–0.09 | 0.00 |
| plan TV, N = 2 | 0.29–0.50 | 0.55–0.81 |
| trained networks, J-core N = 4: impossible orders / plan TV | 0.095 / 0.327 | 0.005 / 0.437 |

  - A likely reason (not tested separately): under masking, several hidden actions can be revealed in the same step, each on its own, and never revised; under uniform noise every action can still change until the last step.
  - In plan_first, uniform noise is worse at N = 2 and 4 in every setting. A confirmation run with 10,000 fresh rows per cell settled moderate N: uniform has 1.3 points fewer impossible orders in J-no-anticipation and 0.6 in F-core, but 2.0 and 2.6 points more in J-core and open-loop, and at N = 4 it is worse everywhere (by 2.1–7.6 points). Where it has fewer, its plan frequencies are further from the law.
  - The uniform networks end with a 3–4% higher motion error, almost all at the noisiest levels. This is why H-E1 fails in 37 of 96 checks under uniform noise against 27 under masking (all 10 extra in the coarsest cells). Separately, H-E2 passes under uniform noise only because one masking seed fell just short of its threshold (0.0885 against 0.10); averaged over seeds the contrast is the same (0.128 against 0.118).
  - Every main finding holds under both. Advice: either noise is fine for samplers that decide each action in one step or draw the plan first, and for N ≥ 14 (joint) or 22 (plan_first); test both when revealing actions gradually with few steps.

**Figure E9. The joint sampler under both kinds of action noise.** Top: share of rows with an impossible action order. Bottom: plan error above what real rows give. Lines: exact B0; diamonds: trained networks. Blue masking, orange uniform. Source: E report, Figure E20 (file fig84).

![E joint sampler under masking and uniform noise](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig84_kernel_joint.png)
- **Law F against law J.** Sampler consistency did not depend on the law. J's extra lean on a decision-aligned block is small (0.12–0.19 nats SD).

> End of part 4 of 8. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-5-of-8.md
