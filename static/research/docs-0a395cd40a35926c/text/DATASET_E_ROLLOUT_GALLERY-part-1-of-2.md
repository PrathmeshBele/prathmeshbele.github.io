> Plain text version of "Dataset E: Rollout Animations", part 1 of 2. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ROLLOUT_GALLERY-part-2-of-2.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_ROLLOUT_GALLERY.html)

# Dataset E: Rollout Animations

**What this page is.** 60 short animations that play Dataset E rows back as robot episodes. They answer one question: *if we stopped the sampler part-way and used its current guess of the clean row, how would the robot move?* Each animation runs for about 10 seconds and loops.

**Settings shown:** **J-core**, the main case (the next action also leans towards how the arm is already prepared, and the arm prepares for the next action); **F-core**, the forward case (decide, then move); **J-no-anticipation**, the control (at the end of each action the arm moves to a neutral pose instead of preparing for the next one).
**Status:** made 11 December 2026 from stored call-by-call records, with no new sampling. They are illustrations only: no hypothesis was tested with them and they change no result.
**Related:** [Dataset E report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT-part-1-of-5.md) (§7 shows the still pictures of the same runs; §7.4 introduces these animations) · [final report on all experiments](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASETS_A_TO_D_DISCUSSION_BRIEF-part-1-of-8.md) · research log (entry `DOC-20261211-E-ROLLOUT-GIFS`).

---

## 1. What you are looking at

A Dataset E row already *is* a motion: for each of its 72 time steps it stores where the gripper is, how wide it is open, and where the object is. So a row can be played back step by step: the gripper traces its path, and the object moves when it is pushed, pulled or carried. **Nothing is simulated again**: the animation draws the numbers the sampler produced, exactly as they are.

**One panel, piece by piece:**
- **Black fingers:** the gripper. The gap between the fingers is how wide it is open.
- **Grey square:** the object. A dashed grey line is the object's path.
- **Star and yellow disc:** the goal.
- **Coloured path:** the gripper's path, coloured by the action being carried out at that moment. A **grey** path means that action is not settled yet (still hidden, or still possibly a random one). The first 8 steps, the approach from the home position, are always drawn grey, even when every action is settled.
- **Strip along the top:** the plan, four actions. The action being carried out is highlighted. A **?** means the action is still hidden (masking). Under uniform noise, **rand** marks the first call (t = 1), where every action is a pure random draw, and **name~** marks later calls, where the shown action may still be a random replacement.
- **Light dots** (in the panels that show a noise level): the noisy input the denoiser sees at that call. Blue dots are gripper positions, grey dots object positions. They are explained in full in §1.1 below.

### 1.1 The light dots in the background: where they come from and what they mean

**Where they come from.** A diffusion sampler does not work on a clean row. At every call it holds a **noisy row**, x_t, and hands it to the denoiser, which answers with its guess of the clean row (the coloured path in the same panel). The light dots are that noisy row: the exact input of that call, saved by the tracing job before the call ran, unpacked into positions and turned back from model units into table units. There is one blue dot for the gripper and one grey dot for the object at each of the 72 time steps. A few dots can fall outside the drawn area, which is fitted to most of them.

**The recipe for one dot.** For a real row noised to level t, each coordinate becomes

$$\text{dot} = m + \cos(\pi t/2)\,\big(\text{position} - m\big) + s\,\sin(\pi t/2)\,\varepsilon,\qquad \varepsilon \sim \mathcal N(0, 1),$$

where m and s are the dataset's average and spread for that coordinate. They are **the same for all 72 steps**: in J-core the average gripper position is about (3.15, 0.49) with spread about (0.67, 0.57), and the average object position about (3.43, 0.27) with spread about (0.51, 0.44). Read the recipe in two parts:
- **pull:** the true position is pulled towards the one average point, keeping a share cos(πt/2) of its distance;
- **jitter:** fresh random noise of size s · sin(πt/2) is added.

| Noise level t | 1 | 0.75 | 0.5 | 0.25 | 0 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| share of the distance from the average kept, cos(πt/2) | 0 | 0.38 | 0.71 | 0.92 | 1 |
| jitter as a share of the spread, sin(πt/2) | 1 | 0.92 | 0.71 | 0.38 | 0 |
| typical object jitter in J-core (0.47 × that share; 0.47 is the average of the two object spreads) | 0.47 | 0.44 | 0.33 | 0.18 | 0 |

**A small example.** Take an object position 1.0 to the right of the average at t = 0.5. Its dot sits on average 0.71 to the right of the average, plus a left-right jitter of typical size 0.51 × 0.71 ≈ 0.36 (the object's left-right spread is 0.51). At t = 0.25 the same point sits about 0.92 to the right, with jitter about 0.51 × 0.38 ≈ 0.19.

**What they mean, column by column.**
- **t = 1:** the pull keeps nothing, so the dots are **pure noise** spread around the dataset's average position. They say nothing about this row. Everything the denoiser draws here comes from what it learned, plus the actions already decided (in plan_seq the whole plan is fixed by then).
- **t = 0.75 and 0.5:** a blurred, **shrunken copy of the path** starts to show, still pulled towards the average and buried in jitter. This is why the dots are **not centred on the path**: they gather around the shrunken copy, not around the path itself.
- **t = 0.25:** the dots lie close to the path, but their jitter (about 0.18 for the object) is still about **36 times** the object's real step-to-step wiggle of 0.005. So at every call shown, the noisy input hides the fine motion noise completely.

**Why this matters for the findings.** The fine wiggle (Dataset E report §1.4: object steps of size 0.005) could only be read from the input once the jitter shrinks to about its size. On these coarse grids that never happens: even at the last call of plan_seq with 20 motion calls (t = 0.05) the object's jitter is about 0.47 × 0.08 ≈ 0.037, still about 7 times the wiggle, and at the last call of joint with 8 calls (t = 0.125) about 0.09. From there the last step jumps straight to the clean row and adds no noise. The exact sampler draws the wiggle anyway, because it samples from the true posterior; the mean step and the network can only return the average, which is smooth (Dataset E report §5.1 and §7.1).

**One caution.** The recipe above describes a *real* row noised forwards. Inside a sampler, x_t is the sampler's own running state, not a noised copy of its final row: at the first call (t = 1) it is the starting noise itself, before any row exists. For the exact sampler the state is spread exactly like real rows noised to level t, so the recipe describes it fully. The mean step and the network move their states with their own steps, so for them the recipe is only a guide; Dataset E report §7.1 (Figure E12) shows that one part of the state, the object's jitter while untouched, follows the exact sampler's until the last step. At t = 1 all arms receive the same starting noise, so the dots in the first column are identical in every row; later columns differ, because each arm moves its own state.

**One animation, piece by piece.** Most animations are a grid:
- **Columns** are moments inside one sampling run: the call's **clean estimate** at noise level t = 1, 0.75, 0.5 and 0.25, and on the right the **final row** the sampler returns. "Clean estimate at t = 0.5" means: the guess of the finished row that the denoiser makes at the call where half the noise is left. Playing it is the answer to "if we used the output at noise level 0.5, the robot would have moved like this".
- **Rows** are the samplers ("arms"), all started from **the same initial noise**:
  - **exact sampler (B3):** draws from the true posterior at every call, so its answers are always realistic episodes;
  - **exact mean step (B0):** the exact posterior *average*, which is what a network trained with squared error learns;
  - **trained network (mean, EMA weights):** the real network of the learned phase;
  - in the block_seg animations also **one exact Gaussian per call (B1).**
- The exact sampler draws its plan from its own random stream, so its plan usually differs from the other rows'.
- The scene (object start and goal) is part of each estimate too, so it can move a little between columns.

## 2. The five kinds, and what to look for

| Kind | File name | Sampler | Columns |
| :--- | :--- | :--- | :--- |
| A | `rollout_noise_levels_<setting>_row<r>.gif` | plan_seq, N = 20: the 4 actions are drawn first (calls 1–4), then the motion is denoised in 20 calls | calls 5, 10, 15, 20 of 24 (t = 1, 0.75, 0.5, 0.25), final row |
| B | `rollout_joint_<setting>_row<r>.gif` | joint, N = 8, masking: all tokens denoised together; actions are revealed as t falls | calls 1, 3, 5, 7 of 8 (t = 1, 0.75, 0.5, 0.25), final row |
| C | `rollout_joint_uniform_N8_<setting>_row<r>.gif` | joint, N = 8, uniform action noise: actions are never hidden; each is a random replacement with probability 1 − (1 − t)^γ, shown in each panel title | calls 1, 3, 5, 7 of 8, final row |
| D | `rollout_joint_uniform_N4_<setting>_row<r>.gif` | joint, N = 4, uniform action noise | calls 1, 2, 3, 4 of 4, final row |
| E | `rollout_block_seg_<setting>_row<r>.gif` | block_seg, N = 1: each block is finished in one call before the next action is drawn | final rows only, one panel per arm |

Each kind exists for the three settings (J-core, F-core, J-no-anticipation) and four traced rows (0–3): 5 × 3 × 4 = 60 animations, all below.

**What to look for:**
1. **Kind A: the plan is fixed, so the actions are the same in every column.** plan_seq draws all four actions before any motion call, so every motion call already knows the plan. Only the motion changes between columns, and it settles early: over rows 0–3 of J-core, the clean estimate's gripper position at t = 0.5 is on average 0.08–0.17 away from the final one, while the final path's size (its width or height, whichever is larger) is 2.2–2.9, so about 5% of it. At t = 1 the exact sampler's guess can still be 0.20–0.87 away.
2. **Kind A: smooth against wiggly.** The exact sampler's paths keep small wiggles in every column. The exact mean step and the network draw **straight, smooth segments** from the first call to the last, and they look almost the same as each other. This is the main finding of Dataset E in motion: the average step never puts the fine motion noise back (Dataset E report §5.1 and §6.3).
3. **Kind B: actions appear during the run.** Under masking the plan strip starts as "? ? ? ?", and paths stay grey until their action is revealed. Early estimates are guesses of a motion whose plan is not yet decided.
4. **Kinds C and D: actions can still change.** Under uniform noise no action is ever hidden: at the first call every action is a pure random draw ("rand"), from the second call each shows a name that may still be a random replacement ("name~"), and an action can switch before the last call. Compare with kind B to see the two ways of adding noise to an action (Dataset E report §9). Kind D has only 4 calls, so the jumps between columns are larger.
5. **Kind E: the order × anticipation error.** In block_seg the end of each block (the arm moving towards the next action's start) is finished before that next action is drawn. In J-core the exact mean step draws the **same plan, PUSH > REACH > REACH > REACH, in all four rows**: the plan collapse of the Dataset E report §5.3, where 95% of its 5,000 rows take that plan. The network also repeats one plan in all four rows (PUSH > REACH > REACH > GRASP). The exact sampler and B1 draw varied plans. B1's rows can look reasonable one at a time; its failure (52–70% impossible rows) shows only over many rows (Dataset E report, Figure E16). In J-no-anticipation there is nothing to anticipate, so this error is absent; the mean step's paths are still smooth.

**Caveats.** Four rows per setting are examples, not statistics; every number quoted above comes from the stored records or from the Dataset E report. The network rows use the seed-0 network with EMA weights. F-core and J-no-anticipation have one network each; the uniform kinds use the networks trained with uniform action noise.

## 3. How they were made

- **Records:** `scripts/run_dataset_e_trajectories.py` (cluster, CPU) stored, for 4 rows per cell, every call's noisy input, clean estimate and actions, under masking (`outputs/dataset_e/trajectories/`) and uniform noise (`--kernel uniform`, `outputs/dataset_e/trajectories_uniform/`). J-core and J-no-anticipation come from jobs 1230170 and 1241979; F-core was run later the same way.
- **Animations:** `visualization/animate_dataset_e_rollouts.py`, run locally:
  `python -m visualization.animate_dataset_e_rollouts --settings J-core J-no-anticipation F-core --rows 0 1 2 3`
- **Files:** `figures/dataset_e/rollout_*.gif`, each with an `.npz` of the rows it plays. Each animation has 72–84 frames (identical frames are merged) and plays for about 10.1 seconds.
- **Checks:** all 60 files present and open, none extra; frames inspected by eye for each kind; the script was reviewed twice by Gemini, and every finding was fixed.

---

## 4. The gallery

All 60 animations, grouped by kind, then by setting, then by row. On the website they load as you scroll.

### A. Plan first, then 20 motion calls (plan_seq, N = 20)

Rows: exact sampler B3, exact mean step B0, trained network mean.

#### A, J-core (main case: joint law, with anticipation)

![Plan first, then 20 motion calls, J-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-core_row0.gif)

*J-core, row 0 (file rollout_noise_levels_J-core_row0.gif)*

![Plan first, then 20 motion calls, J-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-core_row1.gif)

*J-core, row 1 (file rollout_noise_levels_J-core_row1.gif)*

![Plan first, then 20 motion calls, J-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-core_row2.gif)

*J-core, row 2 (file rollout_noise_levels_J-core_row2.gif)*

![Plan first, then 20 motion calls, J-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-core_row3.gif)

*J-core, row 3 (file rollout_noise_levels_J-core_row3.gif)*

#### A, F-core (forward law: decide, then move)

![Plan first, then 20 motion calls, F-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_F-core_row0.gif)

*F-core, row 0 (file rollout_noise_levels_F-core_row0.gif)*

![Plan first, then 20 motion calls, F-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_F-core_row1.gif)

*F-core, row 1 (file rollout_noise_levels_F-core_row1.gif)*

![Plan first, then 20 motion calls, F-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_F-core_row2.gif)

*F-core, row 2 (file rollout_noise_levels_F-core_row2.gif)*

![Plan first, then 20 motion calls, F-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_F-core_row3.gif)

*F-core, row 3 (file rollout_noise_levels_F-core_row3.gif)*

#### A, J-no-anticipation (control: transitions go to a neutral pose)

![Plan first, then 20 motion calls, J-no-anticipation, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-no-anticipation_row0.gif)

*J-no-anticipation, row 0 (file rollout_noise_levels_J-no-anticipation_row0.gif)*

![Plan first, then 20 motion calls, J-no-anticipation, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-no-anticipation_row1.gif)

*J-no-anticipation, row 1 (file rollout_noise_levels_J-no-anticipation_row1.gif)*

![Plan first, then 20 motion calls, J-no-anticipation, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-no-anticipation_row2.gif)

*J-no-anticipation, row 2 (file rollout_noise_levels_J-no-anticipation_row2.gif)*

![Plan first, then 20 motion calls, J-no-anticipation, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_noise_levels_J-no-anticipation_row3.gif)

*J-no-anticipation, row 3 (file rollout_noise_levels_J-no-anticipation_row3.gif)*

### B. Everything together, 8 calls, actions hidden (joint, N = 8, masking)

Rows: exact sampler B3, exact mean step B0, trained network mean.

#### B, J-core (main case: joint law, with anticipation)

![Everything together, 8 calls, actions hidden, J-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-core_row0.gif)

*J-core, row 0 (file rollout_joint_J-core_row0.gif)*

![Everything together, 8 calls, actions hidden, J-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-core_row1.gif)

*J-core, row 1 (file rollout_joint_J-core_row1.gif)*

![Everything together, 8 calls, actions hidden, J-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-core_row2.gif)

*J-core, row 2 (file rollout_joint_J-core_row2.gif)*

![Everything together, 8 calls, actions hidden, J-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-core_row3.gif)

*J-core, row 3 (file rollout_joint_J-core_row3.gif)*

#### B, F-core (forward law: decide, then move)

![Everything together, 8 calls, actions hidden, F-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_F-core_row0.gif)

*F-core, row 0 (file rollout_joint_F-core_row0.gif)*

![Everything together, 8 calls, actions hidden, F-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_F-core_row1.gif)

*F-core, row 1 (file rollout_joint_F-core_row1.gif)*

![Everything together, 8 calls, actions hidden, F-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_F-core_row2.gif)

*F-core, row 2 (file rollout_joint_F-core_row2.gif)*

![Everything together, 8 calls, actions hidden, F-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_F-core_row3.gif)

*F-core, row 3 (file rollout_joint_F-core_row3.gif)*

#### B, J-no-anticipation (control: transitions go to a neutral pose)

![Everything together, 8 calls, actions hidden, J-no-anticipation, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-no-anticipation_row0.gif)

*J-no-anticipation, row 0 (file rollout_joint_J-no-anticipation_row0.gif)*

![Everything together, 8 calls, actions hidden, J-no-anticipation, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-no-anticipation_row1.gif)

*J-no-anticipation, row 1 (file rollout_joint_J-no-anticipation_row1.gif)*

![Everything together, 8 calls, actions hidden, J-no-anticipation, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-no-anticipation_row2.gif)

*J-no-anticipation, row 2 (file rollout_joint_J-no-anticipation_row2.gif)*

![Everything together, 8 calls, actions hidden, J-no-anticipation, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_J-no-anticipation_row3.gif)

*J-no-anticipation, row 3 (file rollout_joint_J-no-anticipation_row3.gif)*

### C. Everything together, 8 calls, actions replaced by random ones (joint, N = 8, uniform)

Rows: exact sampler B3, exact mean step B0, trained network mean (a network trained with uniform action noise).

#### C, J-core (main case: joint law, with anticipation)

![Everything together, 8 calls, actions replaced by random ones, J-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-core_row0.gif)

*J-core, row 0 (file rollout_joint_uniform_N8_J-core_row0.gif)*

![Everything together, 8 calls, actions replaced by random ones, J-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-core_row1.gif)

*J-core, row 1 (file rollout_joint_uniform_N8_J-core_row1.gif)*

![Everything together, 8 calls, actions replaced by random ones, J-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-core_row2.gif)

*J-core, row 2 (file rollout_joint_uniform_N8_J-core_row2.gif)*

![Everything together, 8 calls, actions replaced by random ones, J-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-core_row3.gif)

*J-core, row 3 (file rollout_joint_uniform_N8_J-core_row3.gif)*

#### C, F-core (forward law: decide, then move)

![Everything together, 8 calls, actions replaced by random ones, F-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_F-core_row0.gif)

*F-core, row 0 (file rollout_joint_uniform_N8_F-core_row0.gif)*

![Everything together, 8 calls, actions replaced by random ones, F-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_F-core_row1.gif)

*F-core, row 1 (file rollout_joint_uniform_N8_F-core_row1.gif)*

![Everything together, 8 calls, actions replaced by random ones, F-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_F-core_row2.gif)

*F-core, row 2 (file rollout_joint_uniform_N8_F-core_row2.gif)*

![Everything together, 8 calls, actions replaced by random ones, F-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_F-core_row3.gif)

*F-core, row 3 (file rollout_joint_uniform_N8_F-core_row3.gif)*

#### C, J-no-anticipation (control: transitions go to a neutral pose)

![Everything together, 8 calls, actions replaced by random ones, J-no-anticipation, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-no-anticipation_row0.gif)

*J-no-anticipation, row 0 (file rollout_joint_uniform_N8_J-no-anticipation_row0.gif)*

![Everything together, 8 calls, actions replaced by random ones, J-no-anticipation, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-no-anticipation_row1.gif)

*J-no-anticipation, row 1 (file rollout_joint_uniform_N8_J-no-anticipation_row1.gif)*

![Everything together, 8 calls, actions replaced by random ones, J-no-anticipation, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-no-anticipation_row2.gif)

*J-no-anticipation, row 2 (file rollout_joint_uniform_N8_J-no-anticipation_row2.gif)*

![Everything together, 8 calls, actions replaced by random ones, J-no-anticipation, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N8_J-no-anticipation_row3.gif)

*J-no-anticipation, row 3 (file rollout_joint_uniform_N8_J-no-anticipation_row3.gif)*

### D. Everything together, 4 calls, actions replaced by random ones (joint, N = 4, uniform)

Rows: exact sampler B3, exact mean step B0, trained network mean (uniform network).

#### D, J-core (main case: joint law, with anticipation)

![Everything together, 4 calls, actions replaced by random ones, J-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-core_row0.gif)

*J-core, row 0 (file rollout_joint_uniform_N4_J-core_row0.gif)*

![Everything together, 4 calls, actions replaced by random ones, J-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-core_row1.gif)

*J-core, row 1 (file rollout_joint_uniform_N4_J-core_row1.gif)*

![Everything together, 4 calls, actions replaced by random ones, J-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-core_row2.gif)

*J-core, row 2 (file rollout_joint_uniform_N4_J-core_row2.gif)*

![Everything together, 4 calls, actions replaced by random ones, J-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-core_row3.gif)

*J-core, row 3 (file rollout_joint_uniform_N4_J-core_row3.gif)*

#### D, F-core (forward law: decide, then move)

![Everything together, 4 calls, actions replaced by random ones, F-core, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_F-core_row0.gif)

*F-core, row 0 (file rollout_joint_uniform_N4_F-core_row0.gif)*

![Everything together, 4 calls, actions replaced by random ones, F-core, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_F-core_row1.gif)

*F-core, row 1 (file rollout_joint_uniform_N4_F-core_row1.gif)*

![Everything together, 4 calls, actions replaced by random ones, F-core, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_F-core_row2.gif)

*F-core, row 2 (file rollout_joint_uniform_N4_F-core_row2.gif)*

![Everything together, 4 calls, actions replaced by random ones, F-core, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_F-core_row3.gif)

*F-core, row 3 (file rollout_joint_uniform_N4_F-core_row3.gif)*

#### D, J-no-anticipation (control: transitions go to a neutral pose)

![Everything together, 4 calls, actions replaced by random ones, J-no-anticipation, row 0](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-no-anticipation_row0.gif)

*J-no-anticipation, row 0 (file rollout_joint_uniform_N4_J-no-anticipation_row0.gif)*

![Everything together, 4 calls, actions replaced by random ones, J-no-anticipation, row 1](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-no-anticipation_row1.gif)

*J-no-anticipation, row 1 (file rollout_joint_uniform_N4_J-no-anticipation_row1.gif)*

![Everything together, 4 calls, actions replaced by random ones, J-no-anticipation, row 2](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-no-anticipation_row2.gif)

*J-no-anticipation, row 2 (file rollout_joint_uniform_N4_J-no-anticipation_row2.gif)*

![Everything together, 4 calls, actions replaced by random ones, J-no-anticipation, row 3](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/rollout_joint_uniform_N4_J-no-anticipation_row3.gif)

*J-no-anticipation, row 3 (file rollout_joint_uniform_N4_J-no-anticipation_row3.gif)*

### E. One block at a time, one call per block (block_seg, N = 1)

Panels: exact sampler B3, exact mean step B0, one exact Gaussian per call B1, trained network mean. Final rows only.

> End of part 1 of 2. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ROLLOUT_GALLERY-part-2-of-2.md
