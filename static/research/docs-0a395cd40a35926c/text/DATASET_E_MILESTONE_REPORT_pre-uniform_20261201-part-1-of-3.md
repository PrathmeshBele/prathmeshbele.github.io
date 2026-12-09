> Plain text version of "Dataset E: Action Plans with Amounts and Anticipatory Motion", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT_pre-uniform_20261201-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_MILESTONE_REPORT_pre-uniform_20261201.html)

# Dataset E: Action Plans with Amounts and Anticipatory Motion

**What this document is.** The story of Dataset E from start to end: what we built, why we built it, how each experiment worked, and what we learned. It is written to be read in order. Every number comes from a stored result file, and the code that produced it is linked where you would want to look.

**Status:** data, oracle phase and learned phase complete (23–29 November 2026). A problem statement for the next step is drafted and waits for the user ([problem statement](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_PROBLEM_STATEMENT.md)). §7 (denoising step by step) was added on 30 November from a small illustration job.
**Detailed companions:** this report is the readable whole. The full tables, every pre-registered rule and every audit detail are in three technical reports, which stay the reference for exact values: [data report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_DATA_REPORT.md), [oracle-phase report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md), [learned-phase report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_LEARNED_REPORT-part-1-of-2.md).
**Related:** [Dataset E specification](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md) · [Dataset D report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_MILESTONE_REPORT.md) · [Dataset C report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_C_MILESTONE_REPORT-part-1-of-3.md) · research log (entries tagged `-E-`).

> [!IMPORTANT]
> **One caveat applies to every sampler result here.** All of E's samplers take stochastic (DDPM-style) steps on an evenly spaced time grid. A later closed-form check (§8) found that this is the worst of the sampler configurations tested: a deterministic second-order sampler on a grid packed near the clean end keeps 94–99% of the motion noise at about 31 calls. So the main failure in this report is a **few-call** failure (about 16 network calls or fewer) **of this sampler configuration**, not a property of every diffusion sampler.

---

## 0. The short version

### Why this dataset exists

Datasets A–C kept finding one main error: a network trained with squared error predicts the *average* clean value, and a reverse step built on that average loses spread when only a few steps are taken. Dataset D set out to test this on decision-making trajectories, but its formulation did not match the question we cared about: it had binary outcomes, and its data were generated strictly forward in time. D was closed after its oracle phase.

Dataset E is the version that matches the question. Each row is a short **robot-arm episode on a table**: a plan of four discrete actions (REACH, PUSH, PULL, GRASP, PLACE), continuous **amounts** for each action (how far to push, how hard to grip, where to place), and the continuous **motion** of the gripper and the object. The two parts depend on each other in both directions:
- the actions depend on where the object is;
- the motion depends on the actions;
- at the end of each action the arm already **moves towards the starting pose of the next action** (it *anticipates* it);
- in the "joint" version of the data, the choice of the next action also depends on how the arm is already prepared.

Given the plan, every continuous quantity is Gaussian, and the choices are probit. So every probability we need can be computed **exactly**, and any generator, perfect or trained, can be scored against the truth.

E asks four questions:
1. Does a diffusion sampler keep the **fine motion noise** of real episodes, or does it smooth it away?
2. Does the **order** in which a sampler generates actions and motion matter? In particular, what goes wrong if the arm's anticipating motion is generated *before* the action it prepares for?
3. Does a network trained the usual way behave like the exact posterior-mean step, and do the standard **variance fixes** help?
4. Does it matter whether the data were generated forward in time (decide, then move) or jointly (plan and motion shape each other)?

### Quick reference

| Term | What it means here |
| :--- | :--- |
| **Episode, row** | One table-top episode: scene, 4 actions, 2 amounts per action, an 8-step approach and four 16-step motion segments. 4 discrete tokens and 372 numbers. |
| **Plan** | The 4 actions in order. A grammar (after GRASP only PLACE is allowed) leaves **142** possible plans. |
| **Anticipation** | The last 6 steps of each segment (the *transition*) move the arm to the next action's starting pose and gripper opening. |
| **Law F / law J** | F (forward): each action is chosen from the object's position, then the arm moves. J (joint): the choice also leans towards whatever the arm is already prepared for. One knob, β, turns F (β = 0) into J (β > 0). |
| **Settings** | J-core (main case), F-core, J-no-anticipation (control: transitions go to a neutral pose), open-loop (control: actions ignore the state). |
| **t, N, NFE** | Noise time (0 clean, 1 pure noise); reverse steps per stage; network calls per row (the fair cost measure). |
| **Oracle, rung** | A "perfect network" computed from the exact law. The rungs B0–B3 are different ways of using it (§3.3). **B0** is the exact posterior mean, which is what a squared-error network learns. |
| **Motion noise** | The step-to-step random wiggle of the arm and object, recovered exactly from a row and divided by the law's value. The law gives 1. |
| **Impossible / too smooth rows** | Rows whose whole-row log-density is below the law's 0.1% quantile (out of support, *oos*) or above its 99.9% quantile (too typical, *typ*). |
| **Plan TV** | Distance between the generated and true distributions of the 142 plans (0 = identical, 1 = disjoint). |
| **Floor** | The value that true law rows themselves give at the same row count. "At floor" means indistinguishable from the law. |

### What we found

1. **The posterior-mean step throws away almost all of the motion noise** [exact oracles, every sampler, every setting]. At 4 reverse steps B0 keeps about 5% of the law's step-to-step variance; at 32 steps about 26–28%. Every generated row is "too smooth": its log-density is 100–190 nats above typical law rows. The cause is plain Gaussian algebra (§5.1): the motion noise is tiny next to the data's overall scale, and a mean step only puts back the variance that the remaining noise level still covers.
2. **One exact Gaussian per step fixes it, except in one sampler order.** Drawing the clean estimate from the exact posterior's mean and covariance (rung B1) restores the motion noise to 0.997–1.006 of the law's wherever each call's posterior has one main mode (§5.4).
3. **Generating the anticipating motion before the action it prepares for breaks the plan** (the *order × anticipation* error, §5.3). In the segment-aligned block order with one step per block, the mean step collapses onto a single plan (95% of rows in J-core, plan TV 0.94), and even exact B1 puts 52–70% of rows out of support. No Gaussian step can fix it: the error belongs to the order. It shrinks with more steps and is absent in the control without anticipation.
4. **The standard variance fixes are the wrong shape for trajectories** (§5.5, §6.4). Adding independent noise to each coordinate (Improved-DDPM/SN-DPM-style diagonal, or Analytic-DPM's single variance) improves the action calibration but over-disperses the motion steps 9–339 times and makes **every** row impossible. Positions add up the steps, so independent per-coordinate noise becomes huge noise in the step increments.
5. **A trained network reproduces B0's failure wherever it is accurate** (§6.3). In the cells with enough calls, the network's mean keeps at most 0.48 of the motion noise and almost every row is too smooth. With only 1–2 calls per block its own error takes over instead: 0.4–1.5 times the law's motion noise, but as *wrong* motion (up to 51% impossible rows), not law-like motion. A per-call test traces this to a single high-noise call (§6.5).
6. **The order × anticipation error also appears in trained networks**, at full size with one step per block and at 39–77% of the oracle's size with two (§6.3). The control without anticipation stays clean, and a direct test finds no sign that the network *invents* anticipation where the law has none.
7. **Forward against joint data made no resolvable difference** in the settings tested (§5.2). The joint law's extra tilt on each block is small (0.12–0.19 nats SD).
8. **All four pre-registered learned-phase hypotheses fail as written**, each for a reason that is understood (§6.3). The directions mostly hold; the numeric rules were too blunt (H-E1), too tight (H-E2, H-FIX) or read a measure that reacts to something else (H-E4).

---

## 1. The data: a table-top episode we fully understand

The law is specified in the [spec](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-1-of-3.md) §2–§5 and generated by `datasets/dataset_e.py`; all parameters live in `configs/dataset_e_config.py`. The [data report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_DATA_REPORT.md) shows many more pictures.

### 1.1 One episode

![One J-core episode](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig50_episode_J-core_PUSH-PULL-GRASP-PLACE.png)

**Figure E1. One J-core episode.** Left: the 2D gripper path (light to dark over time), the object (dashed) and the goal region (yellow). Right: the gripper opening and the gripper position relative to the object over the 72 steps. Grey shading is the 8-step approach; blue shading marks the transitions, where the arm prepares for the next action.

A row is

$$S \to C_0 \to (A_1, U_1, C_1) \to (A_2, U_2, C_2) \to (A_3, U_3, C_3) \to (A_4, U_4, C_4),$$

where
- **S** (4 numbers) is the object's start position $q_0$ and the goal centre $g$;
- **C₀** is an 8-step approach from the home position towards the first action's starting pose (it already anticipates $A_1$);
- **A_h** is the h-th action, **U_h** its two amounts, and **C_h** its 16 motion steps. Each step records the gripper position $(p_x, p_y)$, the gripper opening $w$ and the object position $(q_x, q_y)$.

That is $4 + 8 \times 5 + 4 \times (2 + 16 \times 5) = 372$ numbers and 4 discrete tokens (`Layout` gives the packed order).

### 1.2 Actions and the grammar

| Action | Allowed when | What it does |
| :--- | :--- | :--- |
| REACH | not holding | move to a hover point near the object, no contact |
| PUSH | not holding | contact from the left, slide the object right |
| PULL | not holding | hook from the right, drag the object left |
| GRASP | not holding | close on the object; holding afterwards |
| PLACE | holding | carry the object to a location and release it |

After GRASP only PLACE is allowed (`grammar_ok`). Counting allowed 4-action plans: if $n_k$ is the number of allowed length-$k$ plans ending not holding and $h_k$ the number ending holding, then $n_k = 3 n_{k-1} + h_{k-1}$ and $h_k = n_{k-1}$, which gives 4, 13, 43 and **142** plans (`enumerate_plans`). 33 of them end while holding.

### 1.3 Amounts

Each action has two amounts (`_amounts`). With $\Delta_h = g_x - q_x$ and $\Upsilon_h = g_y - q_y$ the object's offset to the goal at decision $h$, and $\eta, \eta'$ independent standard normals:

| Action | first amount | second amount |
| :--- | :--- | :--- |
| REACH | hover offset x, $\mathcal N(-0.8, 0.15^2)$ | hover offset y, $\mathcal N(0.6, 0.15^2)$ |
| PUSH | distance $d = 0.2 + 0.8\,\Delta_h + 0.1\,\eta$ | lateral contact offset, $\mathcal N(0, 0.08^2)$ |
| PULL | distance $d = 0.2 - 0.8\,\Delta_h + 0.1\,\eta$ | lateral contact offset, $\mathcal N(0, 0.08^2)$ |
| GRASP | grip force $f \sim \mathcal N(1, 0.2^2)$ | lateral grasp offset, $\mathcal N(0, 0.05^2)$ |
| PLACE | location $\ell_x = g_x + 0.15\,\eta$ | location $\ell_y = g_y + 0.15\,\eta'$ |

Nothing is clipped, so given the plan every amount is a linear function of the state plus Gaussian noise.

### 1.4 Motion and anticipation

Each 16-step segment has three phases: **align** (steps 1–4, move to the action's contact pose), **act** (steps 5–10, carry it out) and **transition** (steps 11–16, move to the *next* action's starting pose). Each step updates the gripper velocity $v$, position $p$, opening $w$ and object position $q$ in this order (`_run_block`):

$$v \leftarrow (1-\gamma_d)\,v + \frac{k_t\,(p^*_t - p) + \sigma_f\,\varepsilon}{m_t}, \qquad p \leftarrow p + v, \qquad w \leftarrow w + \kappa_w\,(w^*_t - w) + \sigma_w\,\xi, \qquad q \leftarrow q + c_t\,v + \sigma_q\,\zeta,$$

with fresh standard normal noises $\varepsilon$ (2D), $\xi$ and $\zeta$ (2D) at every step. Here $p^*_t$ and $w^*_t$ are the phase's target pose and opening; $c_t = 1$ when the gripper is in contact (act phase of PUSH/PULL) or holding, else 0; $m_t$ is 1 free and 1.6 holding, with $k_t = k\,m_t$. The calibrated values are $k = 0.49$, $\gamma_d = 0.91$ (a double pole at 0.3: 97% of the distance in 4 steps, no overshoot), $\kappa_w = 0.35$, and noise scales $\sigma_f = 0.02$, $\sigma_w = 0.08$, $\sigma_q = 0.005$.

**Keep the noise scales in mind.** The object moves by $\sigma_q = 0.005$ per step when nothing touches it, against position values of order 1. This tiny, real randomness is what §5 and §6 are about.

**Anticipation.** During the transition of segment $h$ (and during the approach $C_0$), the targets are

$$(p^*, w^*) = \lambda \cdot \mathrm{prepose}(A_{h+1}, U_{h+1}, q^e) + (1-\lambda)\cdot\mathrm{neutral}(q^e),$$

where $q^e$ is the object position at the end of the act phase (`_transition_target`). The pre-poses relative to the object are: REACH at its hover point (open), PUSH at $(-0.3, \cdot)$ with $w = 0.6$, PULL at $(+0.3, \cdot)$ with $w = 0.4$, GRASP at $(0, \cdot)$ opened wide ($w = 1.2$), PLACE half-way to the place location with the grip closed. The neutral pose is 0.9 above the object. $\lambda = 1$ in every setting except J-no-anticipation ($\lambda = 0$).

So **segment $h$'s last six steps depend on $A_{h+1}$ and its amounts**: the motion "knows" the next action before that action's token. PUSH, PULL and GRASP sit only 0.3 apart in position; GRASP is at their midpoint, so only the opening tells a PUSH/PULL blend apart from a GRASP.

![Prepared arm by next action](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig53_readout.png)

**Figure E2. Where the arm is just before each decision, coloured by the action that follows** (val rows). With anticipation ($\lambda = 1$) there is one cluster per next action; without it ($\lambda = 0$) one cluster at the neutral pose. The closest pair of clusters (REACH–PUSH) is 7.5–7.8 standard deviations apart: distinct, but not trivially so.

### 1.5 How actions read the state

At each decision $h$ where the arm is not holding, every allowed action $k$ gets a utility (`utilities`):

$$V_k = b_k(\Delta_h, \Upsilon_h) - \frac{\beta}{2}\,\big\lVert r_h - m_k \big\rVert_W^2,$$

with base utilities $b_{\text{REACH}} = 0$, $b_{\text{PUSH}} = -0.3 + 2.5\Delta$, $b_{\text{PULL}} = -0.45 - 2.5\Delta$, $b_{\text{GRASP}} = -0.8 + 1.5\Upsilon$. The second term is the **prepared-arm term**: $r_h = (p_x - q_x,\ p_y - q_y,\ w)$ is the arm's pose relative to the object just before segment $h$, $m_k$ is action $k$'s nominal pre-pose, and $W = \mathrm{diag}(1/0.3^2, 1/0.3^2, 1/0.2^2)$. In words: push when the object is short of the goal, pull when it overshot, grasp when the goal is far up, reach when nothing is pressing; and with $\beta > 0$, lean towards whatever the arm is already set up for.

The action is the best utility after Gaussian noise, $A_h = \arg\max_k (V_k + \tau e_k)$ with $e_k \sim \mathcal N(0, 1)$ and sharpness $\tau = 0.15$. Its probability (a "probit" choice) is a one-dimensional integral, computed by quadrature in log space (`log_choice_probs`):

$$P(A_h = k \mid \cdot) = \int \phi(z) \prod_{j \neq k} \Phi\!\Big(\frac{V_k - V_j}{\tau} + z\Big)\,dz,$$

with $\phi$ and $\Phi$ the standard normal density and distribution function. One detail keeps every oracle exact: in the comparisons $V_k - V_j$ the quadratic $\lVert r_h \rVert_W^2$ cancels, so **each choice depends linearly on the continuous variables**.

### 1.6 Two laws, and exact sampling

Given a plan $a$, every continuous quantity is jointly Gaussian, $(S, U, X) \mid a \sim \mathcal N(\mu_a, \Sigma_a)$, because the dynamics, targets, contact and amounts are all linear given the plan. The full law, for both F and J, is

$$p(S, A = a, U, X) \;\propto\; \pi(a)\;\mathcal N\big(S, U, X;\ \mu_a, \Sigma_a\big) \prod_{h \text{ not holding}} P(A_h = a_h \mid \Delta_h, \Upsilon_h, r_h),$$

with $\pi$ uniform over the 142 plans.

- **Law F ($\beta = 0$): decide, then move.** The choice reads only the object's offset at the end of the previous act phase, which does not depend on later actions. So the law can be sampled forward in time (`sample_forward`): decide, draw the amounts, simulate the transition and the next segment. The anticipation is real in *token order* (the transition tokens come before $A_{h+1}$), but not in *generation* order.
- **Law J ($\beta > 0$): plan and motion shape each other.** Now the choice reads the prepared arm, which the transition moved towards that very choice. No forward simulator exists. E samples it by **exact rejection**: draw a plan uniformly, simulate the motion given the plan, draw the choice noises, and keep the row only if every argmax agrees with the plan (`acceptance_mask`). Acceptance is 4.5% in J-core.

β was calibrated by its **flip share**: the share of choices whose argmax changes when the prepared-arm term is removed. J-weak (β = 0.01) flips 13%, J-core (β = 0.056) 42%, J-strong (β = 0.562) 70%.

### 1.7 Settings used, and checks

Nine settings were generated (val 5,000; test 10,000; reference and holdout 200,000 rows each). The oracle and learned phases used the **lean four**: J-core, F-core, J-no-anticipation and open-loop.

![Actions by position](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig52_actions.png)

**Figure E3. Action shares by position and the most frequent plans, per setting.** F-core is task-driven (one plan, PUSH > GRASP > PLACE > REACH, makes up a quarter of the rows). Coupling spreads the plans out. J-no-anticipation's action mix differs too, because its neutral waiting pose is closer to some pre-poses than others; comparisons with it must condition on the plan.

Every pre-registered data check passed, apart from two understood exceptions recorded in the [data report](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_DATA_REPORT.md) §8. Forward sampling matches rejection sampling under F; recovered noises are standard normal (variance 0.997–1.002); contact displacement matches the commanded distance. The exceptions: J's scene noises are tilted by acceptance, as they must be; and one F-core plan-frequency check failed narrowly, because the reference probabilities of very rare plans are estimated, not exact.

---

## 2. How noise is added, and how a row is generated

### 2.1 Adding noise (the forward process)

Continuous values are first put in **model units**: each coordinate is centred and scaled by a fixed per-field mean and standard deviation (`Standardizer`). Write $x$ for the 372 standardised numbers, grouped into 77 continuous **tokens** (the scene, each approach step, each amount pair, each motion step). Every token $i$ can carry its own noise time $t_i$ (`noisy_observation`):

$$x_{t,i} = \alpha_{t_i}\, x_i + \sigma_{t_i}\, \varepsilon_i, \qquad \alpha_t = \cos\!\big(\tfrac{\pi t}{2}\big), \quad \sigma_t = \sin\!\big(\tfrac{\pi t}{2}\big), \quad \varepsilon_i \sim \mathcal N(0, I).$$

Action tokens are **masked**: at time $t$ an action is hidden with probability $1 - (1-t)^\gamma$ ($\gamma = 1$ unless stated).

![Forward noising](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig71_forward_noising.png)

**Figure E4. Forward noising of one J-core row.** Top: gripper (blue) and object (grey) positions; bottom: the gripper opening. Already at t = 0.25 the 0.005-sized object wiggle is buried, and by t = 0.5 the path's shape is hard to see; actions disappear one by one. (`fig71_forward_noising`)

### 2.2 The reverse step

A sampler goes from noise back to data in steps from time $t$ to an earlier time $s$. Every E sampler uses the same ancestral step (`reverse_step`): given an estimate $\hat x_0$ of the clean tokens,

$$x_s \sim \mathcal N\big(a_{t,s}\, x_t + b_{t,s}\, \hat x_0,\ c^2_{t,s}\, I\big), \qquad a_{t,s} = \frac{\alpha_{t|s}\sigma_s^2}{\sigma_t^2},\quad b_{t,s} = \frac{\alpha_s \sigma_{t|s}^2}{\sigma_t^2},\quad c^2_{t,s} = \frac{\sigma_{t|s}^2\sigma_s^2}{\sigma_t^2},$$

with $\alpha_{t|s} = \alpha_t/\alpha_s$ and $\sigma^2_{t|s} = \sigma_t^2 - \alpha^2_{t|s}\sigma_s^2$. At the last step ($s = 0$) the variance is zero and the step returns $\hat x_0$. A masked action that unmasks in the step takes a value drawn from the denoiser's action probabilities.

Different **rungs** (§3.3) and **arms** (§6) differ only in where $\hat x_0$ comes from: a posterior mean, or a draw from some distribution around it.

### 2.3 Five ways to generate a row

All samplers live in `SequenceSamplerE`; the same code runs the oracles and the network. H = 4 actions.

| Sampler | Order | Calls per row |
| :--- | :--- | ---: |
| **joint** (`_run_joint`) | all tokens at one noise time, N steps; actions unmask as $t$ falls | N |
| **plan_seq** (`_run_plan_seq`) | 4 calls with the motion fully noised, one action per call in order; then all motion over N steps | 4 + N |
| **plan_first** | all actions over N steps, then all motion over N steps | 2N |
| **block_seg** (segment-aligned, `block_stages`) | (S, C₀) over N steps; then for each h: $A_h$ in one call, then $(U_h, C_h)$ over N steps. **C_h's transition is drawn before $A_{h+1}$.** | 5N + 4 |
| **block_dec** (decision-aligned) | S over N steps; then for each h: $A_h$ in one call, then $(U_h$, the transition before $A_h$, act phase of $C_h)$ over N steps. **Each transition is drawn after the action it prepares for.** This is law F's own generating order. | 5N + 4 |

In the block samplers, finished blocks are given clean ($t = 0$) and later blocks pure noise ($t = 1$).

![Noise schedules](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig72_noise_schedules.png)

**Figure E5. What each sampler shows the denoiser at each call.** Each column is one call, each row a token; dark means noisy, light means clean. The bottom rows are the 4 action tokens (dark = masked). joint lowers every token together; plan_seq decides the four actions first; the block samplers finish one block at a time. block_seg and block_dec differ only in where the block boundaries sit: block_seg ends each block *after* the transition, so the transition is finished while the next action is still masked.

### 2.4 Why the order matters

Under law F the transition at the end of segment $h$ depends on $A_{h+1}$. A sampler that draws the transition first must, in effect, **guess** the next action: the transition's posterior is a *mixture* over the next action, with one mode per pre-pose. A mean step averages the modes; a single Gaussian step bridges them. block_dec avoids the guess by drawing the action first. This is the order × anticipation question of §5.3.

---

## 3. Exact oracles: a perfect network we can compute

The oracle is in `DatasetEOracle`. It follows the same call signature as the network, $(\hat x_0, p_{\text{act}}) = \text{denoiser}(x_t, a_t, t)$, so any sampler can run on it.

### 3.1 The posterior given one plan

Fix a plan $a$ that matches the revealed actions. The noisy tokens are a linear function of $x$ plus independent Gaussian noise, and $x \mid a$ is Gaussian, so $x \mid (x_t, a)$ without the choice factors is Gaussian too (`group_law`, `row_posterior`). Call it $\mathcal N(m_a, C_a)$.

The choice factors then **tilt** it. Each "action $k$ beats action $j$" event is $V_k - V_j + \tau(e_k - e_j) > 0$, which is linear in $(x, e)$ (`choice_constraints`). So

$$p(x \mid x_t, a) \;\propto\; \mathcal N(x;\ m_a, C_a)\; \Pr\big(L_a x + \tau\, D e > c_a \ \text{componentwise}\big),$$

an orthant probability of a Gaussian (3 constraints per free decision, up to 12 per row). It is computed by randomised quasi-Monte Carlo with the GHK method (`orthant_ghk`; 1,024 points meet the pre-registered precision). The tilted mean and covariance follow from Stein identities.

### 3.2 The mixture over plans

The oracle weighs every consistent plan by its evidence, the Gaussian likelihood of the noisy tokens times the tilt probability, and prunes plans more than 40 nats behind:

$$w_a(x_t) \;\propto\; \pi(a)\;\mathcal N\big(x_t;\ \text{its mean and covariance under } a\big)\; \Pr(\text{choices} \mid x_t, a), \qquad \mathbb E[x \mid x_t] = \sum_a w_a\, \mathbb E[x \mid x_t, a].$$

### 3.3 The ladder of rungs

| Rung | $\hat x_0$ used by the step |
| :--- | :--- |
| **B0** | the posterior mean $\mathbb E[x \mid x_t]$: what a squared-error network learns |
| **B1** | a draw from one Gaussian with the posterior's exact mean and covariance: the best any Gaussian covariance head could do |
| B1-diag / B1-iso / B1-adpm | B1 with its covariance replaced by its diagonal / one variance per row and noise group / Analytic-DPM's data-averaged scalar per call (§5.5) |
| **B2** | a plan drawn by its weight, then that plan's mean |
| **B2c** | a plan drawn by its weight, then a draw from that plan's (tilted) Gaussian |
| **B3** | an exact posterior sample: the sampler is exact at any N |

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_MILESTONE_REPORT_pre-uniform_20261201-part-2-of-3.md
