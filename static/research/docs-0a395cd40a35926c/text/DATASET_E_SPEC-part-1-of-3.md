> Plain text version of "Dataset E Specification: Action Plans with Amounts and Anticipatory Motion", part 1 of 3. [Next part](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-2-of-3.md) | [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_E_SPEC.html)

# Dataset E Specification: Action Plans with Amounts and Anticipatory Motion

**Status (updated 2026-11-28): v2, approved 2026-11-23 with the lean settings (§4). Phases 1–3 are complete (data, exact oracles, oracle-phase predictions and verdicts: `EXP-20261126-E-ORACLE`). Phase 4 was re-scoped to diagnosis on 2026-11-28 (`DEC-20261128-E-SCOPE`, §15). Its stage 1, the re-scoped step-4.0b oracle grid, is done (`EXP-20261128-E-STEP4B`: all seven predictions hold). The oracle-phase report is [`DATASET_E_ORACLE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_ORACLE_REPORT-part-1-of-2.md). The learned phase (§9, §10) waits for a GPU profile (submitted) and budget approval.** The rest of this header describes v2 as approved. v2 applies the independent review of v1 (log `REV-20261123-E-SPEC`) and the user's decision to build **two laws**: a forward law F and a joint law J (§3.6). Parameter values marked *(cal)* are provisional: Phase 1 calibrates them on the cluster against the targets in §5.4, on a calibration seed stream separate from every split, before any split is written. Successor to Dataset D ([`DATASET_D_MILESTONE_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_MILESTONE_REPORT.md)). Log entries: `WRAPUP-20261123-D`, `DOC-20261123-E-SPEC`, `DOC-20261123-E-SPEC-V1`, `REV-20261123-E-SPEC`, `DOC-20261123-E-SPEC-V2`. The changes from v1 are listed in §14.

User decisions (2026-11-23):
- actions depend on continuous variables;
- a vocabulary of 5 actions, each with continuous parameters (force, distance, location);
- the motion after an action is influenced by later actions and their amounts (A₁, C₁, A₂, C₂: C₁ depends on A₂ and U₂);
- **4 actions per episode**;
- a gripper-opening channel;
- the object position as its own channel;
- the name "Dataset E";
- **both a forward law (decide, then prepare) and a joint law (plan and motion shape each other); the joint law is the main interest** (after the review).

---

## 1. Question and positioning

> When discrete choices and continuous motion depend on each other in both directions, which samplers and denoisers keep the plan, the amounts and the motion consistent? Is it better to fix the plan first and then generate motion, or to let plan and motion evolve together? Which error dominates as a function of the number of denoising steps N and of when the action tokens resolve relative to the continuous tokens? Do the answers change when the data themselves are generated jointly (law J) rather than forward in time (law F)?

**Two laws, one family** (§3.6):
- **Law F (forward, β = 0).** At each decision point the actor picks the next action from the state, then its arm prepares for it. In generation time the decision comes first. The anticipation is real in *token order*: the action token sits after the motion that prepared for it, so a sampler that writes tokens in row order has to guess.
- **Law J (joint, β > 0).** The choice also depends on how the arm is already prepared, and the arm prepares for the action that is chosen. No forward simulator exists: plan and motion are selected together, like a planner scoring whole plans by how well the motion fits. Every token affects every other token.
- β = 0 turns J into F exactly, so the two laws differ in one knob and share all code, oracles and metrics.

**Positioning** (from `docs/claude_deep_research.md`, `docs/Neon_deep_research.md` and the source-checked `LIT-20261123-D-GAP`):
- **Known, and used as instruments, not findings:**
  - mean or Gaussian steps average modes at few steps (DDGAN);
  - the plug-in step loses variance (Analytic-DPM);
  - parallel discrete steps pay a factorisation error (Discrete Copula Diffusion);
  - with exact oracles, every sequential factorisation is exact.
- **Open, and targeted:**
  1. **Branch blending in hybrid decision sequences against exact oracles.** The Neon report: "whether coupling discrete event diffusion to continuous motion diffusion (as in HDP, Høeg et al., IEEE RA-L 2026) prevents post-decision branch blending at low NFE … remains untested against exact sequential oracles."
  2. **Ordering and NFE allocation in hybrid models**, including plan-first against co-evolving schedules. The Claude report found no theory and no matched-NFE benchmark. Hybrid models fix their schedules by hand (MiDi, Multiflow, JointDiff).
  3. **Calibration of discrete choices read from generated continuous context, against choice sharpness.** D confirmed the mechanism for binary outcomes.
  4. **Whether the causal structure of the data (forward vs joint) changes which sampler order is best.** Not found in the checked literature.
- **Nearest applied precedent:** Hybrid Diffusion for Simultaneous Symbolic and Continuous Planning (Høeg et al.; masked symbolic plan plus continuous trajectory, with independent noise levels). E is an exactly solvable version of that setting.

## 2. One row

A 2D tabletop episode with one gripper, one object and one goal region, in four action segments:

$$S \to C_0 \to (A_1, U_1, C_1) \to (A_2, U_2, C_2) \to (A_3, U_3, C_3) \to (A_4, U_4, C_4)$$

$C_0$ is an 8-step approach from home toward the pre-pose of $A_1$; it already anticipates $A_1$.

| Field | Type, shape | Content |
|:--|:--|:--|
| $S$ | float [4] | object start $q_0 = (q_{0x}, q_{0y})$, goal centre $g = (g_x, g_y)$ |
| $A$ | int [4] $\in \{0 \dots 4\}$ | actions: 0 REACH, 1 PUSH, 2 PULL, 3 GRASP, 4 PLACE |
| $U$ | float [4, 2] | amounts $u_h = (u_{h,1}, u_{h,2})$ of each action (§3.3) |
| $X_0$ | float [8, 5] | approach block $C_0$ |
| $X$ | float [4, 16, 5] | per step: gripper position $p_x, p_y$; gripper opening $w$; object position $q_x, q_y$ |

**Size per row:**
- Discrete: 4 tokens over 5 values.
- Continuous: $4 + 8 + 40 + 320 = 372$ numbers.

**Stored alongside each row** (exact, for scoring, never shown to models):
- base choice features $s_h = (\Delta_h, \Upsilon_h)$, [4, 2], float64;
- prepared-arm readout $r_h = (p_x - q_x, p_y - q_y, w)$ at the step before segment $h$ starts, [4, 3], float64 (stored under both laws; used by the choice only under J);
- log choice factors $\log P_{\text{probit}}(A_h = k \mid s_h, r_h)$, [4, 5], **float64 log-probabilities** computed by 1-D quadrature (§3.5). Under F these are the exact conditionals given the past through the decision point. Under J they are factors of the law, **not** its conditionals; the exact J conditionals come from the Phase-2 oracle;
- holding flag at each decision, [4] (1 means $A_h = \text{PLACE}$ is forced; its features are stored as NaN and its log factors as 0 for PLACE and $-\infty$ otherwise);
- plan index in $0 \dots 141$: the rank of $(A_1, A_2, A_3, A_4)$ among grammar-allowed plans in lexicographic order of action codes;
- law id (F or J) and $\beta$.

D stored its probit arguments the same way, and its spec warned that float32 probabilities round to 1 in the tails; hence float64 log values here.

## 3. How every quantity is generated

### 3.1 Scene (continuous)
- Gripper start: $p = (0, 0)$, velocity $0$, opening $w = 1$ (open).
- Object start: $q_0 \sim \mathcal{N}((3.0, 0.0), \operatorname{diag}(0.30^2, 0.20^2))$ *(cal)*.
- Goal: $g \sim \mathcal{N}((3.6, 0.8), \operatorname{diag}(0.50^2, 0.40^2))$ *(cal)*, independent of $q_0$.

So the goal is usually to the right of the object (push), sometimes to the left (pull; $P(\Delta_1 < 0) = \Phi(-0.6/0.583) \approx 0.15$), and usually above it (grasp and place).

### 3.2 Action vocabulary and grammar (discrete)

| Action | Allowed when | Meaning |
|:--|:--|:--|
| REACH | not holding | reposition the gripper to a hover point near the object without contact |
| PUSH | not holding | contact from the left, slide the object +x |
| PULL | not holding | hook from the right, drag the object −x |
| GRASP | not holding | close on the object; holding afterwards |
| PLACE | holding | carry the object to a location and release it; not holding afterwards |

- Not holding: 4 actions are allowed. Holding: only PLACE.
- Number of grammar-allowed 4-action plans: **142** (recursion $n_k = 3n_{k-1} + h_{k-1}$, $h_k = n_{k-1}$; the totals $n_k + h_k$ are 4, 13, 43, 142; 1,549 at $H = 6$). 33 of the 142 end while holding.
- Each not-holding decision has 4 allowed actions, so 3 argmax constraints; at most 12 per row.

### 3.3 Amounts (continuous, linear in the state)

$\Delta_h = g_x - q_x$ and $\Upsilon_h = g_y - q_y$ are the object's offset from the goal at decision point $h$ (§3.5).

| Action | $u_{h,1}$ | $u_{h,2}$ |
|:--|:--|:--|
| REACH | hover offset $x \sim \mathcal{N}(-0.8, 0.15^2)$ | hover offset $y \sim \mathcal{N}(0.6, 0.15^2)$ |
| PUSH | distance $d = 0.2 + 0.8 \Delta_h + 0.10 \eta$ | lateral contact offset $\sim \mathcal{N}(0, 0.08^2)$ |
| PULL | distance $d = 0.2 - 0.8 \Delta_h + 0.10 \eta$ | lateral contact offset $\sim \mathcal{N}(0, 0.08^2)$ |
| GRASP | grip force $f \sim \mathcal{N}(1.0, 0.20^2)$ | lateral grasp offset $\sim \mathcal{N}(0, 0.05^2)$ |
| PLACE | location $\ell_x = g_x + 0.15 \eta$ | location $\ell_y = g_y + 0.15 \eta'$ |

- $\eta$ and $\eta'$ are independent $\mathcal{N}(0, 1)$ noises. All coefficients are *(cal)*. Nothing is clipped, so every quantity stays linear-Gaussian given the plan.
- In the **open-loop** and **independent** settings (§4) the amounts do not read the state: PUSH and PULL distances are drawn from $\mathcal{N}(m_d, s_d^2)$ with $m_d, s_d$ equal to the mean and SD of the core PUSH distance in the calibration stream. This keeps "actions ignore the motion" true for the amount tokens and avoids negative distances (§5.4 T6).

### 3.4 Motion within a segment (continuous, linear-Gaussian given the plan)

**Phases of each 16-step segment $h$** (steps numbered 1–16):
- **align** (steps 1–4): no contact; the target is $A_h$'s contact pose: $q^s + (-r, u_{h,2})$ for PUSH, $q^s + (+r, u_{h,2})$ for PULL, $q^s + (0, u_{h,2})$ for GRASP, and the execute target itself for REACH and PLACE;
- **act** (steps 5–10): contact on for PUSH and PULL; the execute targets below;
- **transition** (steps 11–16): prepares the next action (the anticipation).

Here $r = 0.3$ is the contact radius, $q^s$ is the object position after the last step of the previous block (step 16 of segment $h - 1$, or step 8 of $C_0$), and $q^e$ is the object position after step 10 of segment $h$.

**Per-step update**, in this order, for step $t$ with the phase values $p^*_t, w^*_t, c_t, m_t$ of that step, and independent standard normal noises $\varepsilon$ (2D), $\xi$ and $\zeta$ (2D):
1. $v \leftarrow (1 - \gamma_d) v + (k_t (p^*_t - p) + \sigma_f \varepsilon) / m_t$
2. $p \leftarrow p + v$ (so the gripper displacement of the step is $\Delta p = v$)
3. $w \leftarrow w + \kappa_w (w^*_t - w) + \sigma_w \xi$
4. $q \leftarrow q + c_t \Delta p + \sigma_q \zeta$

The recorded $X$ is $(p, w, q)$ after each step.

**Contact and holding by step index** (never by position, so the law stays Gaussian given the plan):
- $c_t = 1$ in the act steps 5–10 of PUSH and PULL, and at every step while holding; otherwise 0.
- Holding starts at step 11 of a GRASP segment (its transition carries the object toward the PLACE pre-pose) and ends after step 10 of the PLACE segment (released from step 11).
- $m_t = 1.0$ free and $1.6$ while holding, and **$k_t = k \cdot m_t$**, so the poles of the gripper dynamics do not change with the load; the load only scales the force noise ($\sigma_f / m_t$). This deliberately drops D's slower holding dynamics, so target T4 holds in both regimes.

**Parameters** *(cal)*:
- $k, \gamma_d$: chosen by the deterministic recursion to meet T4 (§5.4). Reference point: a double pole at $\rho = 0.3$ gives $\gamma_d = 1 - \rho^2 = 0.91$ and $k = (2 - 2\rho - \gamma_d) = 0.49$. By hand recursion from rest this covers 49%, 78%, 92%, 97% of the distance after steps 1–4, with no overshoot. The Phase-1 tests recompute it. v1's $k = 0.15, \gamma_d = 0.40$ overshot by 11% (free) and reached 78.6% in 6 steps while holding (review, finding 9).
- $\kappa_w = 0.35$ (covers 92.5% of the opening gap in 6 steps);
- $\sigma_f = 0.02, \sigma_w = 0.01, \sigma_q = 0.005$, to be set by T3. $\sigma_q$ keeps the object channel non-degenerate while the object rests.

**Execute targets $(p^*, w^*)$** for steps 1–10 (align uses the contact pose above for $p^*$, and the same $w^*$):

| $A_h$ | $p^*$ (act) | $w^*$ |
|:--|:--|:--|
| REACH | $q^s + (u_{h,1}, u_{h,2})$ | 1.0 |
| PUSH | $(q^s_x - r + d, q^s_y + u_{h,2})$ | 0.6 |
| PULL | $(q^s_x + r - d, q^s_y + u_{h,2})$ | 0.4 |
| GRASP | $(q^s_x, q^s_y + u_{h,2})$ | $w_{\text{grip}} = 0.2 - 0.1 (f - 1)$ |
| PLACE | $(\ell_x, \ell_y)$ | $w_{\text{grip}}$ of the current hold (closed) |

During align, GRASP keeps its pre-shape $w^* = 1.2$ (open wide) and closes to $w_{\text{grip}}$ only in act; every other action uses the same $w^*$ in align and act.

"Closed" always means $w_{\text{grip}}$ of the GRASP that started the hold. The release at the end of PLACE is the holding flag turning off from step 11; the opening then follows the transition's pre-shape.

**Transition targets: the anticipation.** For steps 11–16 of segment $h$ (and for all 8 steps of $C_0$, with $q^e = q_0$ and $A_{h+1} = A_1$):

$$p^*, w^* = \lambda \cdot \operatorname{prepose}(A_{h+1}, u_{h+1}, q^e) + (1 - \lambda) \cdot \operatorname{neutral}(q^e)$$

| Next action | Pre-pose $p^*$ | Pre-shape $w^*$ |
|:--|:--|:--|
| REACH | $q^e + (u_{h+1,1}, u_{h+1,2})$ (its hover point) | 1.0 |
| PUSH | $q^e + (-r, u_{h+1,2})$ | 0.6 |
| PULL | $q^e + (+r, u_{h+1,2})$ | 0.4 |
| GRASP | $q^e + (0, u_{h+1,2})$ | 1.2 (open wide) |
| PLACE | $q^e + 0.5 (\ell_{h+1} - q^e)$ (start carrying) | $w_{\text{grip}}$ (closed) |
| neutral | $q^e + (0, 0.9)$ (lift clear) | 1.0, or $w_{\text{grip}}$ if holding |

- The neutral pose is distinct from every pre-pose (v1's neutral equalled the REACH pre-pose; review finding 8c).
- After the last segment the transition target is neutral.
- **$C_h$ depends on $A_{h+1}$ and on $u_{h+1}$** (REACH, PUSH, PULL, GRASP through the pose; PLACE through $\ell$). The GRASP pre-shape does not depend on $f$.
- **Separation of nominal pre-poses** ($u$ at its mean, relative to the object): PUSH–GRASP 0.3 and PULL–GRASP 0.3 in position; PUSH–PULL 0.6; REACH–PUSH 0.78; REACH–GRASP 1.0; REACH–PULL 1.25. The openings differ by 0.2–0.8. GRASP's position is the midpoint of PUSH and PULL, so only the opening separates a PUSH/PULL blend from GRASP; every metric therefore uses $(p - q, w)$ jointly (§8).
- $\lambda = 1$ in the core settings; $\lambda = 0$ removes the anticipation (every transition goes to neutral).

### 3.5 How actions depend on the continuous state (discrete $\leftarrow$ continuous)

- **Decision point $h$.** The base features are read at the end of the act phase of segment $h - 1$ (after step 10; from the scene for $h = 1$): $\Delta_h = g_x - q_x$, $\Upsilon_h = g_y - q_y$.
- **Prepared-arm readout** $r_h = (p_x - q_x, p_y - q_y, w)$ after the last step before segment $h$ (step 16 of segment $h - 1$, or step 8 of $C_0$). With $\lambda > 0$ it depends on $A_h$ through the transition.
- **Utilities** of the allowed actions *(cal)*:

$$V_k = b_k(\Delta_h, \Upsilon_h) - \frac{\beta}{2} \lVert r_h - m_k \rVert_W^2,$$

  with base utilities $b_{\text{REACH}} = 0$, $b_{\text{PUSH}} = -0.3 + 2.5 \Delta$, $b_{\text{PULL}} = -0.6 - 2.5 \Delta$, $b_{\text{GRASP}} = -0.8 + 1.5 \Upsilon$; $m_k$ the nominal pre-pose and pre-shape of action $k$ ($u$ at its mean, as offsets from the object); and $W = \operatorname{diag}(1/s_p^2, 1/s_p^2, 1/s_w^2)$ with scales $s_p, s_w$ *(cal)*.
  - The proximity term says: an action is more attractive when the arm is already prepared for it.
  - In the comparisons that decide the argmax, the term $\lVert r_h \rVert_W^2$ is common to all actions and cancels, so the choice depends on $\beta m_k^\top W r_h - (\beta/2) m_k^\top W m_k$, which is **linear in the continuous variables**. Every oracle stays exact.
- **Choice:** $A_h = \arg\max$ over allowed actions of $V_k + \tau e_k$, with $e_k \sim \mathcal{N}(0, 1)$ independent. $\tau$ is the choice sharpness. While holding, $A_h = \text{PLACE}$.
- **Choice factors:** $P(A_h = k \mid s_h, r_h) = \int \phi(z) \prod_{j \ne k, \text{ allowed}} \Phi((V_k - V_j)/\tau + z)\,dz$, computed by 1-D quadrature in log space (relative error $\le 10^{-8}$ against a refined rule, checked in the tests). No Monte Carlo enters the stored values (review finding 7).
- **Reading:** push when the object is short of the goal, pull when it overshot, grasp when the goal is far in $y$, reach when nothing is pressing; under J, also lean toward whatever the arm is set up for.

### 3.6 The two laws and exact sampling

For plan $a$, given $a$ every continuous quantity is jointly Gaussian, $(S, U, X) \mid a \sim \mathcal{N}(\mu_a, \Sigma_a)$, because the dynamics, targets, contact, holding and amounts are linear given $a$ and nothing is clipped. Every coordinate receives fresh noise at every step, so $\Sigma_a$ is non-singular. The joint law, for both F and J, is

$$p(S, A = a, U, X) \propto \pi(a) \cdot \mathcal{N}(S, U, X; \mu_a, \Sigma_a) \cdot \prod_{h \text{ not holding}} P(A_h = a_h \mid s_h, r_h),$$

with $\pi$ uniform over the 142 grammar-allowed plans.

**Law F ($\beta = 0$): a forward process.** With $\beta = 0$ the choice reads only $s_h$, taken at step 10, and nothing before step 10 of segment $h - 1$ depends on $A_h$ or $u_h$ (only the transition steps 11–16 and $C_0$ do). Ordering the quantities as $S, A_1, u_1, C_0, \text{act}_1, A_2, u_2, \text{trans}_1, \text{act}_2, \dots$, every factor is a normalised conditional on earlier quantities. Integrating backwards, the sum over plans of $Z_a = \int N_a \prod P$ equals 1, so the law equals ancestral sampling in that order.
- **Generation:** exact ancestral sampling (decide at step 10, draw the amounts, then simulate the transition and the next segment). Acceptance is 1.
- Rejection from $\pi$ would accept exactly $1/142 \approx 0.70\%$ of proposals, for every $\tau$ and every *(cal)* value (review finding 1); it stays only as an exactness test.
- The stored choice factors are the exact conditionals $P(A_h \mid \text{everything up to step 10 of segment } h - 1)$.
- In token order the transition $C_{h-1}[11:16]$ comes before $A_h$ and depends on it: a token-order sampler must anticipate. A **decision-aligned** order (§7) follows the generating order.

**Law J ($\beta > 0$): a joint law.** With $\beta > 0$ and $\lambda > 0$ the factor for $A_h$ reads $r_h$, which the transition moved toward $A_h$'s pre-pose. There is no forward simulator: the arm prepares for the action, and the action follows the arm.
- **Generation, exact rejection:**
  1. draw $a \sim \pi$;
  2. simulate $(S, U, X)$ forward from the linear system given $a$ (given the plan, the simulation is forward);
  3. draw the utility noises $e$;
  4. accept the row if the argmax at every not-holding decision equals $a_h$.
- The accepted rows follow the law exactly. The acceptance rate is $\sum_a \pi(a) Z_a$. It is no longer fixed at $1/142$, rising with $\beta$ because each plan's arm favours its own actions. It is reported by the audit, with target $\ge 1\%$ (§5.4 T5).
- The stored factors are not conditionals of J. In every block order, the conditional of a block given its past is tilted by the future factors, so no order makes the per-block conditionals Gaussian. This is the "everything affects everything" case.
- **Controls inside the family:** J with $\beta = 0$ is F; J with $\lambda = 0$ is again a forward process ($r_h$ no longer depends on $A_h$), with extra choice noise from the arm's random position.

No orthant probability is needed to generate data under either law. Orthant probabilities are needed only for the oracles (§6).

## 4. Settings

| Setting | Law | $H$ | $\lambda$ | $\tau$ | $\beta$ | Choice and amounts read the state | Purpose |
|:--|:--|:--|:--|:--|:--|:--|:--|
| F-core | F | 4 | 1 | $\tau_0$ | 0 | yes | forward, full anticipation |
| J-core | J | 4 | 1 | $\tau_0$ | $\beta_0$ | yes | joint, full two-way coupling |
| J-sharp | J | 4 | 1 | $0.3 \tau_0$ | $\beta_0$ | yes | choice sharpness under J |
| J-soft | J | 4 | 1 | $2 \tau_0$ | $\beta_0$ | yes | choice sharpness under J |
| J-no-anticipation | J | 4 | 0 | $\tau_0$ | $\beta_0$ | yes | J structure without anticipation (forward again) |
| J-weak | J | 4 | 1 | $\tau_0$ | $\beta_w$ | yes | weak extreme of the coupling: barely joint |
| J-strong | J | 4 | 1 | $\tau_0$ | $\beta_s$ | yes | strong extreme: the prepared arm dominates the choice |
| open-loop | F = J | 4 | 1 | — | — | no: uniform over allowed actions; state-free amounts (§3.3) | actions ignore the motion |
| independent | F = J | 4 | 0 | — | — | no | the only coupling left is the current action setting its own motion |
| long *(contingent)* | F, J | 6 | 1 | $\tau_0$ | $0, \beta_0$ | yes | horizon (1,549 plans) |

- $\tau_0 = 0.5$ and $\beta_0, \beta_w, \beta_s$ are *(cal)*; sharp and soft follow $\tau_0$ by the factors above (v1 fixed them at 0.15 and 1.0).
- **Coupling sweep at fixed $\lambda = 1, \tau_0$:** F-core ($\beta = 0$) $\to$ J-weak ($\beta_w$) $\to$ J-core ($\beta_0$) $\to$ J-strong ($\beta_s$). The $\beta$ values are set by the flip share of target T7 (§5.4), so the sweep reads as "how much of the choice the prepared arm decides": 0%, 10–20%, 30–50%, 60–80%.
- **Lean set (user decision 2026-11-23):** J is the main interest, so F keeps only F-core, the $\beta = 0$ end of the coupling sweep and the correctness reference. F-sharp, F-soft and F-no-anticipation are dropped; the same code can generate them later.
- Open-loop has no choice factors, so F and J coincide there; the same holds for independent.
- "independent" replaces v1's "null", which collided with the gate's "null trials" and wrongly said "no coupling either way".

## 5. Dataset size, splits and audit

### 5.1 Splits per setting

| Split | Rows | Use |
|:--|:--|:--|
| train | streamed from the exact sampler on a dedicated seed stream; a 1,000,000-row cache is optional | training |
| val | 5,000 | monitoring |
| test | 10,000 | final checks |
| ref | 200,000 | reference values for every metric |
| holdout | 200,000 | all tuning (never test) |

### 5.2 Storage and seeds
- About 1.6 KB per row (372 float32 numbers, plus the float64 features and log factors), so about 0.65 GB for ref plus holdout per setting, about 5.9 GB for the nine settings.
- **Device.** Generation is batched PyTorch with a `device` argument. Rejection under J is embarrassingly parallel: millions of proposals are simulated as one batch of 72 sequential linear steps, then filtered. It runs on a cluster GPU when the acceptance or the row count makes CPU slow. The device, dtype and torch version used for each split are recorded in its metadata, because the same seed gives different draws on CPU and GPU. Each split is generated on one fixed device and is never regenerated on another. Tests check the law, not bitwise equality across devices.
- Large splits stay on the cluster. Only val, test and audit summaries are pulled.
- Independent seeds per split, plus a calibration stream, a stats stream and a floor stream, as in D. Under J, the rejection proposals of each split use that split's stream.
- Standardisation is per channel, from the stats stream.

### 5.3 Audit (written before any model, like D's)
- Action frequencies overall and by position; plan frequencies.
- Under F: plan frequencies against exact plan probabilities from ancestral enumeration (a test, not only an audit line).
- Ancestral F against rejection-from-π F on the same law (distribution test).
- Amount distributions per action; share of negative PUSH and PULL distances per setting.
- Pre-pose separation in Mahalanobis SD units on (p − q, w) at step 16.
- Share of choices with max probability < 0.9.
- Under J: rejection acceptance rate; share of decisions whose argmax would change if the proximity term were removed (same e).
- Exact log-density checks on the Gaussian part.
- Contact consistency: object displacement in the act phase against the push or pull distance; final object position against the law's conditional expectation given ℓ (the object ends near ℓ minus the grasp offset, not at ℓ).
- **A printout of 8 real sample rows** (S, A, U, a few steps of X, features, log factors) per setting.
- **One episode figure per plan type**, where a plan type is the action multiset pattern of the plan (for example PUSH-REACH-REACH-REACH, GRASP-PLACE-…); each figure shows the gripper path, the object path, the opening over time, the goal and the segment boundaries.

> End of part 1 of 3. Next part: https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_E_SPEC-part-2-of-3.md
