> Plain text version of "GO 0 for the 16 Dec meeting: digest, three figures, and two checks", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/PHASE3_0_MEETING_PACK.html)

# GO 0 for the 16 Dec meeting: digest, three figures, and two checks

Everything here comes from saved Phase 3.0 outputs. No new run used a GPU or trained anything. The full story, with methods and limits, is [`docs/PHASE3_0_REPORT.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_0_REPORT-part-1-of-2.md). The Phase 3.1 budget request is on its own page, [`docs/PHASE3_1_BUDGET_REQUEST.md`](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/PHASE3_1_BUDGET_REQUEST.md).

## Digest

1. **Verdicts.** 7 of the 8 binding verdicts are GO:
   - Can: DP-DDIM-lead and FM-Euler-u, in both abs and native.
   - Square: both arms in abs, and FM-Euler-u in native.
   - Square native DP-DDIM-lead is UNCLEAR.

   This puts us in branch (b): a capped Phase 3.1 on Can with Diffusion Policy. A GO can be trusted; a NO-GO would have been weak, because the estimator's gate was waived.
2. **What GO 0 measures, and what it doesn't.** GO 0 is a closed-form prediction that assumes a perfect network: the exact posterior mean of a Gaussian conditional law. It gives the share of the demonstrations' fine step-to-step variance a sampler keeps, compared with structure-free motion at the data's own scale. It is a predicted loss, not a measured cost. Trained policies and downstream effects are what 3.1 tests.
3. **In abs, most of the loss is the schedule's noise floor.**
   - Even at 100 calls, DP-DDIM-lead keeps only 0.48 (Can) and 0.52 (Square). The cause is DP's smallest noise level, about 0.025 in model units, which is larger than the tiny step-to-step changes of absolute targets.
   - Running 8–16 calls instead of 100 costs a further factor of 0.62–0.74.
   - Lowering the floor alone makes 8–16 calls worse, not better (exploratory, below).
4. **In native, the excess loss comes from the time grid.**
   - DP's native loss is near the line: pooled E 0.86–0.93 at 8–16 calls.
   - The native GOs rest on phase-0 position cells: E 0.74–0.77 for DDIM, and 0.55–0.77 for flow Euler.
   - Quadratic and Karras grids remove the excess (E 0.92–1.06; binding warnings), so they must be competitors in 3.1.
5. **What the anticipation analysis (report §8) means.**
   - Before contact, the demos' actions already shift with time-to-contact.
   - But "soon" and "not yet" leave a gap in at most 5.1% of queries at any lead with at least 30 queries, and in 0–1.2% pooled over leads.
   - So anticipation here is a timing shift within one mode. Dataset E's bridging failure has little room to appear on Can and Square.

---

## Figure 1. Excess ratio against calls, abs and native side by side

![E_N of DP-DDIM-lead and FM-Euler-u against network calls](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/excess_tier_a.png)

**How to read it.**
- E_N = 1 means the sampler loses the fine detail no faster than structure-free motion at the data's scale. Below 1 it loses more.
- A verdict cell is UNDER when the simultaneous upper bounds of both E and R are below 0.8 (the grey line). An arm is GO if any verdict cell at one of its deployed N is UNDER.
- Filled markers are UNDER cells; hollow markers are deployed N whose cell is not UNDER.
- Solid lines pool both phases; dashed lines are phase 0 only. Rotation cells are not drawn.
- The shaded band is the pooled cell's pointwise 95% half-sample interval. It is not the UNDER test: that uses the simultaneous upper bounds, which are wider, so a band below 0.8 does not by itself make a cell UNDER.

**What it shows.**
- **abs:** both arms sit far below the line at every deployed N, in both phases.
  - DP-DDIM-lead: E 0.40–0.45 pooled, 0.34–0.44 in phase 0.
  - FM-Euler-u: E 0.07–0.17 pooled, 0.03–0.14 in phase 0.
- **native:** DP-DDIM-lead's pooled line sits above 0.8 at every deployed N (E 0.86–0.93). Flow Euler's pooled line starts below it on Can (E 0.76 at 4 calls) but is not UNDER there, and it is above 0.8 on Square (0.81–0.89).
  - The native GOs come from the phase-0 position cells: on Can at 8 and 10 calls for DDIM (E 0.745, 0.771), and at 4 and 10 calls for flow Euler (E 0.55, 0.77); on Square, at 4 calls for flow Euler (E 0.58).
  - On Square, DDIM's phase-0 cell at 8 calls has E 0.77 and simultaneous upper bounds just under the line (E 0.7999, R 0.56). It is still UNCLEAR, because one sensitivity member (the doubled bandwidth) is not UNDER and the stability guard fails. At 10 calls its upper bound crosses the line (0.82). Hence the arm is UNCLEAR.

**Numbers:**
- every plotted value, with each verdict cell's class: `excess_tier_a.csv` and `.npz`;
- drawn by `excess_figure`.

---

## Figure 2. Where the abs loss comes from: noise floor against few steps

![R_100 and F_N at the verdict N, by action space and normaliser](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/loss_decomposition.png)

**How to read it.**
- Blue: **R_100**, the share kept at 100 calls. For DP-DDIM-lead that is the most its schedule allows.
- Orange: **F_N = R_N / R_100**, the further share kept when running N calls instead of 100.
- The total share kept is R_N = R_100 × F_N. The z-score bars are report-only.

**Primary cell** (position, first differences, executed steps, pooled phases):

| Arm, task | abs (DP normaliser) | native (DP normaliser) | abs (z-scores) |
|:--|:--|:--|:--|
| DP-DDIM-lead, Can | R_100 0.48; F 0.62 / 0.63 / 0.74 | R_100 0.94; F 0.67 / 0.70 / 0.82 | R_100 0.72; F 0.54 / 0.58 / 0.71 |
| DP-DDIM-lead, Square | R_100 0.52; F 0.62 / 0.63 / 0.73 | R_100 0.94; F 0.66 / 0.69 / 0.82 | R_100 0.76; F 0.51 / 0.54 / 0.69 |
| FM-Euler-u, Can | R_100 0.69; F 0.05 / 0.18 | R_100 0.95; F 0.36 / 0.67 | R_100 0.84; F 0.12 / 0.35 |
| FM-Euler-u, Square | R_100 0.74; F 0.04 / 0.16 | R_100 0.95; F 0.35 / 0.67 | R_100 0.86; F 0.10 / 0.34 |

F is listed at N = 8 / 10 / 16 for DDIM and N = 4 / 10 for flow Euler.

**What it shows.**
- **DP's few-step factor is about the same in abs and native** (0.62–0.74 against 0.66–0.82). The gap between the two action spaces is almost all in R_100 (0.48–0.52 against 0.94). That is the noise floor at work: absolute targets change by less per step than DP's smallest noise level.
- **Under z-scores** the floor bites less (R_100 0.72–0.76), but the few-step factor is lower (0.51–0.71). Either way, the total loss at 8–16 calls stays an excess (E 0.49–0.59).
- **FM-Euler-u's loss is mostly few-step** (F 0.04–0.18 in abs). Its R_100 is still rising at 100 calls, so it is not a floor.

**Numbers:**
- `loss_decomposition.csv`, which also has native under z-scores, R_N, E_N and E_100;
- drawn by `decomposition_figure`.

### Exploratory, report-only: what a lower floor would do

Same per-phase covariances as the verdicts, DP-DDIM-lead, abs, primary cell. The deployed schedule reproduces all 48 stored values to within 3 × 10⁻⁸. Code: `run_floor_retention.py`; outputs: `outputs/realdata/floor_retention/floor_retention.{json,csv}`.

| Schedule | Smallest noise level | Can R_8 / R_16 / R_100 | Square R_8 / R_16 / R_100 |
|:--|:--|:--|:--|
| DP's (100 training steps) | 0.025 | 0.29 / 0.35 / 0.48 | 0.32 / 0.38 / 0.52 |
| first level halved | 0.013 | 0.27 / 0.35 / 0.57 | 0.27 / 0.35 / 0.60 |
| first level quartered | 0.006 | 0.19 / 0.27 / 0.53 | 0.17 / 0.24 / 0.54 |
| same cosine, 400 training steps | 0.011 | 0.25 / 0.34 / 0.63 (0.74 at 400 calls) | 0.24 / 0.33 / 0.67 (0.79 at 400) |
| same cosine, 1000 training steps | 0.006 | 0.20 / 0.28 / 0.63 (0.85 at 1000 calls) | 0.17 / 0.26 / 0.66 (0.89 at 1000) |

**Reading.**
- A longer schedule raises what the full schedule keeps: up to 0.85–0.89 with 1000 training steps.
- Lowering only the first level helps less and not monotonically: R_100 is 0.57–0.60 when halved but 0.53–0.54 when quartered. The last step, from the second-smallest level (0.042) down to the new floor, gets coarser.
- At the deployed 8–16 calls with DP's leading spacing, every lower floor *lowers* retention, for the same reason.
- So, at deployed budgets, the floor loss and the few-step loss trade off. **A smaller σ_min alone is not a cheap fix.**
- Untested here: a lower floor combined with a grid that places calls near it. On DP's own schedule (floor 0.025), the quadratic and Karras grids do not remove the abs excess (report §7.2).

---

## Figure 3. Switch timing and anticipation in the demonstrations

![Switch rate and pre-switch separation by lead](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/switch_anticipation_gaps.png)

**How to read it.**
- **Left (c1):** for a query 1–16 steps before a demo's own switch, the median share of its 16 nearest demos whose switch follows within 8 steps.
- **Right (c2):** how far apart the next chunk's pre-switch actions are (position, chunk steps 1–4) between neighbours switching "soon" (in 5–8 steps) and "not yet". This is the bias-corrected separation ρ²_c: 0 means no difference, and 1 means the means differ by one within-group standard deviation.
- **Caption (c4):** the share of queries where the two groups leave a gap between them, projected on the line between their means.
  - Position: at most 5.1% per lead at leads with at least 30 queries. The 11% figure in the report comes from one Square-contact lead with 9 queries.
  - Rotation: at most 3.7% per lead.
  - Pooled over leads: 0–1.2% (position) and 0–0.6% (rotation).

**What it shows.**
- Close and release timing is uncertain right up to the switch: median c1 0.25–0.38 at leads 1–8.
- Contact becomes predictable in its last 2–5 steps.
- Actions before contact differ with time-to-contact (ρ²_c 0.33–0.72 on Can, 0.63–1.10 on Square). Can's close shows none.
- Gaps are rare, so this is a shift within one mode.

**Numbers:**
- `switch_gap_shares.csv` (c4) and `switch_anticipation_gaps.npz` (c1, c2);
- drawn by `switch_summary`.

---

## Check: Hybrid Diffusion Planner code and tasks (Høeg et al., arXiv 2509.21983)

**Paper.**
- "Hybrid Diffusion for Simultaneous Symbolic and Continuous Planning", IEEE RA-L 11(4), 2026.
- Project page: sigmundhh.com/hybrid_diffusion.
- The paper text names no code repository.

**Code.** [github.com/sigmundhh/hybrid_diffusion](https://github.com/sigmundhh/hybrid_diffusion) is public.
- **Licence: MIT.** The copyright line is "Columbia Artificial Intelligence and Robotics Lab" (2023): Diffusion Policy's licence carried over, since the code is built on Diffusion Policy.
- **One commit,** `e7706b9` (19 Sep 2025, "initial commit"). This is the commit we already pin and archive (`outputs/realdata/external/`).
- No GitHub releases.

**What is released:**
- training and evaluation code for HDP and the Diffuser baselines;
- MuJoCo (xArm) and 2D environments;
- scripted-expert demo collectors.

**What is not released:** pretrained checkpoints and pre-collected datasets. Neither is found in the README, the paper or the repository.

**Simulated tasks** (paper, demo counts from its tables; all on an xArm, with scripted experts):

| Task | Demos | Collector |
|:--|:--|:--|
| xArm Sorting | 200 | `collect_xarm_sorting_demos.py` (cycle-sort planner) |
| Arrange Blocks | 4,000 | `collect_xarm_arrange_demos.py` |
| Tool-Use (hook) | 4,000 | `collect_hook_demos.py` |
| 2D Sorting, 2/3/4 blocks | 200 each | `collect_sorting_demos.py` |
| image-conditioned xArm Sorting | 200 | — |

There are also two real-robot tasks on a Franka: Sorting and Tool-Use.

**Relevance:**
- The demos are deterministic waypoint functions of the initial state and the discrete plan; no noise call appears in the env or dataset code (our earlier desk check). Every task would therefore need regenerated data with a known noise law before any within-mode study.
- The environment is Python 3.9, PyTorch 1.12, free-mujoco-py 2.1.6, pybullet, dm-control 1.0.9 and mujoco 3.3.2.

Sources: the arXiv page and HTML, the GitHub repository front page, commits, LICENSE and releases (read 9 Dec), and our pinned archive.

---

## Optional: FlowMol3 smoke test (prepared, not run)

`submit_flowmol_smoke.sh` is one CPU job. It:
- clones FlowMol at `v3.1.0` (commit checked);
- builds the repository's own `environment.yml` into a scratch prefix (CUDA 12.1 builds, solved with `CONDA_OVERRIDE_CUDA`, run on the CPU);
- fetches the default `flowmol3` weights (size checked);
- samples 20 molecules with the repository's `test.py` at 250 and 21 grid points (249 and 20 calls).

It records only the wall time, the exit status and the SDF record count, with no analysis. It has not been submitted. The authors document no CPU-only install, so the environment build is the main risk.

> End of the document.
