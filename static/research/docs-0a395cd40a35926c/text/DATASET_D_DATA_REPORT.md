> Plain text version of "Dataset D: What the Data Look Like", part 1 of 1. [All documents](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/index.md) | [Web page](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/DATASET_D_DATA_REPORT.html)

# Dataset D: What the Data Look Like

**Data report, revised 22 November 2026.** This report shows the Dataset D data and explains what each picture means. It covers the generator only: no model has been trained. The exact law is in [D specification §10](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_SPEC-part-1-of-2.md); the model and experiment plan is in [DATASET_D_PLAN.md](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/text/DATASET_D_PLAN-part-1-of-3.md). Every figure is produced by `python -m visualization.plot_dataset_d` and has a matching `.npz` file of the plotted numbers in `figures/`. Every number below comes from `python -m scripts.audit_dataset_d_generator` or from those `.npz` files.

The first version of this report (20 November) described an earlier law. An independent review found that its task story was inconsistent: after a failed grasp the arm still went on to the deposit, and a successful *deposit* made it "loaded". It also found several imprecise statements. The law, data and figures were revised; the research log entry `FIX-20261122-D-DATA` lists every change.

---

## 1. In one paragraph

Each example is a short pick-and-place story in 2D.
- A gripper starts at home and moves towards an object. At the end of the move, a grasp either succeeds or fails, with a probability that depends on how close the gripper got.
- **After a successful grasp,** the arm holds the object, which makes it heavier, and carries it towards a deposit point, where a place attempt follows.
- **After a failure,** it recoils and tries the same spot again.
- **After a successful place,** it lets go and heads back to the object.

The data therefore alternate between **continuous motion** and **discrete events**, and each depends on the other: the motion decides the event, and the event decides where and how the arm moves next. That two-way dependence is what D tests.

---

## 2. Anatomy of one example

![One row, annotated](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig46_dataset_d_row_anatomy.png)

**Figure D1. One example from the core setting** (two events, three motion blocks of 16 steps).

- **Left:** the path, coloured by block.
  - Block 0 (blue) goes from home towards the object.
  - It ends just past the grasp threshold (dashed line at x = 3), and the grasp succeeds (D₁ = 1, circle) with true probability P = 0.57.
  - Holding the object, block 1 (orange) turns towards the deposit.
  - It ends almost exactly on the place threshold (y = 1.5), and the place fails (D₂ = 0, cross) with P = 0.47, nearly a coin flip.
  - So block 2 (green) recoils and retries the deposit, still holding the object.
- **Top right:** x and y over time; shading marks the blocks.
- **Bottom right:** progress along each block's own approach direction (solid), the threshold for that block (dotted), and speed (dashed). Progress restarts at each block because each block measures progress along its own direction.

**What this means.** An event is never a hard rule: its probability rises smoothly with how far the gripper got (§4). The probability, and the exact probit value behind it, are stored with every example, so a model can be scored on whether it gives each outcome the *right probability*, not only on whether it picks the likelier one.

---

## 3. What examples look like

![Gallery of eight rows](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig47_dataset_d_gallery.png)

**Figure D2. Eight random examples.** Each title gives the two outcomes and their true probabilities. The dashed lines are the three thresholds: grasp (x = 3, approaching from home), place (y = 1.5) and re-grasp (y = 1, approaching the object from the deposit).

- **Successful grasps** (circles near x ≈ 3–3.5) are followed by a climb towards the deposit.
- **Failed grasps** (crosses) are followed by a short recoil and a second approach to the object. The bottom-left row stopped at x ≈ 2.2 (P = 0.00), recoiled, then reached the object on the retry (P = 0.94).
- **Close calls** (P around 0.5) are common.

![Trajectories and speed by event sequence](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig40_dataset_d_trajectories.png)

**Figure D3. Left:** a dozen examples for each of the four event sequences. **Right:** speed over time by sequence (median and 10–90% band); dotted lines mark the event times.

- **Before the first event,** rows that will succeed are slightly faster (median peak speed 0.34 against 0.31). Faster approaches get further.
- **Right after a failure** the recoil kick shows as a sharp speed spike (median peak 0.23–0.25), against 0.14 after a success. The same happens after the second event.
- The four sequences occur with frequencies 0.05, 0.36, 0.34 and 0.25 for (0, 0), (0, 1), (1, 0) and (1, 1).

**What this means.** The event leaves a clear mark on the next motion: where the arm goes and how fast. A model that ignores the event when generating the next block gets the next block wrong (Error B in the specification).

---

## 4. How events are decided

![Decision law](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig41_dataset_d_decision_law.png)

**Figure D4. Left and middle:** the probability of success against z, the gripper's progress past the threshold in units of τ. The black curve is the law, Φ(z). Red dots are the observed success frequency in 20 bins of the data. The grey histogram shows where examples fall. **Right:** how spread out the probabilities are for three settings of the sharpness τ.

- **The data follow their law.** Across ten probability bins the largest gap between observed frequency and probability is 0.009. That is about 2 standard errors in a bin of 12,769 events, so consistent with sampling noise.
- **About 55–65% of events are genuine close calls** (0.1 < P < 0.9) at the default τ = 0.25. With τ = 0.1, events become nearly deterministic (28% close calls for the first event); with τ = 0.5, almost all are uncertain (93%).
- **The second event depends on the first.**
  - After a failed grasp, the retry starts close to the object and succeeds 88% of the time.
  - After a successful grasp, the loaded move to the deposit succeeds 43% of the time.

**What this means.** Near a threshold both outcomes are correct answers. A model that always picks the likelier outcome is wrong there, even though it looks "accurate"; this is the agreement illusion from Dataset B. D will score models on **calibration**: does a generated event succeed as often as the law says it should, given the generated motion? τ is the dial for testing whether models keep this uncertainty (experiment E5-D).

---

## 5. How events change the motion

![Feedback branches](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig42_dataset_d_feedback_branches.png)

**Figure D5. The block after the first event, split by its outcome.** Thin lines are example paths; thick lines are the exact mean paths with the event set by intervention; the dotted line is the average of the two means. The three panels are:
- the task logic (the real data);
- fixed waypoints, where only the extra mass and the recoil depend on the event;
- the null control, where nothing does.

The right panel shows the height at mid-block.

- **Task logic.** After a failure (orange) the arm recoils and re-approaches the object along y ≈ 0. After a success (blue) it climbs towards the deposit. At mid-block their mean heights are 0.00 and 0.85, against a spread of about 0.33 within each branch. The two futures are clearly different.
- **Fixed waypoints.** Both branches head to the deposit; the event only changes speed and the initial kick. The branches differ less (1.27 against 0.86 at mid-block) and overlap more.
- **Null control.** The two branches are identical.
- **The dotted average** lies between the two futures, where real examples rarely go. A model that predicts the *average* future would put samples there.

**What this means.** C showed that predicting an average squashes samples. In D the danger is that a model blends "retry" and "carry to deposit" into a path that does neither. Because the branches are well separated, that blending would be clearly visible: as rows whose motion does not commit to either branch, and as an exact likelihood that is too high (§10).

---

## 6. How much of the event is visible in the motion

![Encoding audit](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig43_dataset_d_encoding_audit.png)

**Figure D6. Can the event be read from the motion that follows it?** We use the motion only: how each outcome shapes the trajectory, not the rule that decided it. We read the event from the trajectory after adding random noise of a chosen size to every position. Dashed lines show the accuracy of always guessing the more common outcome.

| Noise added (SD) | 0 | 0.05 | 0.1 | 0.2 | 0.5 | 1.0 | guessing |
|:--|:--|:--|:--|:--|:--|:--|:--|
| event 1, read from motion | 100% | 100% | 100% | 99.8% | 99.0% | 95.2% | 59.3% |
| event 2, read from motion | 100% | 100% | 99.9% | 99.4% | 96.3% | 86.8% | 61.2% |

- **The outcome is obvious from the motion that follows it,** even under heavy noise: 87–95% at noise SD 1, comparable to the size of the whole movement. That is because a success and a failure send the arm to different places.
- **In real data the motion always commits to one outcome:** reading it from the clean motion is never uncertain (0.0% of examples fall between 0.2 and 0.8).
- **In the null control** the following motion says nothing about the event: accuracy equals guessing, as it should.

**What this means.** Unlike Dataset C, where a hidden detail of the data (bond lengths precise to 0.005) carried the graph, D's events are written into the coarse shape of the motion. A model does not need extreme precision for its events to be readable from its own motion. The question for D is whether it commits to one future at all, or blends them.

---

## 7. Long sequences

![Three H = 8 rows](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig48_dataset_d_long_horizon.png)

**Figure D7. Three examples with eight events.** x (blue) and y (orange) over 144 steps. Shading shows where each block is heading: object (blue) or deposit (orange). Vertical lines are events, labelled with the outcome (1 = success, green) and its true probability.

- **The arm shuttles between object and deposit.** The heading changes only after a success; after a failure the shading stays the same (a retry).
- **Outcomes follow their probabilities,** including unlikely ones: a success at P = 0.36 and a failure at P = 0.90 in row 1.

![Horizon statistics](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig44_dataset_d_horizon.png)

**Figure D8. Statistics over eight events** (50,000 examples).
- **Left: success rates by event.** The success rate settles at about 0.70 from event 4. After a success the next event succeeds about 73% of the time; after a failure about 63%. At least 54% of events are close calls at every event.
- **Middle:** most examples have 5–7 successes out of 8.
- **Right:** the spread of positions across examples jumps after each event, as the branches separate, then settles. It does not grow without bound.

**What this means.** Long sequences are stable and stationary, so any error that grows with the event index in a *model's* output is the model's own accumulation, not a property of the data. Experiment E2-D (joint against step-by-step generation over 2, 4 and 8 events) relies on this.

---

## 8. What a diffusion model sees

![Forward corruption](https://prathmeshbele.github.io/research/docs-0a395cd40a35926c/img/fig45_dataset_d_forward_corruption.png)

**Figure D9. One example under the training noise process,** after standardising each axis. Grey is the clean path; blue is the noisy version at noise time t. Event outcomes are hidden ("?") with probability t.

- At t = 0.05 the path is slightly jittered.
- By t = 0.5 its shape is mostly gone. At t = 1 it is pure noise and both events are hidden.
- The model learns to reverse this, recovering paths and events together.

**Standardisation.** The model sees (x − mean) / SD, *per axis*. For the core setting the mean is (2.98, 0.46) and the SD (1.10, 0.62), computed on a separate random stream and stored in each setting's `metadata.json`. A single shared scale would leave the two axes at very different spreads (about 0.72 and 0.41), so full noise would not match the model's starting distribution.

---

## 9. Checks that the data follow their law

From `python -m scripts.audit_dataset_d_generator` (100,000 examples per setting) and `tests/test_dataset_d.py` (21 tests):

| Check | Result |
|:--|:--|
| Event frequencies against stored probabilities | largest gap 0.003–0.009 across bins (about 2 standard errors at most) |
| Paths with events *set* by intervention, against the exact mean and covariance | largest mean deviation 2.8–3.3 standard errors over 96–288 coordinates; variances within 3%; checked on 3–5 event sequences per setting, including all successes |
| Paths with events *observed* | as predicted, these are not plain Gaussian. They match the Gaussian reweighted by the event probabilities (0.03 SD gap), not the plain Gaussian (0.70 SD gap) |
| Interventions and continuation | setting one event while drawing the others works; continuing from a given past reproduces the law's distribution of the rest |
| Null control | the motion after an event is bit-identical whatever the event; block 0 is identical to the core setting |
| Reproducibility and seeds | the same seed gives identical files; every setting and split has its own random stream |
| Extreme probabilities | the stored probit value Z keeps every log score finite, even where the stored probability rounds to exactly 1 |

**Splits** are in `data/dataset_D/v2/<setting>/`.
- **Always present:** 5,000 validation and 10,000 test examples.
- **Generated on the cluster** (`--large`): a 200,000-example reference (used for every reported number) and a 200,000-example holdout (used only for tuning).
- **Settings:** core (2 events), 4 events, 8 events, and the null control.
- **Training examples** are drawn fresh from the generator, at about 420,000 per second on one CPU thread (core setting).

---

## 10. What this means for the experiments

1. **D has an exact answer key.** For any generated example, the law gives the exact probability of each event and the exact likelihood of each motion block. The experiments can check generated data directly against the truth, rather than comparing samples with samples.
2. **Averaging futures is the main thing to watch.** After each event, real paths commit to one of two well-separated futures (§5, §6). A model that blends them produces in-between paths, which the exact likelihood and the motion-only reading will both expose. This is the sequential version of the failure seen in B and C.
3. **Uncertainty is real.** 55–65% of events are close calls. Models must reproduce the right probabilities, per event and per previous outcome (§4, §7).
4. **Generated history matters.** Step-by-step samplers condition each block on blocks they generated themselves. Following C, one experiment tests what noise level to report for that history.
5. **Long sequences are stable** (§7), so errors that grow over time belong to the model.

**Limits of the data.**
- The dynamics are linear springs with Gaussian noise and the events are probit thresholds. These were chosen so that the exact answers exist. Real tasks have nonlinear dynamics and richer events.
- Only two outcomes per event are implemented.
- In the null control, events still depend on the motion before them; only their effect on the following motion is removed.

---

## Reproduce

```bash
python -m pytest -q tests/test_dataset_d.py          # 21 tests
python -m scripts.generate_dataset_d_splits          # val/test for all settings
python -m scripts.generate_dataset_d_splits --settings core --large   # cluster
python -m scripts.audit_dataset_d_generator          # checks of §9
python -m visualization.plot_dataset_d               # figures 40–48
```

> End of the document.
