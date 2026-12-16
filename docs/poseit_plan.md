# Experiment B — wrist F/T and pressure on real data (PoseIt)

## Analysis plan — fixed 2026-12-16, before any model was trained on this data

**Question.** Simulation (Results 7 in [`ablation_plan.md`](ablation_plan.md)): wrist F/T is the only sensor with a clear gain over
proprioception. Does F/T, or a pressure array, also help on a real robot to predict whether a grasp will fail?

**Data.** PoseIt `weiss.zip`, 1729 trials with the object still in the gripper before shaking, 26 objects
([`datasets.md`](datasets.md)). Target: survives shaking (pass) vs. slip or drop.

**Seen before fixing the plan:** label counts per object, force and phase, and signal checks without looking at labels. One finding
changed the design: there are two recording protocols (lift after or before the "pose" time stamp), and the March 2021
objects are both recorded differently and much less stable. Trial length or phase flags would reveal the session.

**Input.** The last 5 s before the second in which shaking starts, 10 Hz, same length for all trials, no phase or time information.

| Variant | Input |
|---|---|
| `base` | gripper opening, set force, target joint angles of the holding pose |
| `ft` | base + wrist F/T (mean and std per 0.1 s, offset removed) |
| `tac` | base + pressure arrays (2 × 84 taxels) |
| `tac_ft` | base + both |
| `tac_ft_shake` | positive control: like `tac_ft`, but with the last 5 s of the shaking phase |

**Model.** Small version of the simulation model: one encoder per sensor (16 units), GRU (32), dropout 0.3, AdamW, learning rate 1e-3,
weight decay 1e-2, batch 64, at most 60 epochs. Early stopping (patience 10) on the loss of 4 held-out *training* objects. Same settings for all
variants, no tuning.

**Evaluation.** Five-fold cross-validation **by object** (no object in training and test), repeated 10 times with different folds and
seeds. Folds are identical for all variants. Training uses all trials.

- **Primary metric: within-object AUROC on the hard trials** (pose phase = pass; 229 failures of 1524). Only trials of the same object are
  compared, so recognizing the object or the session does not help. Objects are weighted by n₁n₀/(n₁+n₀); scores are averaged
  over the 10 repeats.
- **Uncertainty:** bootstrap over **objects** (5000 resamples), because trials of one object are not independent.
- **Primary comparisons (2):** `ft` − `base` and `tac` − `base`. Confirmed if the 97.5 % CI (Bonferroni) excludes zero.
- **Secondary (95 % CI, descriptive):** `tac_ft` − `ft`, `tac_ft` − `tac`, `ft` − `tac`; all trials instead of hard ones; pooled AUROC
  over all objects (confounded with the session); `tac` without the trials whose pressure sensor is silent at 80 N.
- **Checks:** shuffled labels must give about 0.5; `tac_ft_shake` must be clearly better than `tac_ft`, otherwise the pipeline does not
  pick up the signals.

**Expected limits.** Few failures and only 26 objects: small gains like in simulation (0.01) cannot be detected, so "not confirmed" does not mean
"no effect". The base already knows force and holding pose, which fully describe the trial conditions within one object.
2-finger gripper, different failure mode (shaking instead of lifting) → a related question, not a replication.

## Results B1 — planned GRU model, 2026-12-16: formally positive, but the pipeline check is weak

Within-object AUROC on the hard trials, 10 repeats, CI from a bootstrap over objects:

| Variant | AUROC | difference to `base` | 97.5 % CI |
|---|---|---|---|
| `base` | 0.556 | | |
| `ft` (primary) | 0.599 | **+0.042** | [+0.002, +0.074] |
| `tac` (primary) | 0.585 | +0.029 | [−0.019, +0.076] |
| `tac_ft` | 0.622 | +0.065 | [+0.019, +0.110] |
| `tac_ft_shake` (control) | 0.644 | | |

- Shuffled labels: 0.490 (`base`) and 0.515 (`tac_ft`), as expected.
- **Positive control:** seeing the shaking itself adds only +0.023 over `tac_ft` (95 % CI [+0.001, +0.043]). That is not "clearly better".
  The signal exists: a logistic regression on summary values of the shaking phase reaches 0.705. Likely cause: early stopping on
  4 objects is too noisy, 38 % of the trainings kept the first epoch.
- By our own rule the B1 comparison is therefore **provisional**.

## Plan amendment B2 — fixed after seeing B1, before running it on the pre-shaking data

Same data, folds, metrics and bootstrap. New model: logistic regression (C = 0.1, standardized) on summaries of the 5 s window, no early
stopping. Per F/T axis: mean, spread, change from first to last second, mean vibration. Per finger: total pressure and
number of active taxels (first second, last second, change, minimum, spread). The control additionally sees the same summaries of the shaking
phase and their change.

- Model and features were chosen **only** on the shaking control (within-object, hard: 0.684 ± 0.008 over repeats, GRU: 0.644 ± 0.044).
- Check: the control must beat `tac_ft` by at least 0.05 with a 95 % CI above zero.
- Same two comparisons, `ft` − `base` and `tac` − `base`, 97.5 % CI. Because B1 is already known on the same trials, B2 is a
  **robustness check**, not an independent confirmation. A conclusion needs agreement of B1 and B2.

## Results B2 — simple model, 2026-12-16

The pipeline check passes: the control beats `tac_ft` by +0.054 (95 % CI [+0.018, +0.090]).

Within-object AUROC, hard trials:

| Variant | B1 (GRU) | B2 (simple) | B2: difference to `base` | 97.5 % CI |
|---|---|---|---|---|
| `base` | 0.556 | 0.560 | | |
| `ft` (primary) | 0.599 | 0.643 | **+0.084** | [−0.006, +0.155] |
| `tac` (primary) | 0.585 | 0.580 | +0.020 | [−0.046, +0.103] |
| `tac_ft` | 0.622 | 0.630 | +0.070 | [+0.003, +0.151] |
| `tac_ft_shake` (control) | 0.644 | 0.684 | | |

Secondary (95 % CI, descriptive):

| | B1 | B2 |
|---|---|---|
| `ft` − `base` | +0.042 [+0.008, +0.070] | +0.084 [+0.007, +0.145] |
| `tac_ft` − `tac` | +0.036 [+0.016, +0.058] | +0.050 [+0.012, +0.081] |
| `tac_ft` − `ft` | +0.023 [−0.004, +0.048] | −0.013 [−0.053, +0.028] |
| `ft` − `tac` | +0.014 [−0.023, +0.054] | +0.064 [−0.009, +0.122] |
| `ft` − `base`, all trials | +0.059 [+0.032, +0.080] | +0.066 [+0.005, +0.113] |

Leaving out the trials with a silent pressure sensor does not change the picture.

**Conclusion**
- **Wrist F/T: consistent indication, not a confirmation.** Both models point the same way, and adding F/T to tactile helps in both. But the strict
  criterion (97.5 % CI above zero) is only met by B1, whose pipeline check was weak, and narrowly missed by B2.
- **Pressure arrays: no gain shown** over the base, and none on top of F/T. The intervals are wide (up to about +0.10), so a benefit is not excluded.
- **Prediction stays poor:** 0.60–0.64 within an object. Even a model that sees the shaking reaches only 0.68. Labels are manual
  and time stamps coarse, which may limit all models.
- Pooled over all objects the gains are larger (B2: +0.145 for `ft`, +0.156 for `tac`), but this metric is confounded with the recording
  session and is not used for conclusions.

**Limits:** 22 objects with both outcomes, one robot, 2-finger gripper, B2 uses the same trials as B1. The GelSight archive holds further trials with the
same F/T sensor that were not used here (about 2000, estimated) and could serve as an independent test for F/T.
