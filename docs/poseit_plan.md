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
