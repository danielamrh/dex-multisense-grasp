# Experiment C — wrist F/T during the first moments of a real lift (TU Dresden)

## Analysis plan — fixed 2026-12-17, before downloading the data

**Question.** In simulation (Results 7 in [`ablation_plan.md`](ablation_plan.md)) wrist F/T improves the prediction of grasp failure 0.15–0.20 s
after lift start over proprioception alone (+0.011 / +0.010 AUROC). Does this hold for a real four-finger hand?

**Data.** TU Dresden `grasp_stability` ([DOI 10.25532/OPARA-1588](https://doi.org/10.25532/OPARA-1588), CC BY-NC-ND 4.0), 10 000 trials, 200 objects. Only robot, hand and F/T data,
no images ([`datasets.md`](datasets.md)). Target: `manual` label (object stays in the hand during the 100 mm lift).

**Seen so far:** 40 random trials for the feasibility check (labels, time stamps, F/T change during the lift next to the label), object weights and
per-object success rates. No model was run.

**Input.** 2 s history ending at cut-off c, 30 Hz grid, each step holds the newest sample that already exists (causal). c is counted from the **measured start of
motion**: first sample after the `lift` stamp at which the arm has risen by more than 1 mm.

| Variant | Input |
|---|---|
| `base` | 16 hand joint positions, velocities and commanded targets, arm end-effector pose (6) |
| `ft` | base + wrist force/torque (6), offset = mean of the last 0.3 s before the `grasp` phase removed |

**Exclusions** (same for both variants, counted and reported): no manual label, no motion start found, newest F/T or hand sample older than 0.1 s at the cut-off.

**Models.** Both run with fixed settings, no tuning:
1. **GRU:** linear encoder per sensor (32), GRU (64), dropout 0.3, AdamW, learning rate 1e-3, weight decay 1e-2, batch 128, at most 40 epochs, early stopping (patience 6) on the
   loss of 20 % of the training *objects* (about 32 instead of 4 as in Experiment B).
2. **Simple:** logistic regression (C = 0.1, standardized) on window summaries: per channel last value, mean, spread and change over the last 0.5 s.

**The primary model is the one with the higher `base` AUROC** at c = 0.20 s. This is decided before any `ft` model is trained.

**Evaluation.** Five-fold cross-validation by object, 5 repeats, identical folds for both variants.

- **Primary metric:** within-object AUROC (as in Experiment B: only trials of the same object are compared, weights n₁n₀/(n₁+n₀), mean over repeats).
- **Primary comparisons (2):** `ft` − `base` at c = 0.15 s and 0.20 s. Bootstrap over objects (5000 resamples), confirmed if the 97.5 % CI is above zero.
- **Secondary (95 % CI, descriptive):** objects heavier than 0.5 N (71 objects); pooled AUROC over all held-out objects (the metric used in simulation); cut-offs 0,
  0.1, 0.3, 0.5 and 1.0 s; the other model.
- **Checks:** shuffled labels within objects give about 0.5; downloaded labels match the success counts per object in `dataset.csv`.

**What to expect.** Half of the objects weigh less than 0.28 N at about 0.1 N sensor noise; simulated objects weigh 0.5–3.9 N. No gain over all
objects but a gain for heavy ones would point to sensor resolution as the limit. Because the heavy subset is secondary, it would be an indication only.

### Implementation details (fixed 2026-12-17, during the download, before any training)

- If fewer than 3 F/T samples exist in the 0.3 s before the `grasp` phase (recording gap), the last 3 samples before it are used as offset.
- End-effector angles are unwrapped over time and brought to the same 360° branch in all trials.
- The 0.1 s age limit also applies to the arm pose. Excluded trials are counted per cut-off.
- The `manual` label is read through the HDF5 references at the file end, not guessed from strings.
- Code check with changed future samples: arrays at a cut-off do not depend on anything recorded later.

### Choice of the primary model (2026-12-17, before any `ft` model was trained)

Data: 9999 of 10 000 trials (one label not readable). Trials and successes per object match `dataset.csv` for 199 of 200 objects, the last one lacks only that trial.
`base` within-object AUROC at c = 0.20 s (9858 trials): simple 0.917, GRU 0.925 → **primary model: GRU**.

## Results C — primary comparisons (2026-12-17)

Within-object AUROC, GRU (primary model), 200 objects, 5 x 5-fold cross-validation by object:

| Cut-off | Trials | `base` | `ft` | Difference [97.5 % CI] |
|---|---|---|---|---|
| 0.15 s | 9885 | 0.916 | 0.923 | **+0.007 [+0.004, +0.011]** |
| 0.20 s | 9858 | 0.925 | 0.932 | **+0.007 [+0.004, +0.010]** |

**Both primary comparisons are confirmed**, with a small effect similar to simulation (+0.011 / +0.010, pooled metric; pooled here +0.010 / +0.010).
`ft` is higher than `base` in all five repeats at both cut-offs. Shuffled labels within objects: 0.499.

Secondary (95 % CI, descriptive):

| Cut-off | Subset | GRU | Simple model |
|---|---|---|---|
| 0.15 s | all | +0.007 [+0.004, +0.010] | +0.008 [+0.005, +0.010] |
| 0.15 s | heavier than 0.5 N (3148) | +0.001 [−0.005, +0.007] | +0.013 [+0.008, +0.018] |
| 0.15 s | up to 0.5 N (6737) | +0.010 [+0.007, +0.014] | +0.005 [+0.003, +0.008] |
| 0.20 s | all | +0.007 [+0.004, +0.010] | +0.003 [+0.001, +0.004] |
| 0.20 s | heavier than 0.5 N (3134) | −0.002 [−0.007, +0.004] | +0.004 [+0.002, +0.006] |
| 0.20 s | up to 0.5 N (6724) | +0.011 [+0.008, +0.014] | +0.002 [+0.000, +0.004] |

- The expectation "F/T helps mainly with heavy objects" is **not** supported: the GRU shows the gain only for light ones, the simple model more for heavy ones.
  The two models disagree, so no statement about weight is possible.
- A gain for objects whose weight is near the sensor noise suggests that the GRU does not (only) weigh the object. Contact forces
  before the lift are a possible source; not tested.
- Proprioception alone is already strong (0.92), which leaves little room.
- The "up to 0.5 N" subset is the complement of the planned one and was added to the evaluation script before training.

## Results C — all cut-offs (2026-12-17, secondary, descriptive)

Within-object AUROC; `ft` − `base` with 95 % CI. Time counts from the measured start of motion (arm 1 mm higher).

| Cut-off | GRU `base` | GRU `ft` | GRU all | GRU > 0.5 N | GRU ≤ 0.5 N | Simple all | Simple > 0.5 N |
|---|---|---|---|---|---|---|---|
| 0.00 s | 0.899 | 0.908 | +0.009 [+0.004, +0.013] | −0.006 [−0.016, +0.005] | +0.015 [+0.010, +0.020] | +0.022 [+0.018, +0.027] | +0.030 [+0.022, +0.039] |
| 0.10 s | 0.900 | 0.910 | +0.010 [+0.006, +0.014] | +0.004 [−0.004, +0.013] | +0.013 [+0.009, +0.017] | +0.017 [+0.013, +0.021] | +0.019 [+0.011, +0.027] |
| 0.15 s | 0.916 | 0.923 | +0.007 [+0.004, +0.010] | +0.001 [−0.005, +0.007] | +0.010 [+0.007, +0.014] | +0.008 [+0.005, +0.010] | +0.013 [+0.008, +0.018] |
| 0.20 s | 0.925 | 0.932 | +0.007 [+0.004, +0.010] | −0.002 [−0.007, +0.004] | +0.011 [+0.008, +0.014] | +0.003 [+0.001, +0.004] | +0.004 [+0.002, +0.006] |
| 0.30 s | 0.944 | 0.949 | +0.005 [+0.003, +0.008] | −0.002 [−0.006, +0.003] | +0.008 [+0.005, +0.011] | +0.002 [+0.001, +0.003] | +0.004 [+0.002, +0.006] |
| 0.50 s | 0.961 | 0.965 | +0.004 [+0.002, +0.007] | −0.002 [−0.005, +0.002] | +0.007 [+0.004, +0.010] | +0.001 [+0.000, +0.002] | +0.002 [+0.001, +0.003] |
| 1.00 s | 0.975 | 0.978 | +0.003 [+0.001, +0.005] | +0.001 [−0.002, +0.003] | +0.005 [+0.002, +0.007] | +0.002 [+0.001, +0.003] | +0.004 [+0.002, +0.006] |

- **The gain is there from the very start of motion and shrinks later**, in both models. Proprioception catches up as the lift goes on
  (0.90 → 0.98); late cut-offs partly see the drop itself.
- **Different from simulation:** there, F/T added nothing at lift start and the benefit appeared once the load acted. Here most of it is already present
  when the arm has risen by 1 mm. This points to forces from closing the hand and contact with the table rather than the lifted weight.
  Not tested directly. So the size of the gain matches simulation, the explanation probably does not.
- **Weight:** the GRU shows no gain for heavy objects at any cut-off, the simple model shows one at every cut-off. Still no statement possible.

## Exploration D — where does the F/T gain come from? (fixed 2026-12-17, before training)

Exploratory: the data and the overall `ft` result are already known, so this gives indications, not a confirmation.

The F/T channels are split at the `lift` stamp (command to lift; the arm moves 0.03–0.1 s later). Both parts together contain the full signal:

| Variant | F/T input (besides `base`) |
|---|---|
| `ft_before` | wrench up to the `lift` stamp, afterwards frozen at its last value |
| `ft_after` | zero up to the `lift` stamp, afterwards only the change since then |

Cut-offs 0.15 and 0.20 s, GRU (main) and simple model, folds, seeds and settings as before. The 2 s window covers about the last 1.8 s before the stamp, i.e. the end of
closing and holding, not the first contact. Reported: within-object AUROC difference to `base` and to `ft`, 95 % CI from the bootstrap over objects.

Reading: gain mainly in `ft_before` → grasp and table contact forces; mainly in `ft_after` → load during the lift; in both → shared or redundant information.

### Results D (2026-12-17, exploratory)

Difference in within-object AUROC with 95 % CI:

| Model | Cut-off | Objects | `ft` − `base` | `ft_before` − `base` | `ft_after` − `base` | `ft_before` − `ft_after` |
|---|---|---|---|---|---|---|
| GRU | 0.15 s | all | +0.007 [+0.004, +0.010] | +0.004 [+0.001, +0.008] | +0.003 [+0.001, +0.005] | +0.002 [−0.002, +0.005] |
| GRU | 0.15 s | > 0.5 N | +0.001 [−0.005, +0.007] | −0.004 [−0.010, +0.002] | +0.004 [+0.000, +0.009] | −0.008 [−0.015, −0.001] |
| GRU | 0.15 s | ≤ 0.5 N | +0.010 [+0.007, +0.014] | +0.008 [+0.005, +0.012] | +0.002 [−0.000, +0.005] | +0.006 [+0.002, +0.010] |
| GRU | 0.20 s | all | +0.007 [+0.004, +0.010] | +0.005 [+0.002, +0.008] | +0.004 [+0.002, +0.006] | +0.001 [−0.002, +0.004] |
| GRU | 0.20 s | > 0.5 N | −0.002 [−0.007, +0.004] | −0.002 [−0.008, +0.004] | +0.004 [+0.000, +0.008] | −0.006 [−0.012, +0.000] |
| GRU | 0.20 s | ≤ 0.5 N | +0.011 [+0.008, +0.014] | +0.008 [+0.005, +0.011] | +0.004 [+0.002, +0.006] | +0.004 [+0.001, +0.008] |
| Simple | 0.15 s | all | +0.008 [+0.005, +0.010] | +0.007 [+0.005, +0.009] | +0.001 [−0.001, +0.003] | +0.006 [+0.004, +0.008] |
| Simple | 0.15 s | > 0.5 N | +0.013 [+0.008, +0.018] | +0.012 [+0.009, +0.016] | +0.003 [−0.001, +0.006] | +0.010 [+0.006, +0.013] |
| Simple | 0.15 s | ≤ 0.5 N | +0.005 [+0.003, +0.008] | +0.005 [+0.003, +0.007] | +0.000 [−0.002, +0.002] | +0.005 [+0.002, +0.007] |
| Simple | 0.20 s | all | +0.003 [+0.001, +0.004] | +0.003 [+0.001, +0.004] | −0.001 [−0.002, −0.000] | +0.004 [+0.002, +0.005] |
| Simple | 0.20 s | > 0.5 N | +0.004 [+0.002, +0.006] | +0.004 [+0.002, +0.006] | −0.000 [−0.003, +0.002] | +0.005 [+0.002, +0.008] |
| Simple | 0.20 s | ≤ 0.5 N | +0.002 [+0.000, +0.004] | +0.002 [+0.000, +0.003] | −0.002 [−0.003, −0.000] | +0.003 [+0.002, +0.005] |

- **GRU, all objects: both parts help** (before +0.004 / +0.005, after +0.003 / +0.004), partly with the same information. The difference between the
  parts is not clear (CI includes zero).
- **Simple model: the gain comes from before the lift command.** The change afterwards adds nothing beyond `base`.
- So forces that exist *before* the load acts carry information in both models. In simulation this was not the case.
- **Heavy objects, GRU:** only the change during the lift tends to help (+0.004 [0.000, +0.009] / [0.000, +0.008]), the forces before do not. This would fit the load
  explanation from simulation, but the interval touches zero, it is one of many subsets, and the simple model shows the opposite.
- Not separable here: forces from closing, contact with the table, and slow sensor drift between trials. The window does not contain the first contact.

## Experiment E — do fingertip tactile images add to proprioception + F/T? (fixed 2026-12-18, before downloading images)

**Data.** 800 trials: per object 2 stable and 2 failed grasps, drawn at random (seed 0, `data/grasp_stability/tactile_subset.csv`; all 200 objects have both outcomes).
From each trial the Digit 360 frames of all 4 fingertips from 0.6 s before the `lift` stamp until 0.25 s after the start of motion, read from the zips
without the rest of the file ([`datasets.md`](datasets.md)). The selection uses the labels only to balance the outcomes per object.

**Baseline.** The out-of-fold logits of the GRU `ft` (and `base`) model at c = 0.20 s from Experiment C, mean over the 5 repeats. Each trial's logit comes from
a model that never saw its object, so the baseline already uses all 10 000 trials.

**Tactile features** (fixed now, 68 values). Per finger, frames converted to grayscale and reduced to 64 × 64:
- change during the lift: mean absolute difference between the newest frame at the cut-off and the newest frame at the `lift` stamp, on a 4 × 4 grid (16 values)
- change while holding: mean absolute difference between the frames at the `lift` stamp and 0.5 s before it (1 value)

**Model.** Logistic regression (C = 0.1, standardized), object-wise 5-fold CV on the 800 trials, 5 repeats.

| Comparison | Role |
|---|---|
| [`ft` logit, tactile] − [`ft` logit] at 0.20 s | **primary**, within-object AUROC, 95 % CI from the bootstrap over objects |
| same at 0.15 s; [`base` logit, tactile] − [`base` logit]; pooled AUROC | secondary |
| tactile features shuffled within object | check, gain about 0 |

**Exclusions:** frames missing or older than 0.1 s at the cut-off or at the `lift` stamp, or trial not in Experiment C at that cut-off. Counted and reported.

**Power.** With 800 trials only gains of roughly 0.01–0.02 AUROC or more can be seen. A gain as small as the F/T one (0.007) may be missed.

**Status of Experiment E (2026-12-18):** not run, and dropped (decision 2026-12-18).
**Resumed 2026-12-18 on Kaggle:** whole trials are downloaded in the cloud and only the frames around the lift are kept
(`scripts/extract_tactile_full.py`, `notebooks/kaggle_tactile_frames.ipynb`). Same 800 trials (`docs/tactile_subset_trials.txt`, names only),
same features, models and comparisons as fixed above. Only change: frames are kept from 0.65 s before to 0.6 s after the `lift` stamp,
which contains the planned window for every trial (start of motion at most 0.34 s). Loading the frames costs 2–3 times more than estimated (see `datasets.md`), no tactile data were downloaded beyond tests on 4 trials.
**Status 2026-12-19:** 143 of 800 trials extracted (140 usable at 0.20 s), then the TU Dresden server (OPARA) went offline (HTTP 503; closed
over Christmas, back about 2027-01-04). Evaluation `scripts/eval_tactile.py` is written; `check` showed coverage only, no outcome comparison
has been run. Resume on Kaggle after the server is back (notebook finds the earlier output with the most trials by itself).
