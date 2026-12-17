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
