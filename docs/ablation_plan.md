# Experiment A — sensor ablation for grasp-stability prediction (simulation)

Decided 2026-12-03. Path: simulation first (MuJoCo, Allegro hand), real data
(TU Dresden grasp-stability set) added later as a second stage.

## Question

How much does each sensor modality — and each combination — add to predicting whether a
dexterous grasp will hold, **on top of proprioception**? And which modalities keep the model
working when another sensor fails?

## Task

Same structure as the TU Dresden dataset, so results transfer to stage 2:

1. **reach** — hand moves above a randomized object
2. **grasp** — fingers close with a randomized (partly bad) grasp
3. **lift** — hand lifts by ~10 cm
4. **hold** — 3 s; label **1 = object still in hand** (height + contact check), else 0

Model input: sensor streams from reach through lift (optionally up to a cut-off before lift
ends → "early prediction"). Output: P(stable).

Randomization: object shape (box, cylinder, sphere, capsule, later meshes), size, mass, friction,
pose on table, grasp approach offset/height, finger closing strength. Goal ~50/50 label balance.
Held-out **unseen object shapes/params** for the test split.

## Sensors (simulated)

| Modality | Placement | Signal | Rate | Noise model |
|---|---|---|---|---|
| Proprio (always on) | 16 hand joints + hand mount | joint pos, vel, commanded pos | 100 Hz | small Gaussian |
| Vision | external camera (RGB-D), fixed | 96–128 px RGB (+ depth) | 30 Hz | color/brightness jitter |
| IMU | 4 fingertips + palm | accel + gyro (3+3) | 200 Hz | white noise + constant bias per episode |
| Tactile (pressure) | taxel grids on fingertips (+ phalanges, palm) | normal force per taxel | 100 Hz | Gaussian + threshold |
| Tactile (3-axis, "magnetic") | same taxels | normal + 2 shear components | 100 Hz | Gaussian |

Sim limitation to state up front: MuJoCo uses rigid contacts, so the high-frequency slip
vibration that makes real IMUs/acoustic sensors useful hardly appears. A weak IMU result may be a
simulator artifact. Optional later: synthetic slip-vibration model (documented assumption).

## Model variants

Proprio is in every variant (it's on every robot). Same architecture for all: one encoder
per modality → temporal fusion (GRU / small transformer) → classifier.

| # | Variant |
|---|---|
| 0 | proprio only (lower bound) |
| 1 | + vision |
| 2 | + IMU |
| 3 | + tactile |
| 4 | + vision + IMU |
| 5 | + vision + tactile |
| 6 | + tactile + IMU |
| 7 | + vision + IMU + tactile |
| P | privileged: true object pose + contact forces (upper bound) |

Sub-ablations: tactile normal-only vs. 3-axis · proprio with/without commanded-vs-actual error
(implicit force signal — a confound) · taxel density/coverage (fingertips only vs. whole hand).

Extra model: one network trained with **random modality dropout**, evaluated on all subsets.

## Evaluation

- Accuracy, balanced accuracy, AUROC on held-out objects; 3 seeds per variant, CIs.
- Early prediction: performance vs. cut-off time (grasp → end of lift).
- Robustness at test time: drop one modality, add noise, occlude camera.

## Compute

Sim + data generation on local CPU (MuJoCo). Small models train on CPU or Kaggle GPU.

## Status 2026-12-03 — scene + scripted grasp working

- `src/dexsense/sim/scene.py`: Allegro right hand (Menagerie, palm down) on a 4-DoF mount
  (x, y, z slide + yaw, position-controlled), table, one free object, front camera.
  Sensors: `touch_grid` 4×4 taxels × 3 ch (normal, shear, shear) per fingertip (192 values),
  accelerometer + gyro at 4 fingertips + palm, privileged object pose. MuJoCo 4.1.0, compile 20 ms.
- `src/dexsense/sim/grasp.py`: scripted reach → descend → grasp → lift (10 cm) → hold (3 s),
  label = object rose > 5 cm and still touches a fingertip. ~25× faster than real time on CPU.
- Pinch geometry found by grid search: object at (-0.02, +0.03) m from the palm origin
  (the thumb hangs off-center in y). Box and cylinder lift reliably, sphere rolls away.
- Debug tools: `scripts/render_grasp.py` (image strip), `scripts/plot_sensors.py` (sensor traces).

Known issues to fix before data generation:
1. Thumb touches the table during descend (thumb tactile active before the grasp phase) → raise
   the grasp height or tuck the thumb → otherwise tactile "leaks" table contact.
2. Start-up transient at t = 0 (hand starts at qpos 0, thumb outside its range) → initialize the
   hand at the open pose and drop the first ~0.3 s.
3. Grasps are too robust (2 cm offset still holds) → widen randomization (offset, mass, friction,
   closure, shape) to reach a ~50/50 label balance.
