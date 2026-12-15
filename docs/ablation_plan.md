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

Known issues (found 2026-12-03) — all fixed:
1. ~~Thumb touches the table during descend~~ → in the open pose the thumb reaches 0.142 m below the
   palm, so `MIN_PALM_Z = 0.15`; hand-table contacts are counted per phase (0 in calibration runs).
   Consequence: objects are 7–14 cm tall (cans/bottles); shorter ones can't be reached.
2. ~~Start-up transient~~ → hand starts in the open pose (qpos = ctrl), 0.3 s settling not recorded.
   Remaining IMU spikes come from fingertip impacts on the object (rigid contacts) → recorder
   averages IMU over each 4 ms sample (like an IMU low-pass filter).
3. ~~Grasps too robust~~ → randomization in `src/dexsense/sim/randomize.py`; calibrated on 400 episodes:
   **51.5 % stable** (box 64 %, cylinder 36 %). Capsules/ellipsoids/spheres tip over in this top-down
   pinch (0–17 % stable) → left out, otherwise shape alone would predict the label.
   Known base rate: shape alone gives ~64 % accuracy → the proprio-only baseline must beat this.

## Dataset generator (2026-12-03)

`scripts/generate_dataset.py --out data/sim_a/v1 --n 3000 --workers 7` (resumable, parallel).
One `ep_XXXXX.npz` per episode + `index.csv` (all sampled parameters, label, diagnostics).
Streams (raw, noise-free — noise/dropout are added at training time):

| stream | rate | shape | note |
|---|---|---|---|
| proprio | 100 Hz | 56 | hand q, qd, target (16 each) + mount q, target (4 each) |
| tactile | 100 Hz | 4 × 16 × 3 | normal, shear, shear per taxel; mean over 10 ms |
| imu | 250 Hz | 5 × 6 | acc (incl. gravity) + gyro, fingertips + palm; mean over 4 ms |
| privileged | 100 Hz | 13 | object pose rel. palm, object velocity (upper-bound model only) |
| camera | 30 Hz | 96×96 RGB JPEG | rendered until end of lift |

~0.6 MB and ~10 s CPU per episode (rendering dominates) → 3000 episodes ≈ 1.8 GB, ~70 min on 7 cores.

**Consequence for training:** many failures already happen *during* the lift (object visibly drops,
tactile goes to zero). Input windows that include the full lift make prediction trivial for these.
Main setting: input up to **lift start** (= after grasp closure), plus an early-prediction curve over
cut-off times (grasp → lift end). This matches the TU Dresden setup (predict from pre-lift data).

## Training setup (2026-12-03)

1. `python scripts/build_cache.py data/sim_a/v1` → `data/sim_a/v1/cache/`: fixed window
   [lift start − 2.0 s, lift start + 1.5 s] per stream as float16/uint8 memmaps (~1.9 GB for 3000
   episodes, ~13 min), camera resampled to 10 Hz / 64 px, split 70/15/15 stratified by shape × label.
   Every episode is a new random object, so val/test objects are unseen instances.
2. `src/dexsense/data/sim_dataset.py`: history window W = 2.0 s ending at the **cut-off**
   (seconds after lift start; 0 = main setting). Model grid 50 Hz; IMU stays at 250 Hz into its encoder;
   vision 5 Hz frames. Noise (train: fresh per sample, eval: fixed per sample): joint pos 0.005 rad,
   joint vel 0.05 rad/s, tactile 0.02, acc 0.05 m/s² + per-episode bias, gyro 0.005 rad/s + bias,
   camera brightness/contrast jitter (train only). Per-channel normalization from train samples.
3. `src/dexsense/models/fusion.py`: encoder per modality → 64-d token at 50 Hz → concat (+ presence bit)
   → GRU(128) → logit. Tactile: shared per-finger MLP over the 4×4×C grid. IMU: strided 1-D conv.
   Vision: 4-layer CNN per frame. `modality_dropout` zeroes whole modalities in training.
4. `src/dexsense/variants.py`: 9 main variants (proprio in all) + sub-ablations
   (`tactile_normal`, `proprio_no_target`, `tactile_no_target`, `all_dropout`).
5. `scripts/train.py` (one run, model selection on val AUROC, test once) and
   `scripts/run_ablation.py` (variants × seeds, skips finished runs, writes `summary.csv`).

Smoke test on the first 448 episodes (3 epochs, numbers not meaningful): everything runs; proprio alone
already reaches AUROC ~0.89 → joint angles after closure carry a lot of grip information.

Compute estimate (CPU, 2100 train episodes): non-vision variants ~20 s/epoch → ~10 min per run;
vision variants ~2.5 min/epoch → ~1.5 h per run → vision runs better on Kaggle GPU.

## Dataset `data/sim_a/v1` (generated 2026-12-03)

3000 episodes, complete, 1.75 GB, 74 min on 7 workers. **51.3 % stable** (box 59.9 %, cylinder 42.6 %),
0 hand-table contacts, 156 camera frames per episode, identical phase timing (lift start 3.7 s).

- 92 % of failures have already dropped (< 5 cm rise) by the end of the lift → confirms that the main
  setting must cut off at lift start.
- Fingertip contact just before lift start (sample of 400): 27 % of failures have **no** fingertip in
  contact (missed grasp → easy), 73 % do (hard cases). Some stable grasps hold with only 0–1 fingertips,
  i.e. via the phalanges, which have no taxels yet → a reason to add phalanx/palm taxels later.

## Vision variants on Kaggle (2026-12-04)

Local CPU runs only the non-vision variants (`outputs/ablation_v1_local.log`). The 4 camera variants
(`vision`, `vision_imu`, `vision_tactile`, `all`) × 3 seeds run in
`notebooks/kaggle_vision_ablation.ipynb` (generated by `tools/build_notebooks.py` — edit that, not the .ipynb).

1. Push the repo (the notebook clones it from GitHub).
2. Kaggle → *Datasets → New Dataset*, upload the 9 files of `data/sim_a/v1/cache/` (~1.9 GB),
   private, e.g. `dexsense-sim-a-v1-cache`.
   (CLI alternative: `kaggle datasets init -p data/sim_a/v1/cache`, edit `dataset-metadata.json`,
   `kaggle datasets create -p data/sim_a/v1/cache`.)
3. *New Notebook → File → Import Notebook* (from GitHub URL or the .ipynb), *Add Input* = the dataset,
   *Accelerator* = GPU, *Internet* = on.
4. Optional: run cells 0–3 interactively to see the timing test, then *Save Version → Save & Run All*.
5. Download `runs_vision.zip` from the version's output, unzip into `outputs/runs/`, then
   `python scripts/run_ablation.py --summary-only` → one table with all variants.
   If a session dies: attach the old output as input, set `RESUME_FROM`, run again (finished runs skipped).

`scripts/train.py` takes `--device auto|cpu|cuda` (auto = CUDA if available).

## Results 1 — non-vision variants at cut-off 0 (lift start), 2026-12-07

3 seeds each, test set 452 episodes (`outputs/runs/v1/summary.csv`):

| variant | AUROC | acc | best epoch |
|---|---|---|---|
| proprio | **0.930 ± 0.006** | 0.853 ± 0.008 | 23 |
| + imu | 0.924 ± 0.013 | 0.853 ± 0.015 | 15 |
| + tactile | 0.919 ± 0.005 | 0.831 ± 0.012 | 6 |
| + tactile + imu | 0.916 ± 0.006 | 0.828 ± 0.013 | 4 |
| + privileged (object pose + velocity) | 0.927 ± 0.009 | 0.846 ± 0.009 | 17 |

**Reading:** at lift start the task is saturated by proprioception — even the privileged "upper bound"
is not better. Check with an oracle (gradient boosting on the *true sampled parameters*, same split):

| oracle input | test AUROC |
|---|---|
| all parameters incl. mass + friction | 0.926 |
| all except mass + friction | 0.842 |
| only shape + mass + friction | 0.668 |

→ Proprio after finger closure already encodes the grasp geometry as well as the true parameters do.
The remaining ~7 % AUROC is not observable before the load acts (mass/friction only matter once the
object is lifted) plus contact stochasticity. **No sensor can add information at cut-off 0** — the
ablation at lift start is uninformative by construction. Tactile variants also overfit early
(best epoch 2–6: 192 inputs/step on 2100 episodes).

**When do failures start to slip?** (object displacement relative to the palm after lift start)

| threshold | median onset (failures) | 10–90 % | stable grasps exceeding it |
|---|---|---|---|
| 5 mm | 0.14 s | 0.08–0.16 s | 67 % |
| 10 mm | 0.21 s | 0.13–0.25 s | 34 % |
| 30 mm | 0.51 s | 0.28–0.56 s | 2 % |

→ The informative window is the **first ~0.1–0.3 s of the lift**: the load is on the fingers (tactile
shear, IMU, joint deflection change) but the object has not visibly dropped yet. Planned next:
early-prediction sweep at cut-offs 0.05 / 0.1 / 0.15 / 0.2 / 0.3 s, where force-sensitive modalities
can actually differ from proprio and vision.

## Results 2 — cut-off sweep, non-vision variants, 2026-12-09

90 runs (5 variants × 6 cut-offs × 3 seeds), 2 s window ending at the cut-off, test set 452 episodes.
Raw: `outputs/runs/v1/sweep_all.csv`; figure: `docs/fig_cutoff_sweep_v1.png`.

![cut-off sweep](fig_cutoff_sweep_v1.png)

Test AUROC (mean of 3 seeds; std 0.001–0.008, larger at 0–0.05 s):

| variant | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|
| proprio | 0.930 | 0.923 | 0.924 | 0.930 | 0.944 | 0.956 |
| imu | 0.924 | 0.909 | 0.919 | 0.925 | 0.946 | 0.953 |
| tactile | 0.919 | 0.919 | 0.927 | **0.940** | 0.951 | 0.958 |
| tactile_imu | 0.916 | 0.917 | 0.926 | 0.933 | **0.958** | **0.962** |
| privileged (true object state) | 0.927 | 0.934 | 0.950 | 0.963 | 0.972 | 0.977 |

Gain over proprio, paired by seed (mean, min..max over 3 seeds):

| variant | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|
| tactile | +0.002 (0.000..+0.006) | **+0.010 (+0.008..+0.014)** | +0.008 (+0.002..+0.014) | +0.002 |
| tactile_imu | +0.001 | +0.004 | **+0.015 (+0.007..+0.021)** | +0.006 |
| imu | −0.005 | −0.005 | +0.002 | −0.003 |
| privileged | +0.026 | +0.033 | +0.029 | +0.021 |

Findings:
- **The informative window is real.** The privileged ceiling separates from proprio from 0.05 s on and
  the gap is largest at 0.15 s (+0.033) — exactly where failures start to slip (5 mm median 0.14 s).
- **Tactile helps only inside that window**: +0.010 at 0.15 s and +0.008 at 0.20 s, positive for all
  3 seeds; before 0.1 s it is slightly worse than proprio (overfitting, no signal yet), at 0.3 s the
  object has moved enough that proprio catches up. Tactile closes about 1/3 of the gap to privileged.
- **IMU alone adds nothing** over proprio at any cut-off; combined with tactile it gives the best
  value at 0.2 s (+0.015) — fingertip acceleration appears useful only together with contact location.
- Effects are small (≤ 0.015 AUROC) because proprio is a strong baseline in simulation: joint
  deflection under load is itself a force measurement (finger_kp = 1.0 position actuators).
- Overfitting persists: tactile models stop at epoch 4–6 (proprio 13–22), so the tactile numbers are
  likely a lower bound.

Next:
1. Vision variants on Kaggle at the same cut-offs (notebook ready, `CUTOFFS` list) — does vision see
   the slip before tactile does?
2. Regularize the tactile encoder (taxel dropout, weight decay, smaller per-finger MLP) and repeat at
   0.15 / 0.2 s — expected to widen the gap.
3. Make proprio less of a force sensor (stiffer fingers, or drop commanded targets) to test whether the
   tactile gain grows when joint deflection carries less load information.

## Results 3 — regularized tactile encoders, 2026-12-11

24 runs (cut-offs 0.15 / 0.20 s, 3 seeds). Test AUROC, mean ± std over seeds (validation AUROC in brackets):

| variant | 0.15 s | 0.20 s |
|---|---|---|
| proprio | 0.930 ± 0.004 (0.950) | 0.944 ± 0.001 (0.954) |
| tactile | 0.940 ± 0.001 (0.950) | 0.951 ± 0.006 (0.956) |
| tactile_reg | **0.944 ± 0.007 (0.956)** | 0.954 ± 0.004 (0.958) |
| tactile_pool | 0.934 ± 0.006 (0.952) | 0.946 ± 0.001 (0.956) |
| tactile_imu | 0.933 ± 0.003 (0.951) | **0.958 ± 0.006** (0.954) |
| tactile_imu_reg | 0.935 ± 0.004 (0.951) | 0.954 ± 0.005 (0.957) |
| tactile_imu_pool | 0.931 ± 0.006 (0.944) | 0.944 ± 0.004 (0.953) |

Paired bootstrap over the test episodes (1000 resamples, seed-averaged AUROC), difference to proprio, 95 % CI:

| variant | 0.15 s | 0.20 s |
|---|---|---|
| tactile | +0.011 [−0.004, +0.025] | +0.008 [−0.004, +0.020] |
| tactile_reg | **+0.015 [+0.005, +0.024]** | **+0.011 [+0.002, +0.020]** |
| tactile_imu | +0.004 [−0.012, +0.019] | **+0.015 [+0.004, +0.026]** |
| tactile_imu_reg | +0.005 [−0.007, +0.017] | +0.010 [−0.001, +0.022] |
| privileged | +0.033 [+0.020, +0.048] | +0.029 [+0.017, +0.044] |

- Regularization helps `tactile` slightly (+0.003..+0.004, within seed noise) but not `tactile_imu`; pooling is
  worse on test in all four comparisons.
- **Correction to Results 2:** all seeds share one test set, so "positive for all 3 seeds" understated the
  uncertainty. For plain `tactile` the gain over proprio is not distinguishable from zero. `tactile_reg` is the
  only variant whose CI excludes zero at both cut-offs, but CIs are uncorrected for 8 tactile comparisons and
  the validation gain is smaller (+0.004..+0.006).
- The privileged gap is clear, so there is information left that the sensors/models do not exploit.

## Results 4 — vision variants (Kaggle), 2026-12-11 — **INVALID as a test of vision, see below**

72 runs (4 variants × 6 cut-offs × 3 seeds). Test AUROC (3-seed mean):

| variant | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|
| proprio (ref.) | 0.930 | 0.923 | 0.924 | 0.930 | 0.944 | 0.956 |
| vision | 0.928 | 0.915 | 0.918 | 0.926 | 0.936 | 0.955 |
| vision_imu | 0.917 | 0.917 | 0.915 | 0.921 | 0.943 | 0.951 |
| vision_tactile | 0.924 | 0.918 | 0.917 | 0.936 | 0.951 | 0.961 |
| all | 0.926 | 0.924 | 0.922 | 0.930 | 0.954 | 0.963 |

**Bug: the newest camera frame is too old.** `SimGraspDataset` takes the 10 Hz frames of the window and keeps
every second one with `[::2]`, which drops the newest frame. Newest frame relative to lift start:

| cut-off | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|
| newest frame used | −0.2 s | −0.2 s | −0.1 s | 0.0 s | 0.0 s | +0.1 s |

So up to 0.2 s vision never saw the lift, while the other sensors run up to the cut-off. These runs only show that
images from *before* the lift add nothing over proprio; they say nothing about whether vision sees slip.
Non-vision results are unaffected. Fix: keep 30 Hz frames around the lift, newest frame <= cut-off, rerun.

### Camera fix (2026-12-11)
- `cam_v2.npy`: every 30 Hz frame from −0.4 to +0.5 s around the lift plus 0.2 s-spaced history; newest frame given to
  the model is always <= cut-off and at most ~34 ms old. Encoder frames are placed on the 50 Hz grid causally.
- Crop instead of downscale: 64×64 crop of the 96×96 frame around the hand. Approx. 6 mm/px instead of 9 mm/px, so
  10 mm of vertical slip is ~1.4 px instead of ~0.9 px. 5 mm (~0.7 px) stays sub-pixel: a limit of the recorded
  resolution that must be kept in mind when comparing vision with tactile at <= 0.15 s.
- Vision is rerun at all cut-offs under tag `v2cam`; non-vision baselines (tag `v1`) are unchanged. Old vision
  checkpoints (tag `v1`) need the code before this commit.

## Results 5 — vision with corrected camera (tag `v2cam`), 2026-12-14

72 Kaggle runs; replaces the vision numbers of Results 4. Reproduce with `scripts/compare_variants.py` (paired bootstrap,
2000 resamples of the 453 test episodes, AUROC averaged over 3 seeds; recomputed predictions match the Kaggle metrics).

| test AUROC | 0.00 | 0.05 | 0.10 | 0.15 | 0.20 | 0.30 |
|---|---|---|---|---|---|---|
| proprio | 0.930 | 0.923 | 0.924 | 0.930 | 0.944 | 0.956 |
| vision | 0.925 | 0.919 | 0.917 | 0.929 | 0.939 | 0.955 |
| vision_imu | 0.911 | 0.922 | 0.921 | 0.920 | 0.950 | 0.952 |
| vision_tactile | 0.925 | 0.916 | 0.917 | 0.936 | 0.951 | 0.960 |
| all | 0.923 | 0.921 | 0.922 | 0.933 | 0.954 | 0.962 |
| privileged | 0.927 | 0.934 | 0.950 | 0.963 | 0.972 | 0.977 |

![gain over proprio](fig_gain_v2cam.png)

| difference [95 % CI] | 0.15 s | 0.20 s |
|---|---|---|
| vision − proprio | −0.001 [−0.005, +0.003] | −0.005 [−0.011, +0.002] |
| tactile_reg − proprio | **+0.015 [+0.005, +0.024]** | **+0.011 [+0.002, +0.020]** |
| all − proprio | +0.003 [−0.011, +0.018] | +0.011 [+0.000, +0.022] |
| vision − tactile | −0.011 [−0.027, +0.003] | **−0.012 [−0.023, −0.002]** |
| vision − tactile_reg | **−0.015 [−0.025, −0.006]** | **−0.015 [−0.024, −0.007]** |
| vision_tactile − tactile | −0.004 [−0.010, +0.002] | +0.000 [−0.006, +0.005] |
| all − tactile_imu | −0.001 [−0.007, +0.006] | −0.004 [−0.009, +0.001] |
| privileged − all | **+0.030 [+0.016, +0.046]** | **+0.018 [+0.006, +0.032]** |

- This camera setup never beats proprio at any cut-off and adds nothing on top of tactile. Tactile beats it at 0.20 s;
  regularized tactile at 0.15 and 0.20 s.
- True object motion (privileged) is worth +0.03 already at 0.10 s. The camera model does not recover it.
- **Scope of the claim:** this is about *this* vision setup, not vision in general: 5 mm slip is sub-pixel, the hand
  occludes the object, the CNN is small, trained from scratch on 2100 episodes, and its global average pooling discards
  position, which is what slip changes. Vision was also not regularized/tuned, while `tactile_reg` was.
- CIs are not corrected for the many comparisons; `tactile_reg` was designed after seeing Results 2 on the same test
  set. On validation the tactile_reg gain is only +0.004..+0.006. A fresh test set is needed to confirm it.

Next candidates: (1) confirm on freshly simulated test episodes, (2) position-preserving vision encoder (spatial softmax),
(3) stiffer fingers so proprio carries less force information.

## Confirmation on fresh test episodes — plan fixed 2026-12-15, before generating the data

- Data: 1500 new episodes `data/sim_a/test2`, same generator and ranges, seeds 1 003 000 – 1 004 499 (v1 used
  1 000 000 – 1 002 999). No training, tuning or model selection on them; existing checkpoints only.
- **Primary comparisons (2):** `tactile_reg` − `proprio` at 0.15 s and at 0.20 s, AUROC averaged over 3 seeds, paired
  bootstrap over episodes. Confirmed at a cut-off if the 97.5 % CI (Bonferroni for two) excludes zero.
- Secondary (95 % CI, descriptive only): `tactile_imu` − `proprio` at 0.20 s, `vision` − `proprio`,
  `vision_tactile` − `tactile`, `privileged` − `all`.

## Results 6 — fresh test episodes (`data/sim_a/test2`, n = 1500), 2026-12-15

Existing checkpoints, no retraining. Differences in AUROC (3-seed average), paired bootstrap, 2000 resamples.

**Primary (plan above):**

| `tactile_reg` − `proprio` | old test set (n = 453) | fresh (n = 1500) | 97.5 % CI (fresh) |
|---|---|---|---|
| 0.15 s | +0.015 | **+0.005** | [+0.0002, +0.0104] |
| 0.20 s | +0.011 | **+0.004** | [+0.00005, +0.0087] |

Both formally meet the criterion, but only just: with 10 000 resamples the 0.20 s interval is [−0.00005, +0.0087]. We
treat 0.15 s as weakly confirmed and 0.20 s as undecided. The effect is about a third of the earlier estimate.

**Control added after seeing the primary result (exploratory):** `tactile_reg` also used weight decay 1e-2 (proprio: 1e-4).
`proprio_reg` = proprio with weight decay 1e-2:

| | 0.15 s [95 % CI] | 0.20 s [95 % CI] |
|---|---|---|
| proprio_reg − proprio | +0.001 [−0.001, +0.004] | +0.000 [−0.001, +0.001] |
| tactile_reg − proprio_reg | +0.004 [−0.0005, +0.008] | +0.004 [+0.0003, +0.008] |

Weight decay alone explains little of the gain, but against this fairer baseline it is no longer clear at 0.15 s.

**Secondary (95 % CI):**

| | 0.15 s | 0.20 s |
|---|---|---|
| tactile − proprio | +0.002 [−0.004, +0.007] | +0.001 [−0.005, +0.007] |
| tactile_imu − proprio | −0.000 [−0.006, +0.005] | +0.002 [−0.004, +0.007] (old test set: +0.015) |
| vision − proprio | −0.000 [−0.002, +0.002] | −0.000 [−0.003, +0.002] |
| vision_tactile − tactile | −0.000 [−0.003, +0.002] | −0.001 [−0.004, +0.002] |
| privileged − all | **+0.020 [+0.013, +0.028]** | **+0.017 [+0.011, +0.024]** |

**Conclusion.** In this setup no added sensor gives a practically relevant gain over proprio; tactile adds at most ~0.004–0.005
AUROC. These numbers supersede the gains in Results 2, 3 and 5. The limit is the setup (proprio includes commanded targets
and compliant fingers, i.e. an implicit force measurement), not proof that tactile sensing is useless in general.
*Update: Results 7 tested the "commanded targets" explanation and does not support it.*

## Experiment A2 — wrist force/torque and proprio without targets — plan fixed 2026-12-15, before training

- **Sensor:** MuJoCo `force` + `torque` at the weld mount–palm (`wrist_ft`), mean over 5 physics steps → 100 Hz, palm
  frame (x = down). Added to the existing episodes by deterministic re-simulation (`scripts/add_ft.py`), which aborts if
  proprio, tactile, IMU or object state differ from the stored data. Check: with the object held in the air, |Fx| equals
  hand weight (6.32 N) + object weight.
- **Noise:** white 0.1 N / 0.005 Nm per 100 Hz sample, per-episode bias 0.2 N / 0.01 Nm (objects weigh 0.5–3.9 N).
- **Variants** (all weight decay 1e-2, 3 seeds, cut-offs 0.15 and 0.20 s): `ft_reg`, `tactile_ft_reg`; without commanded
  targets `proprio_nt_reg`, `tactile_nt_reg`, `ft_nt_reg`, `tactile_ft_nt_reg`. Baselines: `proprio_reg`, `tactile_reg`.
- **Evaluation:** fresh test set `test2` (n = 1500). It was used once for Results 6, but no F/T or no-target model has
  been trained or tuned yet.
- **Primary (2):** `ft_reg` − `proprio_reg` at 0.15 s and 0.20 s; confirmed if the 97.5 % CI excludes zero.
- **Secondary (95 % CI, descriptive):** `tactile_nt_reg` − `proprio_nt_reg` (does tactile help once proprio has no implicit
  force?), `ft_nt_reg` − `proprio_nt_reg`, `tactile_ft_reg` − `ft`/`tactile`, remaining gap to `privileged`.

## Results 7 — wrist force/torque (Experiment A2), 2026-12-15

36 new runs (6 variants × 3 seeds × 2 cut-offs), trained on v1, evaluated on `test2` (n = 1500). Differences in AUROC
(3-seed average), paired bootstrap, 2000 resamples. The F/T input uses the same time slice as proprio and ends at the cut-off.

**Primary (plan above): confirmed at both cut-offs.**

| `ft_reg` − `proprio_reg` | difference | 97.5 % CI |
|---|---|---|
| 0.15 s | **+0.011** | [+0.005, +0.017] |
| 0.20 s | **+0.010** | [+0.005, +0.015] |

Every F/T seed is better than every proprio seed at both cut-offs.

| test AUROC | 0.15 s | 0.20 s |
|---|---|---|
| proprio_reg | 0.955 | 0.959 |
| tactile_reg | 0.958 | 0.963 |
| ft_reg | 0.965 | 0.969 |
| tactile_ft_reg | 0.967 | 0.971 |
| privileged | 0.973 | 0.977 |

**Secondary (95 % CI, descriptive, not corrected for multiple comparisons):**

| | 0.15 s | 0.20 s |
|---|---|---|
| ft_reg − tactile_reg | +0.007 [+0.002, +0.013] | +0.006 [+0.001, +0.011] |
| tactile_ft_reg − tactile_reg | +0.008 [+0.004, +0.013] | +0.008 [+0.004, +0.012] |
| proprio_nt_reg − proprio_reg | −0.000 [−0.004, +0.003] | +0.002 [−0.000, +0.005] |
| tactile_nt_reg − proprio_nt_reg | +0.002 [−0.002, +0.006] | +0.003 [−0.001, +0.007] |
| ft_nt_reg − proprio_nt_reg | +0.009 [+0.005, +0.013] | +0.008 [+0.004, +0.012] |
| tactile_ft_nt_reg − ft_nt_reg | +0.004 [+0.001, +0.007] | +0.001 [−0.001, +0.004] |
| privileged − ft_reg | +0.008 [+0.002, +0.013] | +0.008 [+0.003, +0.013] |
| privileged − tactile_ft_reg | +0.006 [+0.001, +0.012] | +0.006 [+0.000, +0.011] |

**Conclusions.**
- Wrist F/T is the first sensor with a clear gain. It closes a bit more than half of the gap between proprio and
  `privileged` (0.011 of 0.019 at 0.15 s, 0.010 of 0.018 at 0.20 s).
- Removing the commanded targets does not hurt proprio and does not make tactile more useful. This does **not** support
  the explanation in Results 6 that the targets (implicit force via tracking error) hide the tactile gain. Measured joint
  positions may still carry force information, because the grasp script is similar in every episode; this is not tested.
- The benefit of tactile on top of F/T is small and only visible in one of two cut-offs without targets.
- Likely reason for the F/T gain: the wrist sees the load that the hand actually carries during the lift, including contacts
  at the phalanges, where there are no taxels. Not tested separately.

**Limits.** Simulation only, idealized sensor (white noise + constant bias, no drift, cross-talk or cable forces), one
scripted lift motion. `test2` has now been used for two analyses. `privileged` is a reference, not a strict upper bound.
