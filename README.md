# dex-multisense-grasp

Which sensors help a dexterous robot hand notice early that a grasp will fail? This project measures what **vision,
IMU, tactile and wrist force/torque** sensing add on top of proprioception, in a MuJoCo simulation with an Allegro hand,
and checks the main finding on real robot data.

| Grasp that holds | Grasp that fails | Warning → abort → smart regrasp |
|---|---|---|
| ![stable grasp](docs/media/stable.gif) | ![failed grasp](docs/media/fail.gif) | ![regrasp](docs/media/regrasp.gif) |

*Simulated test grasps (MuJoCo, Allegro hand). Right: 0.15 s after lift start the predictor gives a 99 % failure risk; the hand
puts the object down, feels where it is, and grasps again, firmer. Example chosen to show a successful regrasp (it works in about 4 of 10 caught failures).
Rendered with [`scripts/render_video.py`](scripts/render_video.py).*

**Report:** [`docs/report.md`](docs/report.md): questions, results and limits of all experiments on two pages.

Successor to [`dex-manip-rl`](https://github.com/danielamrh/RL_projects) (Allegro hand, webcam demos → BC → SAC,
proprioception only).

> **Status (Dec 2026):** sensor ablation in simulation, confirmation on 10 000 real lifts, and reactions to the warning are done.
> Wrist force/torque predicts slightly better (sim and real), but the reaction matters far more: regrasping on warning raises success
> from 50 % to 63 % in simulation. Open: fingertip tactile images on real data (January 2027).

## Task

The hand reaches for a random box or cylinder, closes a randomized (sometimes bad) grasp, lifts and holds it.
From a 2 s sensor window ending shortly after lift start, a model predicts whether the object is still in the hand
at the end. About half of the grasps are stable.

| Sensor | Signal | Rate |
|---|---|---|
| Proprioception (always on) | joint positions, velocities, commanded targets, hand mount | 100 Hz |
| Vision | external RGB camera, 96×96 px | 30 Hz |
| IMU | acceleration + angular rate at 4 fingertips and palm | 250 Hz |
| Tactile | 4×4 taxels per fingertip, normal + 2 shear | 100 Hz |
| Wrist force/torque | 6 axes between arm mount and palm | 100 Hz |

Each sensor has its own encoder, followed by a GRU and a classifier. Sensor noise is added during training and testing.

## Results (simulation)

Test AUROC on 1500 newly generated episodes (3000 episodes for training, validation and the first test set), mean of
3 seeds. The time is how long after lift start the sensor input ends.

| Input | 0.15 s | 0.20 s |
|---|---|---|
| Proprioception | 0.955 | 0.959 |
| + tactile | 0.958 | 0.963 |
| + wrist F/T | **0.965** | **0.969** |
| + tactile + wrist F/T | **0.967** | **0.971** |
| + true object pose and velocity (reference, not a real sensor) | 0.973 | 0.977 |

- **Wrist force/torque is the only sensor with a clear gain**: +0.011 at 0.15 s (97.5 % CI [+0.005, +0.017]) and +0.010
  at 0.20 s ([+0.005, +0.015]). This comparison was fixed before training.
- **Tactile adds little**: about +0.004, borderline significant.
- **Vision and IMU add nothing measurable** over proprioception in this setup.
- **Timing matters**: at lift start proprioception already matches the reference with the true object state.
  Extra sensors can only help once the load acts on the hand.

The first four rows use the same weight decay; the reference model uses a weaker one.

**Limits:** simulation only, with rigid contacts (little slip vibration, which may hide the value of an IMU), idealized
sensor noise, two object shapes, one scripted lift motion, and taxels only on the fingertips.

Full history, including analysis plans, a camera timing bug and corrected claims:
[`docs/ablation_plan.md`](docs/ablation_plan.md).

## Using the warning: abort and regrasp (simulation)

At 0.15 s after lift start the robot aborts the grasps its predictor considers most likely to fail, puts the object down and grasps again
(3000 new episodes, plan fixed before the run: [`docs/regrasp_plan.md`](docs/regrasp_plan.md)).

![success rate over share of regrasps](docs/figures/regrasp_curves.png)

- **Regrasping the 40 % most likely failures raises the success rate from 50 % to 60 %** (random choice: 45 %).
- **Wrist F/T makes no difference here** (0.0 percentage points, 95 % CI [−0.5, +0.4]) although it predicts slightly better: the regrasp
  succeeds in only 28 % of the caught failures, so small gains in prediction quality hardly matter.

**A regrasp that learns from the first attempt** (Experiment F2, same 3000 episodes): before letting go, the hand feels where the object is
(midpoint of thumb and finger contacts) and centres the new grasp there; it also squeezes harder.

![success rate with smart regrasp](docs/figures/regrasp_smart_curves.png)

| Regrasp 40 % most likely failures (0.15 s) | random regrasp | smart regrasp |
|---|---|---|
| success rate (never regrasp: 50.4 %) | 60.1 % | **62.8 %** (best share 50 %: 63.5 %) |
| regrasp success after a first failure / success | 28 % / 49 % | 38 % / 60 % |

- **Smart regrasp: +2.7 percentage points, 95 % CI [+1.8, +3.7] (confirmed).** It helps most when the hand can still feel the object
  (47 % after a failure, 69 % after a success); after many failures the thumb has already lost contact.
- **Wrist F/T: +0.5 points [−0.2, +0.9], not confirmed.** With a better regrasp the F/T policy is slightly ahead at larger shares
  (+0.7 [+0.2, +1.5] at 50 %, exploratory), but the gain stays below one point.

**React without letting go** (Experiment F3): squeeze harder instead of regrasping.

![success rate by reaction](docs/figures/react_curves.png)

- Squeezing the 40 % warned grasps gives only 54.5 % (smart regrasp 62.8 %; difference −8.3 points [−9.8, −7.0]), and squeezing *every*
  grasp is better still (56.7 %). The clearest warnings are objects already sliding out: too late to squeeze, only a regrasp saves them.
  Squeezing helps the failures that still look fine at 0.15 s.
- Best in this simulation (exploratory): **regrasp the 35 % clearest warnings and squeeze the next 50 % → 65.3 %**, from 50.4 % without reaction.
  Squeezing is free here; on a real robot it can damage fragile objects.

## Results (real robot)

[TU Dresden grasp stability](https://doi.org/10.25532/OPARA-1588): 10 000 grasps of 200 objects with a 4-finger hand. Same question as in simulation:
does the object stay in the hand during the lift? Tested on objects the model has not seen, comparing only grasps of the same object (0.5 = guessing).

| AUROC | 0.15 s | 0.20 s |
|---|---|---|
| Proprioception | 0.916 | 0.925 |
| + wrist F/T | **0.923** | **0.932** |
| difference (97.5 % CI) | +0.007 [+0.004, +0.011] | +0.007 [+0.004, +0.010] |

- **Wrist force/torque helps on real data too, but only a little.** Plan and model were fixed before any force/torque model was trained.
  With the metric used in simulation the gain is +0.010 at both times, almost the same as there.
- **The gain is partly there before the object is lifted.** A follow-up check (exploratory) split the signal at the lift command: forces from before add about
  +0.005, the change afterwards about +0.004 (partly overlapping). In simulation the gain appeared only once the load acted.
- Only robot, hand and F/T data were used. The tactile images of the dataset were not evaluated.

Plan and all numbers: [`docs/tud_plan.md`](docs/tud_plan.md).

### A different task: shaking

[PoseIt](https://github.com/Robo-Touch/PoseIt): 3400 real grasps of 26 objects with a 2-finger gripper. Question: does a grasp that looks stable
survive shaking? Tested on objects the model has not seen, comparing only grasps of the same object (0.5 = guessing).

| AUROC | first half (1729 grasps) | second half (1671 grasps) |
|---|---|---|
| gripper opening, force, holding pose | 0.560 | 0.638 |
| + wrist F/T | 0.643 | 0.637 |
| difference (95 % CI) | +0.084 [+0.007, +0.145] | **−0.001 [−0.051, +0.048]** |

- **The gain from the first half did not repeat** in the second half, which was evaluated with the same model and a plan fixed before the download.
- **Pressure arrays** (first half only): no gain shown.
- The task differs from the simulation and the TU Dresden data: shaking instead of the first moments of the lift.

Plan, deviations and all numbers: [`docs/poseit_plan.md`](docs/poseit_plan.md).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[sim,dev]"

# Allegro hand model (only this folder of MuJoCo Menagerie)
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set wonik_allegro
```

## Reproduce

Data and trained models are not in the repo. The main comparison runs on CPU:

```bash
# 1. Training data (about 75 min on 7 cores, 1.8 GB) and 1500 fresh test episodes
python scripts/generate_dataset.py --out data/sim_a/v1 --n 3000 --workers 7
python scripts/generate_dataset.py --out data/sim_a/test2 --start 3000 --n 1500 --workers 7

# 2. Training caches, then wrist force/torque
python scripts/build_cache.py data/sim_a/v1
python scripts/build_cache.py data/sim_a/test2 --test-only
python scripts/add_ft.py data/sim_a/v1 --workers 7
python scripts/add_ft.py data/sim_a/test2 --workers 7

# 3. Train (3 seeds each) and compare on the fresh episodes
python scripts/run_ablation.py --cache data/sim_a/v1/cache --cutoffs 0.15 0.2 --variants proprio_reg tactile_reg ft_reg tactile_ft_reg privileged
python scripts/compare_variants.py --cache data/sim_a/test2/cache --fresh --roots outputs/runs/v1 --out outputs/compare_test2
```

Data generation and training can be interrupted: the same command skips finished episodes and runs. Vision variants
need a GPU to be practical, see [`notebooks/kaggle_vision_ablation.ipynb`](notebooks/kaggle_vision_ablation.ipynb).
TU Dresden (about 4.4 GB of traffic, 0.4 GB on disk): `scripts/fetch_grasp_lowdim.py`, then `scripts/train_tud.py build`, `run`, `eval`.
PoseIt: `scripts/fetch_poseit.py`, `scripts/build_poseit.py`, `scripts/train_poseit.py`. All simulation variants are listed in [`src/dexsense/variants.py`](src/dexsense/variants.py).

## Layout

```
docs/            experiment log, dataset survey, literature
src/dexsense/
  sim/           MuJoCo scene, scripted grasp, randomization, sensor recorder
  data/          training cache and PyTorch dataset (sensor noise, cut-off)
  datasets/      loader for real data (TU Dresden, PoseIt)
  models/        encoders per sensor + GRU fusion
  variants.py    sensor combinations
scripts/         generate, cache, train, compare, inspect
notebooks/       Kaggle notebook (generated by tools/build_notebooks.py)
data/, outputs/  local only (git-ignored)
```

## Next

1. **Real data:** the Digit 360 tactile images of the TU Dresden dataset (Experiment E): 800 trials extracted on Kaggle, 143 done; the data
   server is closed until early January 2027, then the planned evaluation runs ([`docs/tud_plan.md`](docs/tud_plan.md)).
   Notes on datasets: [`docs/datasets.md`](docs/datasets.md), papers: [`docs/literature.md`](docs/literature.md).
2. **Simulation:** taxels on phalanges and palm, stiffer fingers, a vision encoder that keeps position information.
