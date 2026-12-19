# Noticing a failing grasp early — and what to do about it

*Project report, December 2026. Code, plans and all numbers: this repository.*

| Grasp that holds | Grasp that fails | Warning → abort → smart regrasp |
|---|---|---|
| ![stable grasp](media/stable.gif) | ![failed grasp](media/fail.gif) | ![regrasp](media/regrasp.gif) |

## Summary

A robot hand lifts an object, and a fraction of a second later the object starts to slip out. This project asks two questions:

1. **Which sensors reveal a failing grasp early?** In a MuJoCo simulation of an Allegro hand, models predict 0.15–0.20 s after lift
   start whether the object will still be held at the end. Joint sensing alone already reaches an AUROC of 0.955. **Wrist force/torque
   is the only sensor that adds a clear gain (+0.011)**; fingertip taxels add little, camera and IMU nothing measurable.
   On **10 000 real lifts** of 200 objects (TU Dresden dataset) the F/T gain is confirmed and about the same size (+0.007 within objects,
   +0.010 with the simulation metric).
2. **Does the early warning help?** Yes: aborting and regrasping the 40 % most likely failures raises the success rate in simulation
   **from 50 % to 60 %**, and to **63 %** when the regrasp uses what the hand felt. Regrasping clear failures and squeezing borderline
   ones reaches **65 %** (exploratory). The small F/T advantage in prediction **does not turn into more successful grasps**.

Every main comparison was written down in a plan and committed before its data or models existed. Where the results disagreed with
the hypotheses, they are reported as they came out.

## 1. Setup

**Simulation.** An Allegro hand (MuJoCo Menagerie) on a 4-DoF mount grasps a random box or cylinder from above (7–14 cm high,
50–400 g, friction 0.4–1.2). Grasp position, height, yaw and closing force are randomized so that about half of the grasps fail.
A grasp is *stable* if the object is lifted by more than 5 cm and still touches a fingertip after 3 s of holding.

| Sensor | Signal | Rate |
|---|---|---|
| Proprioception (always on) | joint positions, velocities, commanded targets, mount | 100 Hz |
| Vision | external RGB camera, 96 × 96 px | 30 Hz |
| IMU | acceleration + angular rate at fingertips and palm | 250 Hz |
| Tactile | 4 × 4 taxels per fingertip, normal + 2 shear | 100 Hz |
| Wrist force/torque | 6 axes between mount and palm | 100 Hz |

**Model.** One encoder per sensor, fused by a GRU over a 2 s window that ends at the cut-off (0.15 or 0.20 s after lift start).
Sensor noise is added in training and testing. 3000 episodes for development (training, validation, first test), 1500 new episodes for the final test,
3 seeds per variant.

**Why 0.15 s?** Failing grasps start to slip (5 mm relative to the palm) at a median of 0.14 s after lift start. Earlier, nothing in the
sensors can distinguish them; later, a reaction comes too late.

## 2. Which sensors help? (simulation)

| Test AUROC (1500 new episodes) | 0.15 s | 0.20 s |
|---|---|---|
| Proprioception | 0.955 | 0.959 |
| + tactile | 0.958 | 0.963 |
| + wrist F/T | **0.965** | **0.969** |
| + tactile + wrist F/T | **0.967** | **0.971** |
| + true object pose (reference, not a sensor) | 0.973 | 0.977 |

- **Wrist F/T: +0.011 [97.5 % CI +0.005, +0.017] at 0.15 s, +0.010 [+0.005, +0.015] at 0.20 s** (primary, fixed in advance).
  It closes about half of the gap to the reference that knows the true object state.
- **Tactile:** about +0.004, borderline. **Vision and IMU:** no measurable gain.
- **Why so little?** Proprioception is a strong baseline: a slipping object changes the joint load, which the position controllers
  reveal. Only once the load acts on the hand can other sensors add anything; at lift start proprioception already equals the reference.

Two things on the way are worth mentioning. A first vision result was **invalid**: a subsampling step dropped the newest camera frame,
so up to 0.2 s the camera never saw the lift. With all 30 Hz frames up to the cut-off, vision still added nothing measurable.
And in this camera setup 5 mm of slip is less than one pixel, so the vision result says more about the setup than about vision in general.

## 3. Does it hold on a real robot?

**TU Dresden grasp-stability dataset** ([DOI 10.25532/OPARA-1588](https://doi.org/10.25532/OPARA-1588)): 10 000 lifts of 200 objects with a
4-finger hand, wrist F/T and labels. Only robot, hand and F/T streams were used (4.3 GB read from 1.2 TB of zips with HTTP range requests).
Models were tested on objects they had not seen, and AUROC was computed within objects (only grasps of the same object are compared).

| AUROC | 0.15 s | 0.20 s |
|---|---|---|
| Proprioception | 0.916 | 0.925 |
| + wrist F/T | **0.923** | **0.932** |
| difference [97.5 % CI] | +0.007 [+0.004, +0.011] | +0.007 [+0.004, +0.010] |

- **Confirmed**: small, but present in all 5 cross-validation repeats; shuffled labels give 0.499.
- **Different from the simulation**: part of the gain is already in the forces *before* the lift (exploratory split: +0.005 before,
  +0.004 after the lift command). On the real robot, F/T also carries information about how the grasp was closed.

**PoseIt** (2-finger gripper, 3400 grasps, shaking after the grasp): a gain of +0.084 in the first half of the data did **not** repeat in
the second half (−0.001 [−0.051, +0.048]), which was evaluated with a plan fixed before downloading it. A different task, and a reminder
that small datasets give unstable answers.

## 4. What to do with the warning (simulation)

Three reactions, tested on 3000 new episodes. Each episode is simulated once without reaction and once per reaction, branching from the
exact simulation state at the moment of the decision, so every policy is compared on the same grasps.

![success rate by reaction](figures/react_curves.png)

| Reaction for the 40 % most likely failures (0.15 s, proprio predictor) | successful grasps |
|---|---|
| none | 50.4 % |
| squeeze harder, keep lifting | 54.5 % |
| regrasp: put down, open, grasp again with new random errors | 60.1 % |
| **smart regrasp**: feel the object before letting go, centre on it, squeeze harder | **62.8 %** (63.5 % at 50 %) |
| regrasp clearest 35 % + squeeze next 50 % (exploratory) | **65.3 %** |
| perfect choice of whom to regrasp (smart regrasp) | 69.3 % |

- **The warning works.** Choosing at random which grasps to redo lowers the success rate; choosing by the predictor raises it by 10 points.
- **Learning from the first attempt helps: +2.7 points [95 % CI +1.8, +3.7].** The thumb–finger midpoint locates the object to about 1.4 cm.
  It works only when the hand still touches the object, which is the case for a quarter of the failures.
- **Squeezing is no substitute for a regrasp (−8.3 points [−9.8, −7.0])**, and squeezing only on warning is worse than squeezing every grasp
  (−2.2 [−3.4, −1.1]). The clearest warnings are objects already sliding out: too late to squeeze. Squeezing rescues the failures that
  still look fine at 0.15 s. Hence the combination: regrasp clear failures, squeeze the uncertain ones.
- **Better prediction ≠ more success.** The F/T predictor is better (AUROC 0.961 vs 0.944 on these episodes), but the success rate differs
  by 0.0 points [−0.5, +0.4] with a random regrasp and +0.5 [−0.2, +0.9] with the smart one. Both predictors flag nearly the same grasps;
  where they disagree, the grasps are borderline and gain little either way.

## 5. Limits

- Simulation with rigid contacts: little slip vibration (which may hide the value of an IMU), idealized noise, two shapes, one scripted
  lift, taxels only on fingertips. Squeezing has no cost in simulation; real fragile objects would.
- The regrasp is scripted. A learned reaction could do better, and could make prediction quality matter more.
- Real data: one hand and one F/T sensor for the confirmation; the real experiments only predict, they do not react.

## 6. Open

**Fingertip tactile images on real data** (Experiment E, plan fixed in [`tud_plan.md`](tud_plan.md)): do the Digit 360 images of the
TU Dresden dataset add to proprioception + F/T? 800 trials are extracted on Kaggle; 143 are done, the data server is closed until early
January 2027. The evaluation is written and will run once all trials are in.

## Method notes

- **Plans before data.** Every primary comparison, its metric and its confidence interval were committed before the models were trained
  or the test data generated: [`ablation_plan.md`](ablation_plan.md), [`tud_plan.md`](tud_plan.md), [`poseit_plan.md`](poseit_plan.md),
  [`regrasp_plan.md`](regrasp_plan.md). Deviations and corrected claims are recorded there.
- **Fresh test data.** Simulation claims use 1500 (sensors) or 3000 (reactions) episodes never seen during development; reactions were
  tuned on separate calibration episodes.
- **Uncertainty.** Paired bootstrap over episodes (simulation) or over objects (real data).
- **Compute.** Everything except the vision models runs on a laptop CPU; vision models and the tactile extraction ran on Kaggle.
