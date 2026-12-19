# Experiment F — does the early warning turn into more successful grasps? (simulation)

## Plan — fixed 2026-12-18, before generating the episodes

**Question.** Experiment A2 showed that wrist F/T predicts grasp failure slightly better than proprioception alone
(+0.011 AUROC at 0.15 s). Does that translate into more successful grasps when the robot aborts and grasps again?

**Episodes.** 3000 new episodes (ids 5000–7999, never used before), same object and grasp randomization as Experiment A,
no camera. At c = 0.15 s and 0.20 s after lift start the simulation state is copied, and a second branch **regrasps**:
put the object down (0.4 s), open the hand (0.5 s), lift the palm clear (0.5 s), wait (0.3 s), then a new scripted grasp at
the object's current position with **new random grasp errors** (same ranges as the first grasp), lift and hold as before.
Label of the regrasp: same rule as before, relative to the object's resting height after release.
Code: `GraspEpisode.retry` in `src/dexsense/sim/grasp.py`, `scripts/generate_retry.py`.

**Predictors.** The trained models of Experiment A2, unchanged (`outputs/runs/v1`): `proprio_reg` and `ft_reg`, 3 seeds each,
predicted probability averaged over seeds. They see only data up to c, which is identical in both branches, so every policy
can be evaluated afterwards from the two branches.

**Policies.** Regrasp the fraction b of grasps with the lowest predicted stability; outcome = regrasp label for those,
otherwise the label without regrasp. References: never regrasp, random choice of the same fraction, perfect choice
(regrasp exactly the failures, at most b), always regrasp.

**Primary comparison (1).** Success rate of `ft_reg` − `proprio_reg` at c = 0.15 s and b = 0.40, 95 % CI from a paired
bootstrap over episodes (5000 resamples). Confirmed if the CI is above zero.

**Secondary (descriptive).** Success rate over b from 0 to 1 for all policies; c = 0.20 s; threshold policy
"regrasp if predicted stability < 0.5"; success of the regrasp itself among first-grasp failures and successes.

**What to expect.** The regrasp has about the same success rate as a first grasp, so a policy can only gain where it
replaces likely failures. An AUROC difference of 0.01 may change the success rate by well under one percentage point;
the comparison may be inconclusive even with 3000 episodes.

## Results F (2026-12-18)

3000 episodes, 50.4 % successful without regrasp. AUROC on these episodes: `proprio_reg` 0.944 / 0.956, `ft_reg` 0.961 / 0.967 (0.15 / 0.20 s).

![success rate over share of regrasps](figures/regrasp_curves.png)

| Share regrasped (0.15 s) | never | random | proprio | proprio + F/T | perfect choice |
|---|---|---|---|---|---|
| 20 % | 50.4 % | 47.7 % | 55.5 % | 55.3 % | 64.2 % |
| 40 % | 50.4 % | 45.0 % | 60.1 % | 60.1 % | 64.2 % |
| 60 % | 50.4 % | 42.4 % | 56.8 % | 56.9 % | 64.2 % |
| 100 % | — | 38.7 % | 38.7 % | 38.7 % | — |

- **The early warning works:** regrasping the 40 % most likely failures raises the success rate from 50.4 % to 60.1 %
  (random choice of the same share: 45.0 %). The best share is about 40–45 %, close to the threshold policy "regrasp if p < 0.5" (59.4 % / 60.0 %).
- **Primary comparison: not confirmed.** `ft_reg` − `proprio_reg` at 0.15 s, 40 %: **0.0 percentage points [−0.5, +0.4]**.
  At 0.20 s +0.1 [−0.4, +0.6]. The AUROC gain of F/T (+0.017 here) does not show up as more successful grasps.
- **Why:** the regrasp itself is weak. It succeeds in 39 % of cases, after a first failure only in 28 % (the object was hard to grasp
  and is often displaced on release), after a first success in 49 %. Both predictors find nearly the same failures; the cases where
  they disagree are borderline and gain little either way. "Perfect choice" (64 %) flattens after 15 % because the remaining
  failures would fail again.
- **Limit:** the second attempt is just another random grasp. A regrasp that uses what went wrong (e.g. tighter closure, re-centering)
  would make every caught failure worth more, and could make the predictor quality matter more.

## Experiment F2 — a regrasp that learns from the first attempt (plan fixed 2026-12-19, before the test run)

**Smart regrasp** (`GraspEpisode.retry(..., smart=True)`): after putting the object down and before opening, the hand
**feels** where the object is: midpoint between the thumb contact and the mean contact of the other fingertips (the robot knows
these points from joint angles and fingertip touch). If the thumb and at least one finger touch the object, the new grasp is
centred on the felt position (no random position error; the estimate brings its own). Otherwise the camera estimate with the
usual random error is used. The new grasp **squeezes harder** (closure 1.3 instead of 0.7–1.05). Height and yaw errors: random as before.

**Calibration** (episodes 9000–9399, not used for testing). Regrasp success after a first failure / success:
random 29 % / 49 %; firmer only 36 % / 57 %; halved position error (assumed, not measured) 44 % / 70 %; both 50 % / 79 %.
The touch estimate: equal weighting of all contacts was biased towards the three fingers (median error 1.8 cm, regrasp 34 % / 58 %);
the thumb–finger midpoint (final, median error 1.4 cm, error measured against the resting position after release) gives 36 % / 62 %.
The touch estimate is available after 27 % of first failures and 64 % of first successes. No further tuning.

**Test.** The same 3000 episodes as Experiment F (5000–7999), same first grasps (checked: identical labels and rise),
same predictions, same second-attempt grasp errors; only the regrasp is smart. Output `data/sim_a/retry_smart`.

**Primary comparisons** (paired bootstrap over episodes, 5000 resamples, 95 % CI; each confirmed if the CI excludes zero):
1. Success rate with smart − random regrasp, `proprio_reg` policy, c = 0.15 s, b = 0.40.
2. Success rate `ft_reg` − `proprio_reg` with smart regrasp, c = 0.15 s, b = 0.40.

**Secondary.** Curves over b for all policies; best b; c = 0.20 s; threshold policy; regrasp success split by whether the touch estimate was available.

**What to expect.** A gain of a few percentage points for (1). For (2) probably again close to zero.

## Results F2 (2026-12-19)

![success rate with smart regrasp](figures/regrasp_smart_curves.png)

| Share regrasped (0.15 s) | never | random choice | proprio | proprio + F/T | perfect choice |
|---|---|---|---|---|---|
| 20 % | 50.4 % | 50.1 % | 56.8 % | 56.6 % | 69.3 % |
| 40 % | 50.4 % | 50.1 % | 62.8 % | 63.3 % | 69.3 % |
| 50 % | 50.4 % | 49.8 % | 63.5 % | 64.2 % | 69.3 % |
| 60 % | 50.4 % | 49.3 % | 62.3 % | 62.9 % | 69.3 % |
| 100 % | — | 49.3 % | 49.3 % | 49.3 % | — |

- **Primary 1, smart − random regrasp (`proprio_reg`, 0.15 s, 40 %): +2.7 points [+1.8, +3.7], confirmed.** At 0.20 s +2.5 [+1.6, +3.4].
  The gain grows with the share regrasped (+5.6 at 60 %), because the smart regrasp also keeps more of the good grasps.
- **Primary 2, `ft_reg` − `proprio_reg` (smart regrasp, 0.15 s, 40 %): +0.5 points [−0.2, +0.9], not confirmed.** At 50 % +0.7 [+0.2, +1.5]
  (secondary, not corrected for multiple comparisons); at 0.20 s all CIs include zero.
- Regrasp success after a first failure 38 % (felt: 47 %, n = 366; not felt: 35 %, n = 1123), after a first success 60 % (felt 69 %, not felt 45 %).
  The touch estimate is available after 25 % of failures and 63 % of successes, as in the calibration.
- Best share to regrasp moves from 40–45 % to about 50 %; threshold policy "p < 0.5": 63.4 % (proprio), 64.3 % (F/T).

## Experiment F3 — react without letting go (plan fixed 2026-12-19, before the test run)

**Reaction** (`GraspEpisode.squeeze`): at c after lift start the fingers close further, to closure 1.3 within 0.2 s, while the lift
continues as scripted; then hold. Nothing else changes (checked: with the original closure the branch reproduces the run exactly).

**Calibration** (episodes 9000–9399): rescued failures / kept successes: closure 1.3 21 % / 95 %; 1.3 with 0.3 s lift pause 22 % / 95 %;
1.5 20 % / 91 %; 1.5 with pause 20 % / 92 %. Chosen: 1.3 without pause (simplest; differences are within noise).
Compared with the smart regrasp (36 % / 62 %), squeezing rescues fewer failures but almost never spoils a good grasp.

**Test.** The same 3000 episodes and predictions as F/F2. Output `data/sim_a/retry_squeeze`.

**Primary comparisons** (paired bootstrap over episodes, 5000 resamples, 95 % CI):
1. Squeeze − smart regrasp, `proprio_reg` policy, c = 0.15 s, b = 0.40.
2. Squeeze with the predictor (`proprio_reg`, b = 0.40) − always squeeze (b = 1). Tells whether the warning is needed at all for this reaction.

**Secondary.** Curves over b; `ft_reg` − `proprio_reg`; c = 0.20 s; a combined policy (lowest-ranked share b1 regrasp, the next share b2
squeeze), reported over a grid of (b1, b2) as exploration only.

**What to expect.** Squeezing should be better than the regrasp at large shares and may be close to "always squeeze", which would mean
the early warning matters little for this reaction (in simulation squeezing has no cost; on a real robot it can damage fragile objects).

## Results F3 (2026-12-19)

![success rate by reaction](figures/react_curves.png)

Squeezing rescues 19 % of failures and keeps 94 % of successes (0.15 s); squeezing every grasp gives 56.7 % (never react: 50.4 %).

| Reaction for the 40 % most likely failures (proprio, 0.15 s) | success |
|---|---|
| none | 50.4 % |
| squeeze | 54.5 % |
| random regrasp | 60.1 % |
| smart regrasp | 62.8 % |
| squeeze every grasp (no predictor) | 56.7 % |

- **Primary 1, squeeze − smart regrasp (b = 0.40): −8.3 points [−9.8, −7.0].** Not what we hoped: as a reaction to the warning, squeezing is much worse than regrasping.
- **Primary 2, squeeze on warning − always squeeze: −2.2 points [−3.4, −1.1].** Squeezing only the warned grasps is worse than squeezing all of them.
- **Why** (exploratory, split by predicted stability p, 0.15 s):

| p | grasps | failures among them | squeeze rescues | regrasp rescues |
|---|---|---|---|---|
| < 0.05 | 1017 | 97 % | 8 % | 34 % |
| 0.05–0.5 | 498 | 64 % | 36 % | 43 % |
| 0.5–0.95 | 740 | 20 % | 52 % | 52 % |
| > 0.95 | 745 | 5 % | 62 % | 47 % |

  The grasps the predictor is most sure about are failures where the object is already sliding out; squeezing cannot catch them,
  only a regrasp can. Squeezing rescues the failures that still look fine at 0.15 s, which a warning does not pick out.
- **Combined policy (exploration, not planned as a primary):** regrasp the lowest-ranked 35 %, squeeze the next 50 %: **65.3 %**
  (best smart regrasp alone 63.5 %). At 0.20 s: 40 % / 40 %, 64.6 %.
- F/T vs proprio for squeezing: all differences within ±0.6 points.
- Caveat: in simulation squeezing costs nothing. On a real robot, squeezing every grasp risks damaging soft or fragile objects;
  the predictor then decides who gets squeezed and who gets regrasped.
