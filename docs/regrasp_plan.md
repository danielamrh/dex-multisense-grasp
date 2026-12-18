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
