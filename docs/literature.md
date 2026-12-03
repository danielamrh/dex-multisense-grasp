# Literature notes

First pass, 2026-12-03. Grouped by question. ✅ = read/checked abstract, ☐ = to read.
Datasets are covered separately in [datasets.md](datasets.md).

## 1. Does touch help dexterous grasping beyond vision?

- ✅ **VTDexManip** (ICLR 2025) — even *sparse binary* tactile signals improve RL policies by ~20 %;
  joint visual-tactile pretraining on human data helps generalization. Isaac Gym, Shadow Hand.
- ✅ **Temporal Visuo-Tactile Learning for Dexterous Grasp Stability** ([2610.10283](https://arxiv.org/pdf/2610.10283)) —
  predicts post-lift stability from pre-lift observations; visuo-tactile gate 82.0 % vs 71.5 % for vision+proprioception
  on 20 held-out objects. → concrete, reproducible baseline question.
- ☐ **Tac2Pix** ([2606.08765](https://arxiv.org/pdf/2606.08765)) — fusing tactile into image space.
- ☐ **FELT** ([2607.20683](https://arxiv.org/pdf/2607.20683)) — generating tactile signals from vision.
- ☐ **OccluDex** ([2609.39017](https://arxiv.org/pdf/2609.39017)) — 3D visuo-tactile representation under self-occlusion.
- ☐ Survey: **Learning Physical Interaction: tactile- and force-aware robot learning** ([2608.07558](https://arxiv.org/pdf/2608.07558)) — read first for overview.

## 2. Tactile representations / foundation models

- ✅ **Sparsh-skin** ([2505.11420](https://arxiv.org/pdf/2505.11420)) — self-supervised encoder for magnetic skin on Allegro.
- ☐ **Sparsh-X** ([2506.14754](https://arxiv.org/html/2506.14754v1)) — multisensory (Digit 360: image, audio, IMU, pressure) representation.
- ☐ **Dexterity from Touch / T-Dex** ([2303.12076](https://arxiv.org/pdf/2303.12076)) — tactile pretraining from robot play, Allegro + XELA.
- ☐ **HyperTaxel** ([2408.08312](https://arxiv.org/pdf/2408.08312)) — super-resolution for taxel signals.

## 3. Sensors

- ✅ **Digit 360** ([2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479)) — multimodal fingertip (vision tactile, IMU, mic, pressure, temperature, gas).
- ✅ **AnySkin** ([2409.08276](https://arxiv.org/html/2409.08276v2)) / **ReSkin** ([2111.00071](https://arxiv.org/pdf/2111.00071.pdf)) — cheap magnetic skin; cross-instance transfer 13 % drop vs 43 % (ReSkin).
- ✅ **OSMO** ([2512.08920](https://arxiv.org/pdf/2512.08920)) — open-source magnetic tactile glove, 12 × 3-axis, shear + normal.
- ☐ **SoTa** soft tactile skins ([2610.02338](https://arxiv.org/pdf/2610.02338)).

## 4. Human → robot transfer with touch

- ✅ **TactAlign** ([2602.13579](https://arxiv.org/pdf/2602.13579)) — aligns human glove (OSMO) tactile with robot tactile.
- ☐ **GIFT** ([2609.14173](https://arxiv.org/pdf/2609.14173)) — glove forces → robot hand *without* tactile sensors.
- ☐ **DexMani** ([2608.00554](https://arxiv.org/pdf/2608.00554)) — 256-ch glove + Manus for rotation.
- ☐ **Tactus** ([2610.39076](https://arxiv.org/pdf/2610.39076)) — IMU-per-phalanx glove fused (EKF) with egocentric pose. Relevant to my IMU background (thesis: IMU+UWB arm pose).

## 5. Tactile simulation / sim-to-real (connects to the old `dex-manip-rl` MuJoCo setup)

- ✅ **Blind grasping with sparse tactile** ([2606.11767](https://arxiv.org/html/2606.11767v2)) — Real2Sim2Real; contact-onset timing calibration is key; sparse/binary touch transfers best.
- ✅ **Zero-shot force-based grasping** (ByteDance Seed, [2601.02778](https://arxiv.org/html/2601.02778v1)) — dense virtual tactile units (distance-based) + joint torque, asymmetric PPO.
- ✅ **RevoSim** ([2611.08939](https://arxiv.org/pdf/2611.08939)) — 285 piezoresistive taxels + 5 visuotactile tips in sim.
- ☐ **VinT-6D** appendix — per-taxel force sensor model in MuJoCo (cheap to replicate on our Allegro scene).
- ☐ **TACTO** ([2012.08456](https://arxiv.org/pdf/2012.08456)) — simulator for vision-based tactile (DIGIT).

## Open questions to decide the project direction

1. Real data (analysis/representation learning on datasets) vs. sim (RL with simulated taxels) vs. both?
2. Which tactile modality first: pressure arrays (common, sim-friendly) or magnetic 3-axis (shear!)?
3. Where does the IMU enter: wrist/finger IMU on the hand, IMU in the glove (human demos), or Digit 360's internal IMU (slip/vibration)?
