# Dataset survey — vision + IMU + tactile (and beyond) for dexterous grasping

Status: first pass, 2026-12-03. Built from web/arXiv search; **download links, licenses and
exact sizes still have to be checked on each project page** before we commit to a dataset.
Column "Verified" says how far that check has gone.

Legend — modalities: **V** RGB(-D) video · **IMU** inertial · **P** pressure/piezoresistive ·
**M** magnetic (3-axis) · **VT** vision-based tactile (GelSight/Digit) · **J** hand joints ·
**O** object 6D pose · **A** audio · **other** = temperature, gas, eye tracking, ...

## A. Robot hands with tactile sensing

| Key | Dataset | Embodiment | Modalities | Size | Labels | Verified |
|---|---|---|---|---|---|---|
| `sparsh_skin` | Sparsh-skin ([arXiv 2505.11420](https://arxiv.org/pdf/2505.11420)) | Allegro + 18 XELA uSkin pads (368 **magnetic** 3-axis taxels), Quest 3 teleop | **M**, J, force | ~4.6 h, 140 seq. play data, 14 objects | play (self-supervised) + labeled eval sets | paper; HF/ModelScope host per catalog, license unclear |
| `grasp_stability` | Temporal Visuo-Tactile Learning for Dexterous Grasp Stability ([arXiv 2610.10283](https://arxiv.org/pdf/2610.10283)), TU Dresden | 4-finger hand + 4× **Digit 360** fingertips | V (external), VT, J, actions (+ Digit 360 extras, see below) | 10 000 grasps, 200 objects | grasp phases, post-lift stability | paper says public release; link not yet found |
| `hrdexdb` | HRDexDB ([project](https://snuvclab.github.io/HRDexDB/), [arXiv 2604.14944](https://arxiv.org/abs/2604.14944)) | human + Inspire/Allegro/… hands (4–5 embodiments) | V (multi-view), J, O, P (Inspire hand only) | 1.4k–3.2k trials, 100 objects (sources differ) | success **and failure** | paper; IMU only in teleop gear (Xsens + Manus), tactile missing for human/Allegro |
| `vint6d` | VinT-6D ([arXiv 2501.00510](https://arxiv.org/pdf/2501.00510)) | sim + real, whole-hand taxels (620/679 taxels) | V, P (taxel arrays), J, O | large, mostly sim | in-hand object 6D pose | paper; MuJoCo taxel model in appendix — useful for sim |
| `dex_mptd` | Dex-MPTD / TacCompress ([arXiv 2505.16289](https://arxiv.org/html/2505.16289v2)) | dexterous hand, multi-point array tactile | P, J | ? | compression benchmark | title/abstract only |
| `dexremo` | DexRemo ([arXiv 2611.15981](https://arxiv.org/pdf/2611.15981)) | force-sensing hand platform | force, ? | ? | removal tasks | title only |

## B. Human hands (gloves / wearables) — for learning from human demonstrations

| Key | Dataset | Sensors | Modalities | Size | Verified |
|---|---|---|---|---|---|
| `opentouch` | OpenTouch ([project](https://opentouch-tactile.github.io), [arXiv 2512.16842](https://arxiv.org/abs/2512.16842v1)) | FPC tactile glove + hand-tracking glove + smart glasses | V (egocentric), P (full hand), J, **head motion**, **eye tracking**, **A** | ~5 h raw, ~2.9k clips, 14 environments | paper says release planned — check |
| `vtdexmanip` | VTDexManip ([project](https://lqts.github.io/VTDexManip), ICLR 2025) | 20-FSR piezoresistive glove + HoloLens 2 egocentric cam | V, P, (hand pose) | 2 032 seq., 565k frames, 10 tasks, 182 objects; + Isaac Gym Shadow-Hand benchmark | code+data on GitHub `LQTS/VTDexManip` |
| `tactidex` | TactiDex ([arXiv 2607.09190](https://arxiv.org/pdf/2607.09190)) | pressure glove (17 Hz) + mocap glove (**IMU** fused with optical) + OptiTrack | P, J (200 Hz), **IMU** (inside glove), O | ? | slip / rolling / stable-grasp labels (secondary source) |
| `egotactile` | EgoTactile ([arXiv 2606.09243](https://arxiv.org/pdf/2606.09243)) | pressure glove + egocentric camera | V, P | ? | title/abstract only |
| `tactus` | Tactus glove ([arXiv 2610.39076](https://arxiv.org/pdf/2610.39076)) | **IMU on each phalanx** + tactile + RGB-D, EKF fusion | V, **IMU**, P, J | ? | system paper — dataset release unknown. **Closest match to V+IMU+tactile.** |
| `osmo` | OSMO glove ([arXiv 2512.08920](https://arxiv.org/pdf/2512.08920)) | 12 × 3-axis **magnetic** sensors (normal + shear) + RealSense D435 | V, **M**, J (HaMeR) | no standalone dataset found | open-source hardware; TactAlign ([2602.13579](https://arxiv.org/pdf/2602.13579)) uses it |
| `stag` | STAG (Sundaram et al., [Nature 2019](https://www.nature.com/articles/s41586-019-1234-z)) | 548-sensor piezoresistive glove | P | 135k frames, 26 objects | classic baseline |
| `adl21` | ADL tactile signatures ([PMC8068022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8068022)) | Tekscan glove | P | 21 ADLs × 22 subjects | open |

## C. "Other" sensors worth knowing

- **Digit 360** (Meta FAIR, [arXiv 2411.02479](https://ar5iv.labs.arxiv.org/html/2411.02479)): one fingertip with
  vision-based tactile **plus IMU, contact microphones (to ~10 kHz), static pressure, thermistors and gas sensors**.
  → If the TU Dresden grasp-stability data includes the non-image channels, it is the only dataset we found with
  IMU *inside* the tactile sensor + audio + temperature in a grasping setting. **Priority to check.**
- **AnySkin / ReSkin** (magnetic skin, [arXiv 2409.08276](https://arxiv.org/html/2409.08276v2)): cheap (<$30), open hardware;
  no large public grasping dataset found → good candidate for *own* hardware later.
- Catalog: [Awesome-Tactile-Hands / "Taxel Atlas"](https://github.com/Yuxiang-Ma/Awesome-Tactile-Hands) — filterable list of
  whole-hand tactile datasets (gloves + robot hands). Use it to extend this table.

## Gaps observed

1. **No dataset found that has V + IMU + tactile on a *robot* hand together.** IMUs appear either in human
   mocap gloves (TactiDex, Tactus, HRDexDB teleop) or inside Digit 360.
2. Magnetic tactile data on hands exists mainly as **play data** (Sparsh-skin), not labeled grasping.
3. Many 2026 datasets are "release planned" — availability is the main risk.

## Shortlist (proposal)

| Role | Dataset | Why |
|---|---|---|
| Robot tactile, labeled grasping | `grasp_stability` | 10k grasps with success labels, Digit 360 extra channels |
| Magnetic tactile pretraining | `sparsh_skin` | only sizeable magnetic whole-hand dataset |
| Human V + tactile (+ sim benchmark) | `vtdexmanip` | data + code public, has an RL benchmark → links to old project |
| Human V + IMU + tactile | `tactidex` or `tactus` | IMU-based hand kinematics + pressure; check release |

## Next checks (per dataset)

- [ ] download link + license + file format + total size (disk budget!)
- [ ] sampling rates and synchronization between streams
- [ ] which embodiment / sensor layout exactly
- [ ] labels available for grasp success / stability / slip
