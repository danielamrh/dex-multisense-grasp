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
| `sparsh_skin` | Sparsh-skin ([arXiv 2505.11420](https://arxiv.org/pdf/2505.11420)) | Allegro + 18 XELA uSkin pads (368 **magnetic** 3-axis taxels), Quest 3 teleop | **M**, J, force | ~4 h play data, 14 objects | unlabeled play; labeled sets not released | ✅ HF, 54 GB, no license stated |
| `grasp_stability` | Temporal Visuo-Tactile Learning for Dexterous Grasp Stability ([arXiv 2610.10283](https://arxiv.org/pdf/2610.10283)), TU Dresden | 4-finger hand + 4× **Digit 360** fingertips | V (external), VT, J, actions (+ Digit 360 extras, see below) | 10 000 grasps, 200 objects | grasp phases, post-lift stability | ✅ OPARA, CC BY-NC-ND, ~1.2 TB (see below) |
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

## Shortlist (first proposal, before checking)

| Role | Dataset | Why |
|---|---|---|
| Robot tactile, labeled grasping | `grasp_stability` | 10k grasps with success labels, Digit 360 extra channels |
| Magnetic tactile pretraining | `sparsh_skin` | only sizeable magnetic whole-hand dataset |
| Human V + tactile (+ sim benchmark) | `vtdexmanip` | data + code public, has an RL benchmark → links to old project |
| Human V + IMU + tactile | `tactidex` or `tactus` | IMU-based hand kinematics + pressure; check release |

## Shortlist — verified details (checked 2026-12-03 on project pages / repos)

### `grasp_stability` — TU Dresden, LASR Lab ✅ available
- **Download:** OPARA (TU Dresden repository), DOI [10.25532/OPARA-1588](https://doi.org/10.25532/OPARA-1588);
  20 zips `data01..data20.zip` (≈38–76 GB each) + object pictures + `archive_listing.txt`.
  Code: [github.com/lasr-lab/dexterous-grasp-stability](https://github.com/lasr-lab/dexterous-grasp-stability) (MIT),
  project page [lasr-lab.github.io/dexterous-grasp-stability](https://lasr-lab.github.io/dexterous-grasp-stability/).
- **License:** data **CC BY-NC-ND 4.0** (non-commercial, no redistribution of modified data — fine for research/portfolio, but derived datasets can't be republished).
- **Size:** ~**1.2 TB** total; one HDF5 per trial (~105–135 MB), `data/grasp_data/<object>/<timestamp>.h5`. A single zip (~500 trials) is a workable subset.
- **Hardware:** Tilburg Hand (4 fingers, 16 DoF) on xArm7; Digit 360 on thumb/index/middle/ring.
- **Streams per trial:**
  - RealSense D435i (external, static): RGB 640×480 JPEG + depth uint16 mm + intrinsics/extrinsics
  - Digit 360 ×4: tactile image (690×690), **audio 48 kHz stereo**, **IMU (acc, gyro, mag, quaternion)**, **pressure**
  - hand joint pos/vel/actions; xArm joint state, EE pose, **wrist force/torque**, actions
  - all asynchronous, timestamped on a common clock; images/proprio at 30 Hz. IMU/pressure rates not stated → check in a file.
  - **No** temperature or gas channels, although Digit 360 has those sensors.
- **Labels:** binary stability (lifted + held 3 s), auto-labeled via SAM 3 + manual check (92.3 % agreement); 47/53 % split;
  phases reach / grasp / lift / post_lift; per-object metadata (mass, size, material).
- **Note:** the paper reports audio/IMU/pressure add little beyond the tactile camera → open question we could test properly.

### `vtdexmanip` — ⚠️ available, details thin
- **Download:** OneDrive folder linked in the [GitHub README](https://github.com/LQTS/VTDexManip) (password-protected, password is given in the README). Pretraining code separate: `LQTS/VTDexManipPretraining`.
- **License:** code MIT; **data license not stated**.
- **Format/size:** not documented (only visible after opening the OneDrive folder).
- **Sensors:** per earlier secondary sources 20-FSR piezoresistive glove + egocentric HoloLens 2 — **not confirmed on the project page**; check paper ([OpenReview](https://openreview.net/pdf?id=jf7C7EGw21)).
- **Benchmark:** Isaac Gym (Preview, version unspecified), PPO, 6 tasks (bottle cap, faucet, lever slide, reorientation ×2, bimanual hand-over).
  Python 3.8, torch 2.0.1, tested Ubuntu 20.04 + RTX 3090 → **not runnable on our Windows/no-GPU setup** without Linux + NVIDIA GPU.

### `sparsh_skin` — ✅ available
- **Download:** [huggingface.co/datasets/facebook/sparsh-skin-dataset](https://huggingface.co/datasets/facebook/sparsh-skin-dataset); code [facebookresearch/sparsh-multisensory-touch](https://github.com/facebookresearch/sparsh-multisensory-touch) (not checked).
- **License:** **not stated** on the dataset card.
- **Size/format:** **54.3 GB**, pickle files: `<object>/<seq>/allegro/data.pkl`, `xela/{data.pkl, forces.pkl}`, plus `baseline/{allegro, realsense/color, xela}` and `urdf/`.
- **Streams:** XELA uSkin 368 taxels × 3-axis magnetic, resampled to 100 Hz; XELA force output; Allegro joint states; RealSense color (baseline part). **No IMU.**
- **Content:** 14 objects × ~10 sequences × ~2 min play data (unlabeled). Labeled downstream sets from the paper (force, pose, joystick, plug insertion) **not released** as far as visible.

### `tactidex` — ✅ available (no vision!)
- **Download:** Google Drive linked from [tactidex.github.io](https://tactidex.github.io/): `TactiDex_Output.zip` **45 GB** + `TactiDex_objects.zip` 138 MB. Download not tested.
- **License:** **not stated**.
- **Streams:** piezoresistive tactile glove, 162 elements, **17 Hz**; MANUS mocap glove (**IMU** fused with optical; raw IMU likely not exported); OptiTrack 8 cams @120 fps → wrist + object 6D poses; MANO fits; 49 object meshes.
  **No RGB / egocentric camera.**
- **Labels:** phase timestamps, task IDs, language descriptions, tactile-derived contact intervals. No slip labels found.
- **Scale:** 757 sequences, 10 subjects, 5.1 M frames.

### `tactus` — ❌ no dataset
Hardware paper only (16 × 6-axis IMU @200 Hz, 47 capacitive tactile sites, slip rig). No data or code release. Keep as design reference for an own glove.

## Updated conclusion

- **`grasp_stability` is the only dataset with vision + IMU + tactile (+ audio, pressure, F/T) on a robot hand, with grasp labels.**
  It covers the full project idea in one dataset. Costs: 1.2 TB (→ work on a subset of 1–3 zips), NC-ND license.
- `sparsh_skin` is the add-on for **magnetic** tactile (54 GB, unlabeled → self-supervised pretraining only).
- `tactidex` gives human pressure + kinematics but no vision; `vtdexmanip` needs Linux + NVIDIA GPU for its benchmark.

## First look at one `grasp_stability` trial (2026-12-03)

Access without downloading whole zips: OPARA's REST API supports HTTP range requests (the trials are deflate-compressed,
corrected 2026-12-17) → `scripts/fetch_grasp_stability.py` reads the zip directory remotely (~4 s) and pulls single
trials (~115 MB, ~1 min at ~1.7 MB/s). `data01.zip` = 486 trials / 57.9 GB / 10 objects.
`scripts/inspect_trial.py <file.h5>` prints label, phases and per-stream rates.

Inspected: `data01/apple/20260415_112100.h5` (schema 1.8), label 0 (unstable, auto = manual).

- **Length ~12.4 s**: reach 0 s → grasp 3.6 s → lift 7.7 s → recording ends at post_lift (12.4 s).
  → Only pre-lift + lift data are in the file; the label is about what happens afterwards.
- **~30 Hz streams**: RealSense RGB (JPEG bytes) + depth (331×480×640 uint16), Digit 360 tactile images
  (JPEG, ~29 Hz, all 4 fingers), Tilburg joint pos/vel/action (16 DoF, deg), xArm joints, EE pose, **F/T**, action.
- **Digit 360 serial channels — less than expected:**
  - **IMU only on middle + ring finger** (not thumb/index): raw acc, gyro, mag, aux at **~13 Hz**, quaternion ~3 Hz.
    Too slow for slip vibration; usable at most for finger orientation/motion.
  - `pressure.csv`: ~84.7 kPa + temperature ~38 °C → internal **barometric** pressure (6–16 Hz), not contact force.
  - `pressure_ap.csv`: 32–96 packets/s, each 2 channels × 25 uint16 values (hex) → effective ~0.8–2.4 kHz.
    Meaning not documented — likely the high-rate pressure/acoustic channel. **Most promising non-image channel.**
  - `gasht.csv` (ring only): **one** sample of temperature, pressure, humidity, gas → constant per trial, irrelevant.
  - Audio: WAV per finger (48 kHz), plus chunk index.
- **Timing:** all streams on one `perf_time` clock, but asynchronous with **gaps up to 0.3–0.7 s** → loader must
  resample/align (e.g. to 30 Hz with hold-last or interpolation) and mask gaps.
- Thumb and index have higher serial rates (16/96 Hz) than middle and ring (6/32 Hz) — probably USB bandwidth
  shared with the IMU streams.

## Next checks

- [x] inspect one `.h5`: IMU/pressure rates, sync, file layout
- [ ] fetch ~20 trials across objects (2–3 GB) incl. stable ones; check label balance and rate consistency
- [ ] decode `pressure_ap` (check toolkit.zip / repo code for meaning)
- [ ] storage plan for training: Kaggle with a 200–500 trial subset fetched by the script
- [ ] VTDexManip paper: confirm sensors and data format

## PoseIt — real data with wrist F/T and pressure arrays (checked 2026-12-16)

[arXiv 2209.05022](https://arxiv.org/abs/2209.05022), [GitHub](https://github.com/Robo-Touch/PoseIt): UR5e, WSG50 **2-finger** gripper,
OnRobot Hex wrist F/T. Grasp → move to a holding pose → shake; stability labeled by hand for every phase.

- **Access:** two zips on a public Google Drive, `gelsight.zip` (844 GB) and `weiss.zip` (764 GB), almost only images.
  Range requests work → `scripts/fetch_poseit.py` reads just the small CSVs (88 MB for all 1841 trials of `weiss.zip`).
  `gelsight.zip`: 1888 further trials (73 MB of CSVs), same streams without pressure. No trial is in both zips.
- **License:** unclear (README: CC BY-SA 4.0 and MIT badges, LICENSE file: CC0) → treated as CC BY-SA, no data in this repo.
- **Streams in `weiss.zip`:** F/T ~100 Hz, pressure 2 × 84 taxels ~10 Hz, gripper opening ~10 Hz, phase start times,
  labels, set grip force (5 / 15 / 80 N), target joint angles. Not fetched: `robot.csv` (joint positions and velocities, 1.3 MB
  per trial) and images. No IMU.
- **Checked:** 1841 of 1841 trials complete (CRC), no missing values, phases in order.
- **Labels:** 1729 trials with the object still in the gripper before shaking, 26 objects, 75 % stable.

| before shaking (pose phase) | stable while shaking | slip / drop |
|---|---|---|
| pass | 1295 | 229 |
| slip | 2 | 203 |

**Consequences for experiments**
- Time stamps are whole seconds → no cut-offs like 0.15 s. Question: does the grasp survive shaking, given all data before it?
- Objects differ a lot (14–100 % stable) → split by object, otherwise the model can just recognize the object.
- Trials that already slip in the pose phase are nearly always unstable → also report the hard part alone
  (pose = pass, 229 failures of 1524).
- F/T has a large constant offset that differs between trials (median Fz 80–296 N) → subtract the value before the grasp.
- 99 trials have no pressure signal at all.

## T-Rex — real dexterous teleoperation with fingertip wrenches (checked 2026-12-16, not downloaded)

[Project](https://tactile-reactive-dexterous.github.io/), [arXiv 2606.17055](https://arxiv.org/abs/2606.17055),
[Hugging Face](https://huggingface.co/datasets/zekaiwang/trex_dataset) (MIT, LeRobot v3.0). Two arms with 22-DoF five-finger hands,
5464 episodes, ~50 h, 207 objects; 741 `grasp_and_lifting` and 620 `lift_and_place` episodes.

- **Size:** 1.53 TB, but only 3.7 GB without videos (joint positions, targets, 6-axis wrench per fingertip, all 30 Hz).
- **Limits for us:** no stability label, no wrist F/T, wrenches are estimated from the tactile images.
- **Useful idea:** encode the net wrench per finger over a short time window instead of single taxels.

## TU Dresden `grasp_stability` without images — feasibility (checked 2026-12-17)

Question: can robot, hand and F/T data be loaded without the images, and do they fit the simulation question (Results 7)?

- **Correction:** the trials in the zips are *deflate-compressed* (about 91 % of the original size), not stored as written above.
- **Partial loading works:** robot, F/T, hand and phase data lie at the start of each HDF5 file. The first 0.33 MB of a trial are enough
  (instead of ~110 MB). Tested on 40 random trials from 4 zips: 13 MB in 7–9 s. All streams complete, no missing values.
- **Label:** in 35 of 40 trials also at the start. For the other 5 it is at the file end, which can be decoded on its own (0.3–1.5 MB more). Order of
  value and name varies → check all labels against the per-object totals in `dataset.csv` (`toolkit.zip`).
- **Not available this way:** tactile images, camera, audio. So only proprioception vs. proprioception + F/T can be compared.
- **Fit:** label = object stays in the hand during the 100 mm lift (manual, 47 % stable). 10 000 trials, 200 objects. F/T, arm and hand at
  ~30 Hz with exact time stamps, occasional gaps up to ~0.4 s. Motion starts 0.03–0.17 s after the `lift` stamp (median ~0.06 s), 95 mm are
  reached after ~1.0 s → define cut-offs relative to the measured start of motion; 0.2 s of lift = about 6 samples.
- **Main risk: light objects.** Median weight 0.28 N, F/T noise ~0.1 N per sample and axis. Simulated objects weigh 0.5–3.9 N.
  Objects above 0.5 N: 3192 trials (71 objects), above 1 N: 1450 trials (32 objects).
- **Full download:** roughly 4–5 GB of traffic, below 1 GB on disk (estimates).

## TU Dresden — tactile images without the whole file (checked 2026-12-17)

- **Layout:** per Digit 360 fingertip (index, middle, ring, thumb) one block of ~305 JPEG frames (690×690, ~25 Hz, 41–48 kB each), stored one after
  another in the HDF5 file (~14 MB per finger). The JPEG header (609 bytes) is the same for all frames and fingers. Also per finger: static pressure
  (~16 or ~7 Hz), two 100 Hz "pressure_ap" channels (hex strings), IMU (only some fingers), audio.
- **Jumping into the compressed file works:** decoding can start at a deflate block boundary anywhere (tested at 25 places of one trial, compared with the local copy).
- **But the first ~1 MB is incomplete:** 4–9 % of the bytes refer to the unknown 32 kB before the start point, and in JPEG data these references chain on.
  The missing bytes are not only the black background but also image content, so they cannot be reconstructed from the surrounding data.
  After about 1 MB of lead-in all bytes are known and the frames are exact.
- **Cost estimate:** per finger ~1 MB lead-in + ~45 kB per frame + a few small probes to find the right place. With 0.5–1 s of frames before the cut-off:
  about 2–3 MB per finger, **8–11 MB per trial**: ~10 GB for 1000 trials, ~100 GB for all 10 000. Little disk space if frames are reduced right away.
- **Not finished:** fingertip pressure tables (between the image blocks) were not tested; the search for block starts gets very slow inside the audio data
  and would need a faster implementation.

### Update 2026-12-18: loader built, cost too high

`scripts/fetch_tactile.py` finds each finger's image block through the audio references in the file start (the image block ends ~90 kB before the
audio), reads the frame table (address, size, time of every frame) and decodes the frames around the lift.
- **Correctness:** thumb of `apple/20260415_112100`: all 26 frames and all time stamps byte-identical with the local copy.
- **Cost:** the unknown bytes after a jump die out only after 1 MB (index, middle) up to more than 4.4 MB (ring, thumb). The thumb alone cost 19 MB
  (including retries); for the ring even 4.4 MB of lead-in were not enough. Estimate: 20–30+ MB per trial instead of the planned 8–11 MB, i.e. 16–24 GB
  for 800 trials. Experiment E was therefore **not run**; the 10 GB limit would allow only about 300–500 trials.
