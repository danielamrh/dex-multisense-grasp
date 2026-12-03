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

## Next checks

- [ ] download one `grasp_stability` zip (~58 GB) and inspect an `.h5`: IMU/pressure rates, sync, file layout
- [ ] decide storage: local disk vs Colab/Kaggle (1 zip ≈ Kaggle dataset limit?)
- [ ] VTDexManip paper: confirm sensors and data format
