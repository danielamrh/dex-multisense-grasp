# dex-multisense-grasp

Dexterous grasping with **vision, IMU and tactile sensing** (pressure, magnetic, vision-based tactile).
Successor to [`dex-manip-rl`](https://github.com/danielamrh/RL_projects) (Allegro hand, webcam demos → BC → SAC,
proprioception only) — this time the question is *what touch and inertial sensing add on top of vision*.

> Status: project setup + literature/dataset survey (Dec 2026). No code results yet.

## Plan (draft)

1. **Survey** — literature and datasets → [`docs/literature.md`](docs/literature.md), [`docs/datasets.md`](docs/datasets.md)
2. **Pick data** — shortlist one robot-tactile and one human-glove dataset, write loaders into a common format
   (`src/dexsense/datasets/`)
3. **Baseline question** — e.g. grasp-stability prediction: vision only vs. vision + tactile vs. + IMU
4. **Own contribution** — tbd after step 3 (sim tactile in MuJoCo, modality dropout, cross-sensor transfer, ...)

## Layout

```
docs/       literature + dataset notes
src/dexsense/
  datasets/ loaders → common sample format (rgb, imu, tactile, joints, label)
configs/    experiment configs
scripts/    download / preprocessing helpers
notebooks/  exploration
tests/
data/       local datasets (git-ignored)
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -e ".[dev]"         # add ".[sim]" for MuJoCo
```
