"""Generate the Kaggle notebooks in notebooks/ (this file is the source of truth for their cells).

    python tools/build_notebooks.py
"""

import json
from pathlib import Path

NB_DIR = Path(__file__).resolve().parent.parent / "notebooks"
GH = "danielamrh/dex-multisense-grasp"


def md(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.strip("\n").splitlines(keepends=True)}


def code(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.strip("\n").splitlines(keepends=True)}


VISION_ABLATION = [
    md(f"""
# Experiment A · vision variants on Kaggle GPU

Trains the camera variants of the sensor ablation (grasp-stability prediction in simulation) over
several prediction cut-offs (seconds after lift start) — the non-vision variants run on the local CPU.
Order: seed → cut-off → variant, so seed 0 is complete for all cut-offs first; a session that dies
early still leaves a full first curve. Code: [github.com/{GH}](https://github.com/{GH}).

**Before running**
1. Attach both private datasets via *Add Input*: the existing training cache (`dexsense-sim-a-v1-cache`) and
   the new camera frames (`cam_v2.npy` + `cam_times.npy` from `data/sim_a/v1/cache/`).
2. *Settings → Accelerator → GPU T4 (or P100)*, *Internet → on* (for `git clone`).
3. Optional resume: attach the output of an earlier run of this notebook as an input and set
   `RESUME_FROM` — finished runs (with `metrics.json`) are skipped.
4. *Save Version → Save & Run All* (runs in the background, up to 12 h). Results end up in this
   version's output: `runs/v2cam/<variant>/cut<c>/seed<s>/` and `runs_vision.zip`.

Bring results home: download `runs_vision.zip`, unzip into `outputs/` locally (the zip contains `runs/`), then
`python scripts/run_ablation.py --summary-only`.
"""),
    md("## 0 · Environment check"),
    code("""
import subprocess, shutil, sys
print(sys.version)
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout)
else:
    print("⚠ No GPU: Settings -> Accelerator -> GPU. If none is offered, the weekly GPU quota may be used up.")
import torch; print("torch", torch.__version__, "cuda", torch.cuda.is_available())
"""),
    md("## 1 · Config"),
    code("""
VARIANTS = ["vision", "vision_imu", "vision_tactile", "all"]   # + "all_dropout" optional
SEEDS = [0, 1, 2]
# cut-offs in seconds after lift start. 0.0 = lift start (saturated by proprio, see docs/ablation_plan.md);
# failures slip 5 mm at ~0.14 s and 10 mm at ~0.21 s -> the informative window is 0.05-0.3 s.
CUTOFFS = [0.15, 0.2, 0.1, 0.05, 0.3, 0.0]   # most informative first
EPOCHS = 40
WORKERS = 3               # DataLoader workers (Kaggle has 4 CPUs)
RUN_TIMING_TEST = False   # 1 epoch of "all" first, prints the time estimate
RESUME_FROM = None        # e.g. "/kaggle/input/<earlier-notebook-output>/runs"
TAG = "v2cam"             # v1 vision runs are invalid (camera frames were too old)
"""),
    md("## 2 · Code + data"),
    code(f"""
import os, glob, shutil
WORK = "/kaggle/working"
REPO_DIR = "/tmp/dex-multisense-grasp"
if not os.path.exists(REPO_DIR):
    !git clone -q https://github.com/{GH}.git {{REPO_DIR}}
else:
    !git -C {{REPO_DIR}} pull -q
!git -C {{REPO_DIR}} log --oneline -1
!pip install -q -e {{REPO_DIR}} --no-deps
%cd {{REPO_DIR}}

# find the attached cache (the folder that contains split.json) and copy it to fast local disk
hits = glob.glob("/kaggle/input/**/split.json", recursive=True)
assert hits, "cache dataset not attached (no split.json under /kaggle/input)"
SRC = os.path.dirname(hits[0])
CACHE = "/tmp/cache"
if not os.path.exists(f"{{CACHE}}/split.json"):
    shutil.copytree(SRC, CACHE, ignore=shutil.ignore_patterns("cam*.npy"))   # cam.npy is the old, unused one
cam = glob.glob("/kaggle/input/**/cam_times.npy", recursive=True)
assert cam, "camera dataset not attached (cam_v2.npy + cam_times.npy)"
for f in ("cam_v2.npy", "cam_times.npy"):
    if not os.path.exists(f"{{CACHE}}/{{f}}"):
        shutil.copy(f"{{os.path.dirname(cam[0])}}/{{f}}", CACHE)
print("cache:", SRC, "->", CACHE, sorted(os.listdir(CACHE)))

RUNS = f"{{WORK}}/runs"
if RESUME_FROM and os.path.isdir(RESUME_FROM):
    shutil.copytree(RESUME_FROM, RUNS, dirs_exist_ok=True)
    print("resumed:", len(glob.glob(f"{{RUNS}}/**/metrics.json", recursive=True)), "finished runs")
"""),
    md("## 3 · Timing test (optional)"),
    code("""
import subprocess, sys

def sh(args):
    \"\"\"Run a command, stream its output live, fail loudly.\"\"\"
    args = [str(a) for a in args]
    print(">>", " ".join(args), flush=True)
    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"exit code {p.returncode}")

TRAIN_ARGS = ["--device", "cuda", "--workers", WORKERS, "--threads", 2, "--epochs", EPOCHS]
if RUN_TIMING_TEST:
    sh([sys.executable, "scripts/train.py", "--cache", CACHE, "--variant", "all", "--epochs", 1, "--device", "cuda",
        "--workers", WORKERS, "--threads", 2, "--tag", "timing", "--out", "/tmp/runs_timing"])
    print("total ≈ epoch time x ~20 epochs (early stopping) x", len(VARIANTS) * len(SEEDS) * len(CUTOFFS), "runs")
"""),
    md("## 4 · Train all vision variants × seeds"),
    code("""
sh([sys.executable, "scripts/run_ablation.py", "--cache", CACHE, "--variants", *VARIANTS,
    "--seeds", *SEEDS, "--cutoffs", *CUTOFFS, "--tag", TAG, "--out", RUNS, "--", *TRAIN_ARGS])
"""),
    md("## 5 · Package results"),
    code("""
shutil.make_archive(f"{WORK}/runs_vision", "zip", WORK, "runs")
import pandas as pd
print(pd.read_csv(f"{RUNS}/{TAG}/summary.csv").to_string(index=False))
"""),
]


TACTILE = [
    md(f"""
# Experiment E · fingertip tactile frames from the TU Dresden dataset

Downloads 800 whole trials of the TU Dresden grasp-stability dataset ([DOI 10.25532/OPARA-1588](https://doi.org/10.25532/OPARA-1588),
CC BY-NC-ND 4.0) directly from the TU Dresden server, keeps only the four Digit 360 fingertip images around the lift
(96 x 96) and drops everything else. About 85 GB are downloaded here, the output is about 0.8 GB.
Plan: `docs/tud_plan.md`, Experiment E. Code: [github.com/{GH}](https://github.com/{GH}).

**Before running**
1. *Settings -> Internet -> on*. No GPU needed (*Accelerator: None*).
2. *Save Version -> Save & Run All* (runs in the background, up to 12 h).
3. If not all 800 trials are done: attach the output of that version as input (*Add Input*) and run again. The notebook finds
   the earlier `tactile_full/` folder or `tactile.zip` under `/kaggle/input` by itself; finished trials are skipped.
   Downloading stops after `MAX_HOURS`, so the zip is always written before Kaggle's 12 h limit.

Bring results home: download `tactile.zip` from the version's output and unzip it into `data/grasp_stability/` locally
(the zip contains `tactile_full/`). **Keep the output private** (license: no redistribution of derived data).
"""),
    code("""
REPO_DIR = "/kaggle/working/repo"
OUT = "/kaggle/working/tactile_full"
RESUME_FROM = "auto"        # "auto": search /kaggle/input for tactile_full/ or tactile.zip; None: start from scratch
WORKERS = 6
MAX_HOURS = 11.0            # stop starting new downloads after this, leaves time for the zip
"""),
    code(f"""
import glob, os, shutil, subprocess, sys
if not os.path.exists(REPO_DIR):
    subprocess.run(["git", "clone", "-q", "https://github.com/{GH}.git", REPO_DIR], check=True)
import zipfile


def find_earlier(root="/kaggle/input"):
    # earlier output: a folder named tactile_full, or a zip that contains tactile_full/; the one with the most trials wins
    best, most = None, 0
    for d, dirs, files in os.walk(root):
        if os.path.basename(d) == "tactile_full":
            n = len(glob.glob(d + "/*/*.npz"))
            if n > most:
                best, most = d, n
        for f in files:
            if f.endswith(".zip"):
                with zipfile.ZipFile(os.path.join(d, f)) as z:
                    n = sum(x.startswith("tactile_full/") and x.endswith(".npz") for x in z.namelist())
                if n > most:
                    best, most = os.path.join(d, f), n
    return best


src = find_earlier() if RESUME_FROM == "auto" else RESUME_FROM
if src and not os.path.exists(OUT):
    if src.endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            z.extractall("/kaggle/working")
    else:
        shutil.copytree(src, OUT)
    print("resumed from", src)
os.makedirs(OUT, exist_ok=True)
n0 = len([p for p in glob.glob(OUT + "/*/*.npz") if not p.endswith(".tmp.npz")])
print(n0, "trials already there")
print(subprocess.run(["git", "-C", REPO_DIR, "log", "--oneline", "-1"], capture_output=True, text=True).stdout)
"""),
    code("""
import subprocess, sys
p = subprocess.run([sys.executable, "-u", f"{REPO_DIR}/scripts/extract_tactile_full.py", "--trials", f"{REPO_DIR}/docs/tactile_subset_trials.txt",
                    "--out", OUT, "--workers", str(WORKERS), "--max-hours", str(MAX_HOURS)])
print("exit code", p.returncode)
"""),
    code("""
import glob, shutil
n = len([p for p in glob.glob(f"{OUT}/*/*.npz") if not p.endswith(".tmp.npz")])
print(n, "trials extracted")
shutil.make_archive("/kaggle/working/tactile", "zip", "/kaggle/working", "tactile_full")
shutil.rmtree(REPO_DIR, ignore_errors=True)
"""),
]


def write(name, cells):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    NB_DIR.mkdir(exist_ok=True)
    (NB_DIR / f"{name}.ipynb").write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", NB_DIR / f"{name}.ipynb")


if __name__ == "__main__":
    write("kaggle_vision_ablation", VISION_ABLATION)
    write("kaggle_tactile_frames", TACTILE)
