"""Print structure, label, phases and per-stream sampling rates of one grasp-stability trial (.h5).

Usage:
    python scripts/inspect_trial.py data/grasp_stability/apple/20260415_112100.h5 [--tree]
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np

TIME_COLS = ("time_perf", "perf_time", "host_perf")


def _dec(x):
    return x.decode() if isinstance(x, bytes) else x


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path")
    p.add_argument("--tree", action="store_true", help="also print the full group/dataset tree")
    a = p.parse_args()

    with h5py.File(a.path, "r") as f:
        root = f[next(iter(f.keys()))]
        if a.tree:
            def show(name, obj):
                indent = "  " * name.count("/")
                leaf = name.split("/")[-1]
                print(indent + (f"{leaf}  {obj.shape} {obj.dtype}" if isinstance(obj, h5py.Dataset) else leaf + "/"))
            root.visititems(show)
            print()

        labels = {_dec(m): _dec(l) for m, l in root["grasp/grasp_label.csv"][()]}
        phases = root["grasp/grasp_phases.csv"][()]
        t0 = phases[0]["perf_time"]
        print(f"label: {labels}   (1 = stable: lifted and held 3 s)")
        print("phases: " + ", ".join(f"{_dec(ph['phase'])}@{ph['perf_time'] - t0:.2f}s" for ph in phases))
        print(f"\n{'stream':52s} {'n':>5s} {'start':>6s} {'end':>6s} {'Hz':>6s} {'max gap':>8s}")

        def visit(name, obj):
            if not (isinstance(obj, h5py.Dataset) and obj.dtype.names and len(obj) > 2):
                return
            col = next((c for c in TIME_COLS if c in obj.dtype.names), None)
            if col is None or name.endswith("grasp_phases.csv") or name.endswith("chunks.csv"):
                return
            t = np.asarray(obj[col], float)
            dt = np.diff(t)
            print(f"{name:52s} {len(t):5d} {t[0] - t0:6.2f} {t[-1] - t0:6.2f} {1 / np.median(dt):6.1f} {dt.max():8.3f}")

        root.visititems(visit)


if __name__ == "__main__":
    main()
