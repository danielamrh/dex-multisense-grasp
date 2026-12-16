"""Build the PoseIt arrays (before shaking, and including shaking as positive control).

Usage: python scripts/build_poseit.py [weiss|gelsight]     # data/poseit/<archive>/trials -> .../cache
"""

import sys
from pathlib import Path

import numpy as np

from dexsense.datasets.poseit import build

if __name__ == "__main__":
    archive = sys.argv[1] if len(sys.argv) > 1 else "weiss"
    root = Path("data/poseit") / archive
    out = root / "cache"
    out.mkdir(exist_ok=True)
    for name, end in (("pre", "stability"), ("shake", "retract")):
        x, meta = build(root, end, pressure=archive == "weiss")
        for k, v in x.items():
            np.save(out / f"{name}_{k}.npy", v.astype(np.float16 if k == "tac" else np.float32))
        meta.to_csv(out / f"{name}_meta.csv", index=False)
        print(name, len(meta), {k: v.shape for k, v in x.items()})
