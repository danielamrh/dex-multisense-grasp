"""Build the PoseIt arrays (before shaking, and including shaking as positive control).

Usage: python scripts/build_poseit.py        # data/poseit/weiss/trials -> data/poseit/weiss/cache
"""

from pathlib import Path

import numpy as np

from dexsense.datasets.poseit import build

if __name__ == "__main__":
    root = Path("data/poseit/weiss")
    out = root / "cache"
    out.mkdir(exist_ok=True)
    for name, end in (("pre", "stability"), ("shake", "retract")):
        x, meta = build(root, end)
        for k, v in x.items():
            np.save(out / f"{name}_{k}.npy", v.astype(np.float16 if k == "tac" else np.float32))
        meta.to_csv(out / f"{name}_meta.csv", index=False)
        print(name, len(meta), {k: v.shape for k, v in x.items()})
