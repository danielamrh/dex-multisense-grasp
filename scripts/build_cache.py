"""Build the training cache (fixed window around lift start, memmaps, split) for a generated dataset.

Usage: python scripts/build_cache.py data/sim_a/v1               # full cache
       python scripts/build_cache.py data/sim_a/v1 --cam-only    # only cam_v2.npy + cam_times.npy
       python scripts/build_cache.py data/sim_a/test2 --test-only  # all episodes in split "test"
       add --no-cam for datasets generated without camera frames
"""

import sys
from pathlib import Path

from dexsense.data.cache import build_cache, build_cam_cache

if __name__ == "__main__":
    root = Path(sys.argv[1])
    if "--cam-only" in sys.argv:
        out = build_cam_cache(root)
    else:
        out = build_cache(root, split=(0.0, 0.0, 1.0) if "--test-only" in sys.argv else (0.7, 0.15, 0.15),
                          cam="--no-cam" not in sys.argv)
    print(f"cache written to {out}")
