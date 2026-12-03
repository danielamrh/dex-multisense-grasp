"""Build the training cache (fixed window around lift start, memmaps, split) for a generated dataset.

Usage: python scripts/build_cache.py data/sim_a/v1
"""

import sys
from pathlib import Path

from dexsense.data.cache import build_cache

if __name__ == "__main__":
    out = build_cache(Path(sys.argv[1]))
    print(f"cache written to {out}")
