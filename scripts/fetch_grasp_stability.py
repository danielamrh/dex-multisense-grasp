"""Fetch single trials from the TU Dresden grasp-stability dataset without downloading whole zips.

The dataset (DOI 10.25532/OPARA-1588, CC BY-NC-ND 4.0) ships as 20 zips of 40-80 GB.
OPARA serves them with HTTP range requests, so we read the zip's central directory
remotely and extract only the members we want (~100-130 MB per trial .h5).

Usage:
    python scripts/fetch_grasp_stability.py list  data01            # list trials in a zip
    python scripts/fetch_grasp_stability.py fetch data01 --n 1      # fetch first trial
    python scripts/fetch_grasp_stability.py fetch data01 --match <object_name> --n 3
    python scripts/fetch_grasp_stability.py file README.md          # small top-level files
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import urllib.request
import zipfile
from pathlib import Path

API = "https://opara.zih.tu-dresden.de/server/api/core"
BUNDLE = f"{API}/bundles/1ac0688d-4f8f-4596-b4c3-8cd73b9eea62/bitstreams?size=100"
DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "grasp_stability"


def list_bitstreams(wait_min: float = 60) -> dict[str, dict]:
    """File list of the dataset. The server is sometimes unavailable (HTTP 503): retry for up to `wait_min` minutes."""
    import time
    t0 = time.time()
    while True:
        try:
            with urllib.request.urlopen(BUNDLE, timeout=60) as r:
                items = json.load(r)["_embedded"]["bitstreams"]
            break
        except OSError as e:
            if time.time() - t0 > wait_min * 60:
                raise
            print(f"server not available ({e!r:.80}), retrying in 2 min", flush=True)
            time.sleep(120)
    return {b["name"]: {"uuid": b["uuid"], "size": b["sizeBytes"]} for b in items}


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable file over HTTP range requests."""

    def __init__(self, url: str, size: int):
        self.url, self.size, self.pos = url, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, b) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(b), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as r:
            if r.status != 206:
                raise IOError(f"server ignored range request (HTTP {r.status})")
            data = r.read()
        n = len(data)
        b[:n] = data
        self.pos += n
        return n


def open_remote_zip(name: str) -> zipfile.ZipFile:
    meta = list_bitstreams()[f"{name}.zip" if not name.endswith(".zip") else name]
    raw = HTTPRangeFile(f"{API}/bitstreams/{meta['uuid']}/content", meta["size"])
    return zipfile.ZipFile(io.BufferedReader(raw, buffer_size=8 * 1024 * 1024))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["list", "fetch", "file"])
    p.add_argument("target", help="zip name (data01..data20) or top-level file name")
    p.add_argument("--match", default="", help="substring filter on member path (e.g. object name)")
    p.add_argument("--n", type=int, default=1, help="max trials to fetch")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = p.parse_args()

    if a.cmd == "file":
        meta = list_bitstreams()[a.target]
        a.out.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{API}/bitstreams/{meta['uuid']}/content") as r, open(a.out / a.target, "wb") as f:
            shutil.copyfileobj(r, f)
        print(f"saved {a.out / a.target}")
        return

    zf = open_remote_zip(a.target)
    members = [i for i in zf.infolist() if i.filename.endswith(".h5") and a.match in i.filename]
    if a.cmd == "list":
        for i in members:
            print(f"{i.file_size / 1e6:8.1f} MB  {i.filename}")
        print(f"{len(members)} trials, {sum(i.file_size for i in members) / 1e9:.1f} GB")
        return

    for i in members[: a.n]:
        dest = a.out / i.filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"fetching {i.filename} ({i.file_size / 1e6:.0f} MB) ...", flush=True)
        with zf.open(i) as src, open(dest, "wb") as f:
            shutil.copyfileobj(src, f, length=8 * 1024 * 1024)
        print(f"  -> {dest}")


if __name__ == "__main__":
    main()
