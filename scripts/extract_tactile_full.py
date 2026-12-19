"""Experiment E on a cloud machine: download whole TU Dresden trials, keep only the fingertip frames around the lift.

Each trial (~104 MB compressed) is read in one piece, decompressed in memory, checked (CRC) and opened with h5py.
Kept per finger: frames from 0.65 s before to 0.6 s after the `lift` stamp as 96 x 96 RGB, all frame times, and the
static pressure channel. Everything else is dropped. Output: <out>/<object>/<trial>.npz, about 1 MB per trial.

License of the data: CC BY-NC-ND 4.0 -> keep the output private.

Usage:
    python scripts/extract_tactile_full.py --trials docs/tactile_subset_trials.txt --out /kaggle/working/tactile
    python scripts/extract_tactile_full.py --local data/grasp_stability/apple/20260415_112100.h5 --out outputs/tactile_test
"""

from __future__ import annotations

import argparse
import io
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

FINGERS = ("index", "middle", "ring", "thumb")
SIDE, BEFORE, AFTER = 96, 0.65, 0.6


def extract(h5: bytes) -> dict[str, np.ndarray]:
    f = h5py.File(io.BytesIO(h5), "r")
    g = f[next(iter(f))]
    ph = {(p.decode() if isinstance(p, bytes) else p): t for p, t, _ in g["grasp/grasp_phases.csv"][()]}
    lift = ph["lift"]
    out = {"phase_t": np.array([ph.get(p, np.nan) - lift for p in ("reach", "grasp", "lift", "post_lift")])}
    for name in FINGERS:
        b = g[f"opentouch/digit360/{name}"]
        t = (b["camera/camera.csv"]["time_perf"] - lift).astype(np.float32)
        frames = b["camera/frames"]
        assert len(frames) == len(t), f"{name}: {len(frames)} frames, {len(t)} times"
        keep = np.flatnonzero((t >= -BEFORE) & (t <= AFTER))
        imgs = []
        for k in keep:
            jpg = frames[k]
            jpg = jpg.tobytes() if isinstance(jpg, np.ndarray) else bytes(jpg)
            imgs.append(np.asarray(Image.open(io.BytesIO(jpg)).convert("RGB").resize((SIDE, SIDE), Image.BOX)))
        out[name] = np.stack(imgs) if imgs else np.zeros((0, SIDE, SIDE, 3), np.uint8)
        out[f"{name}_t"] = t[keep]
        out[f"{name}_all_t"] = t
        p = b["serial/pressure.csv"][()]
        out[f"{name}_pressure"] = np.stack([p["time_perf"] - lift, p["pressure"]], 1).astype(np.float32)
    return out


def save(out: dict, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dst)


def download(name: str, info: zipfile.ZipInfo, read) -> bytes:
    h = read(name, info.header_offset, info.header_offset + 30)
    a = info.header_offset + 30 + sum(struct.unpack("<HH", h[26:30]))
    step = 16 << 20
    o, parts = zlib.decompressobj(-15), []
    for s in range(a, a + info.compress_size, step):
        parts.append(o.decompress(read(name, s, min(s + step, a + info.compress_size))))
    y = b"".join(parts) + o.flush()
    if len(y) != info.file_size or zlib.crc32(y) != info.CRC:
        raise IOError("size or CRC mismatch")
    return y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trials", type=Path)
    ap.add_argument("--local", type=Path, help="test on a local .h5 file")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--max-hours", type=float, default=None, help="start no new download after this time")
    a = ap.parse_args()
    if a.local:
        t0 = time.time()
        out = extract(a.local.read_bytes())
        save(out, a.out / a.local.parent.name / (a.local.stem + ".npz"))
        print({k: v.shape for k, v in out.items()}, f"{time.time() - t0:.1f} s")
        return
    from fetch_grasp_lowdim import BITS, directory, read
    from fetch_grasp_stability import list_bitstreams
    BITS.update(list_bitstreams())
    want = {ln.strip() for ln in a.trials.read_text().splitlines() if ln.strip()}
    jobs = []
    for n in sorted(b for b in BITS if b.startswith("data")):
        for i in directory(n):
            key = i.filename[:-3]
            if key in want and not (a.out / f"{key}.npz").exists():
                jobs.append((n, i, a.out / f"{key}.npz"))
    jobs = jobs[: a.limit]
    print(f"{len(want)} trials wanted, {len(jobs)} to fetch", flush=True)
    t0, done, gb, failed = time.time(), 0, 0.0, []

    deadline = t0 + a.max_hours * 3600 if a.max_hours else None
    skipped = 0

    class Late(Exception):
        pass

    def job(n, i, dst):
        if deadline and time.time() > deadline:
            raise Late
        for k in range(3):                                   # whole-trial retries: the server has outages of minutes
            try:
                save(extract(download(n, i, read)), dst)
                return i.compress_size
            except (IOError, OSError):
                if k == 2 or (deadline and time.time() > deadline):
                    raise
                time.sleep(300)

    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(job, *j): j[1].filename for j in jobs}
        for f in as_completed(futs):
            try:
                gb += f.result() / 1e9
                done += 1
            except Late:
                skipped += 1
                continue
            except Exception as e:
                failed.append((futs[f], repr(e)[:200]))
            if (done + len(failed)) % 10 == 0:
                print(f"  {done}/{len(jobs)}  {gb:.1f} GB  {len(failed)} failed  {time.time() - t0:.0f} s  "
                      f"{gb * 1e3 / max(time.time() - t0, 1):.0f} MB/s", flush=True)
    print(f"done {done}, failed {len(failed)}, skipped after time limit {skipped}, {gb:.1f} GB, {time.time() - t0:.0f} s")
    for x in failed:
        print("  FAILED", *x)


if __name__ == "__main__":
    main()
