"""Fetch Digit 360 fingertip frames around the lift from the TU Dresden zips, without the rest of each ~110 MB file.

How (docs/datasets.md): a deflate stream can be decoded from any block start. The 32 kB before the start are unknown, so
the first ~1 MB of output can contain unknown bytes; they are tracked exactly (decoding with made-up histories) and
only fully known bytes are used. Per finger:
  1. the file start (already parsed for the robot data) points to the finger's audio; the image block ends just before it,
  2. probes find the compressed position of the audio start and of the image block start,
  3. the table before the image block gives time stamp, address and size of every frame,
  4. the frames around the lift are decoded with ~1.1 MB lead-in and checked against the table.

Output: data/grasp_stability/tactile/<object>/<trial>.npz (96 x 96 RGB frames, times relative to the lift stamp).

Usage:
    python scripts/fetch_tactile.py --limit 3                 # first trials of the subset
    python scripts/fetch_tactile.py --workers 6               # all trials of data/grasp_stability/tactile_subset.csv (resumable)
    python scripts/fetch_tactile.py --check apple/20260415_112100 data/grasp_stability/apple/20260415_112100.h5
"""

from __future__ import annotations

import argparse
import io
import re
import struct
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from fetch_grasp_lowdim import BITS, Sparse, directory, read, set_bits
from PIL import Image

OUT = Path("data/grasp_stability")
FINGERS = ("index", "middle", "ring", "thumb")
SIDE = 96
BEFORE, AFTER = 0.6, 0.25          # frames from 0.6 s before the lift stamp to 0.25 s after the start of motion
LEAD = 1_100_000                   # compressed bytes decoded before the frames that are needed
REF = np.dtype([("n", "<u4"), ("a", "<u8"), ("i", "<u4")])   # HDF5 variable-length reference
ROW = 56                           # camera.csv row: frame_idx, delta, time_perf, filename ref, width, height
_i = np.arange(32768)
HIST = [(_i >> 8).astype(np.uint8).tobytes(), ((_i >> 8) ^ 0xFF).astype(np.uint8).tobytes(), (_i & 255).astype(np.uint8).tobytes()]
# JPEG header shared by all Digit 360 frames (quantization and Huffman tables, 690 x 690): from scripts/tactile_header.bin
HEAD = np.frombuffer((Path(__file__).parent / "tactile_header.bin").read_bytes(), np.uint8)


# ---------------------------------------------------------------------------------------------------------- deflate
def _starts(t: bytes, limit: int):
    """Candidate block starts in the first `limit` bytes: stored blocks and dynamic Huffman blocks at any bit."""
    t = t[: limit + 8]
    u = np.frombuffer(t, np.uint8)
    w = u[:-1].astype(np.uint16) | (u[1:].astype(np.uint16) << 8)
    c = [(int(q) * 8, None) for q in np.flatnonzero(((w[1:-2] ^ w[3:]) == 0xFFFF) & (w[1:-2] > 100))]
    nxt = np.append(u[1:], 0).astype(np.uint16)
    for k in range(8):
        x = ((u | (nxt << 8)) >> k).astype(np.uint8)
        h = x[:-1].astype(np.uint16) | (x[1:].astype(np.uint16) << 8)
        c += [(int(q) * 8 + k, k) for q in np.flatnonzero(((h >> 1) & 3 == 2) & ((h >> 3) & 31 <= 29) & ((h >> 8) & 31 <= 29))]
    return sorted(c, key=lambda x: x[0])


def _shift(t: bytes, k: int) -> bytes:
    u = np.frombuffer(t, np.uint8).astype(np.uint16)
    return ((u | (np.append(u[1:], 0) << 8)) >> k).astype(np.uint8).tobytes()


def inflate(t: bytes, need: int = 40_000, limit: int = 200_000):
    """Decode from the first real block start. -> (start byte in t, output, src): src -1 where known, else unknown."""
    shifted = {}
    for bit, k in _starts(t, min(limit, len(t) - 16)):
        q = bit // 8
        if k is None:
            d = b"\0" + t[q + 1:]
        else:
            if k not in shifted:
                shifted[k] = _shift(t, k)
            d = memoryview(shifted[k])[q:]
        try:                                                  # cheap test first: most false starts fail at once
            zlib.decompressobj(-15, zdict=HIST[0]).decompress(d[:20_000], 60_000)
        except zlib.error:
            continue
        ys = []
        try:
            for z in HIST:
                o = zlib.decompressobj(-15, zdict=z)
                y = o.decompress(d)
                if o.eof and len(o.unused_data) > 64:
                    raise zlib.error("stream ended early")
                ys.append(np.frombuffer(y, np.uint8))
        except zlib.error:
            continue
        if len(ys[0]) < need:
            continue
        a, c, b = ys
        return q, a, np.where(a == c, -1, a.astype(np.int32) * 256 + b)
    return None


def find_all(y: np.ndarray, pat: bytes) -> list[int]:
    b, out, p = y.tobytes(), [], 0
    while (p := b.find(pat, p)) >= 0:
        out.append(p)
        p += 1
    return out


def has_frame(y: np.ndarray, src: np.ndarray) -> bool:
    """A Digit 360 JPEG header with at least 300 known bytes, all equal to the template."""
    for off in range(0, 600, 40):
        for p in find_all(y, HEAD[off:off + 12].tobytes()):
            p -= off
            if 0 <= p <= len(y) - len(HEAD):
                k = src[p:p + len(HEAD)] < 0
                if k.sum() > 300 and (y[p:p + len(HEAD)] == HEAD)[k].all():
                    return True
    return False


# ---------------------------------------------------------------------------------------------------------- one trial
class Trial:
    def __init__(self, name: str, info: zipfile.ZipInfo):
        self.name, self.info, self.traffic = name, info, 0
        h = read(name, info.header_offset, info.header_offset + 30)
        self.c0 = info.header_offset + 30 + sum(struct.unpack("<HH", h[26:30]))   # compressed data start
        self.anchors = [(0, 0), (info.compress_size, info.file_size)]             # (compressed, uncompressed)

    def get(self, a: int, b: int) -> bytes:
        a, b = max(a, 0), min(b, self.info.compress_size)
        self.traffic += b - a
        return read(self.name, self.c0 + a, self.c0 + b)

    def estimate(self, d: int) -> int:
        """Compressed position of uncompressed address d, linear between the nearest known points."""
        A = sorted(self.anchors)
        lo = max((x for x in A if x[1] <= d), key=lambda x: x[1])
        hi = min((x for x in A if x[1] >= d), key=lambda x: x[1])
        if hi[1] == lo[1]:
            return lo[0]
        return int(lo[0] + (d - lo[1]) * (hi[0] - lo[0]) / (hi[1] - lo[1]))

    def probe(self, c: int, size: int = 64_000):
        """-> (compressed end, output, src). Only the end is used as a position: a false block start can decode some
        garbage first and then fall into step, which shifts the start but never the end."""
        for s in (size, 3 * size):
            c = max(c, 0)
            buf = self.get(c, c + s)
            r = inflate(buf, need=min(30_000, s // 2))
            if r:
                return c + len(buf), r[1], r[2]
        raise IOError(f"no block start near {c}")

    def head(self) -> tuple[dict, dict]:
        raw = self.get(0, 400_000)
        y = zlib.decompressobj(-15).decompress(raw)
        g = h5py.File(Sparse(self.info.file_size, [(0, y)]))
        g = g[next(iter(g))]
        ph = {(p.decode() if isinstance(p, bytes) else p): t for p, t, _ in g["grasp/grasp_phases.csv"][()]}
        # the references to the four audio files lie in the file start, their dataset descriptions do not:
        # find them as records (size 1.5-3 MB, address in the file, index 1); in file order: index, middle, ring, thumb
        cand = []
        for off in (0, 8):
            r = np.frombuffer(y[off:off + (len(y) - off) // 16 * 16], REF)
            k = np.flatnonzero((r["i"] == 1) & (r["n"] > 1_500_000) & (r["n"] < 3_000_000) & (r["a"] > 1e7) & (r["a"] < self.info.file_size))
            cand += [r[j] for j in k]
        cand.sort(key=lambda x: int(x["a"]))
        if len(cand) != 4:
            raise IOError(f"{len(cand)} audio references instead of 4")
        wav = dict(zip(FINGERS, cand))
        return ph, wav

    def locate_wav(self, addr: int, size: int) -> int:
        """Compressed block start whose output contains the start of the audio file stored at addr (exact anchor)."""
        riff = b"RIFF" + struct.pack("<I", size - 8)
        lo, hi = None, None
        c = self.estimate(addr) - 40_000
        for _ in range(14):
            q, y, src = self.probe(c)
            p = find_all(y, riff)
            if p and src[p[0]:p[0] + 8].max() < 0:
                self.anchors.append((q, addr + 32 - p[0] + len(y)))   # GCOL header (32 bytes) before the file
                return q
            if has_frame(y, src):
                lo = c
            else:
                hi = c
            c = (lo + hi) // 2 if lo is not None and hi is not None else (c + 300_000 if hi is None else c - 300_000)
            if lo is not None and hi is not None and hi - lo < 20_000:
                c = lo + 10_000
        raise IOError("audio start not found")

    def frame_sizes(self, y: np.ndarray, src: np.ndarray) -> list[int]:
        b = y.tobytes()
        return [struct.unpack_from("<I", b, p + 24)[0] for p in find_all(y, b"GCOL\x01\0\0\0") if (src[p:p + 32] < 0).all()]

    def locate_table(self, cw: int, wav_addr: int, n_guess: float):
        """Find the frame table before the image block whose end lies shortly before the audio at compressed cw."""
        q, y, src = self.probe(cw - 250_000, 150_000)          # last frames of the block: their size
        sizes = [s for s in self.frame_sizes(y, src) if 20_000 < s < 100_000]
        if not sizes:
            raise IOError("no frames before the audio")
        length = n_guess * (np.median(sizes) + 36) * 0.95      # compressed, JPEG data shrink by about 5 %
        # walk back from inside the block in steps smaller than the gap to the previous block (audio, >= 1.5 MB)
        hi = cw - int(length * 0.85)
        if not has_frame(*self.probe(hi)[1:]):
            raise IOError("expected frames inside the block")
        for _ in range(12):
            lo = hi - 500_000
            if not has_frame(*self.probe(lo)[1:]):
                break
            hi = lo
        else:
            raise IOError("start of the image block not found")
        while hi - lo > 40_000:
            c = (lo + hi) // 2
            if has_frame(*self.probe(c)[1:]):
                hi = c
            else:
                lo = c
        for c, size in ((lo - 90_000, 200_000), (lo - 1_300_000, 1_450_000), (lo - 2_600_000, 2_750_000)):   # with lead-in: all bytes known
            q, y, src = self.probe(c, size)
            try:
                refs, at = parse_refs(y, src)
                times = parse_times(y, src, at, len(refs))
                return q, refs, at, times, len(y)
            except IOError as e:
                err = e
        raise err

    def finger(self, f: str, wav, lift: float, t_end: float, n_guess: int):
        cw = self.locate_wav(int(wav["a"]), int(wav["n"]))
        q, refs, table_at, times, ylen = self.locate_table(cw, int(wav["a"]), n_guess)
        self.anchors.append((q, int(refs["a"][0]) - 16 * len(refs) - table_at + ylen))
        times = times - lift
        want = np.flatnonzero((times >= -BEFORE - 0.05) & (times <= t_end))
        if len(want) == 0:
            raise IOError("no frames in the window")
        k0, k1 = want[0] - 1 if want[0] > 0 else 0, want[-1]
        need_a, need_b = int(refs["a"][k0]), int(refs["a"][k1] + refs["n"][k1] + 64)
        c_a, c_b = self.estimate(need_a), self.estimate(need_b)
        for lead in (LEAD, 2 * LEAD, 3 * LEAD, 4 * LEAD):    # unknown bytes die out after 1-3 MB, depending on the images
            buf = self.get(c_a - lead, c_b + 80_000)
            r = inflate(buf, need=lead // 2)
            if r is None:
                continue
            _, y2, src2 = r
            got = extract(y2, src2, refs, k0, k1)
            if got is not None:
                break
        else:
            raise IOError("frames not decoded completely")
        out = {}
        for k, jpg in got.items():
            im = Image.open(io.BytesIO(jpg))
            im.load()
            out[k] = np.asarray(im.convert("RGB").resize((SIDE, SIDE), Image.BOX))
        ks = sorted(out)
        return times[ks].astype(np.float32), np.stack([out[k] for k in ks]), times.astype(np.float32), {k: got[k] for k in ks}


def parse_refs(y: np.ndarray, src: np.ndarray) -> tuple[np.ndarray, int]:
    """Frame reference table: consecutive records (size, address, 1) with increasing addresses, directly before frame 0."""
    b = y.tobytes()
    best = None
    for p in find_all(y, b"GCOL\x01\0\0\0"):              # the first frame follows the table directly
        for n in range(150, 600):
            s = p - 16 * n
            if s < 0:
                break
            r = np.frombuffer(b[s:p], REF)
            gap = r["a"][1:].astype(np.int64) - r["a"][:-1].astype(np.int64) - r["n"][:-1]
            if r["a"][-1] < 1e6 or not ((r["i"] == 1).all() and (gap >= 24).all() and (gap <= 48).all() and (r["n"] > 20_000).all()):
                continue
            if s >= 16:
                prev = np.frombuffer(b[s - 16:s], REF)[0]
                if prev["i"] == 1 and 20_000 < prev["n"] < 100_000 and 0 < r["a"][0] - prev["a"] - prev["n"] <= 48:
                    continue                                  # table goes on further back
            ok = (src[s:p] < 0).all()
            best = (r.copy(), s, ok)
        if best:
            break
    if best is None or not best[2]:
        raise IOError("frame table not found or not fully known")
    return best[0], best[1]


def parse_times(y: np.ndarray, src: np.ndarray, table_at: int, n: int) -> np.ndarray:
    """time_perf of every frame from camera.csv (rows of 56 bytes, width and height 690)."""
    b = y.tobytes()
    wh = struct.pack("<qq", 690, 690)
    ends = [p + 16 for p in find_all(y, wh)]
    rows = {}
    for e in ends:
        s = e - ROW
        if s < 0 or e > table_at:
            continue
        idx, _, t = struct.unpack_from("<qdd", b, s)
        if (src[s:s + 24] < 0).all() and 1 <= idx <= n:
            rows[idx] = t
    t = np.full(n, np.nan)
    for i, v in rows.items():
        t[i - 1] = v
    ok = np.isfinite(t)
    if ok.sum() < 0.9 * n or not (np.diff(t[ok]) > 0).all():
        raise IOError(f"camera times incomplete: {ok.sum()} of {n}")
    return np.interp(np.arange(n), np.flatnonzero(ok), t[ok])


def extract(y: np.ndarray, src: np.ndarray, refs: np.ndarray, k0: int, k1: int) -> dict[int, bytes] | None:
    """Frames k0..k1 with all bytes known, located through the frame sizes in the table."""
    b = y.tobytes()
    gc = [p for p in find_all(y, b"GCOL\x01\0\0\0") if (src[p:p + 32] < 0).all()]
    if not gc:
        return None
    pos = np.array(gc)
    # every known GCOL start gives a guess of the output start in file coordinates; the right one fits many frames
    addr = refs["a"].astype(np.int64)
    votes = {}
    for p in gc:
        size = struct.unpack_from("<I", b, p + 24)[0]
        for k in np.flatnonzero(refs["n"] == size):
            votes[addr[k] - p] = votes.get(addr[k] - p, 0) + 1
    base, n = max(votes.items(), key=lambda x: x[1])
    if n < 3:
        return None
    out = {}
    for k in range(k0, k1 + 1):
        p = int(addr[k] - base)
        a, e = p + 32, p + 32 + int(refs["n"][k])
        if p < 0 or e > len(y) or not (src[p:e] < 0).all() or b[p:p + 4] != b"GCOL" or b[a:a + 2] != b"\xff\xd8" or b[e - 2:e] != b"\xff\xd9":
            return None
        out[k] = b[a:e]
    return out


def fetch(name: str, info: zipfile.ZipInfo, start: float, dst: Path) -> int:
    tr = Trial(name, info)
    ph, wav = tr.head()
    res = {}
    for f in reversed(FINGERS):                               # from the file end: every found point helps the next estimate
        t, img, all_t, _ = tr.finger(f, wav[f], ph["lift"], start + AFTER, n_guess=frames_guess(ph))
        res |= {f"{f}_t": t, f"{f}": img, f"{f}_all_t": all_t}
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **res)
    tmp.replace(dst)
    return tr.traffic


def frames_guess(ph: dict) -> float:
    """Number of frames per finger: recording from the reach to the end of the lift at about 24.8 Hz."""
    return (ph["post_lift"] - ph["reach"]) * 24.8


def check(trial: str, local: Path) -> None:
    """Compare every fetched frame with the local copy of the file."""
    set_bits(__import__("fetch_grasp_stability").list_bitstreams())
    name, info = find(trial)
    tr = Trial(name, info)
    ph, wav = tr.head()
    raw = local.read_bytes()
    h = h5py.File(local)
    g = h[next(iter(h))]
    s = pd.read_csv(OUT / "tactile_subset.csv").assign(key=lambda d: d.object + "/" + d.trial.astype(str)).set_index("key").start.get(trial, 0.06)
    for f in reversed(FINGERS):
        t0 = time.time()
        t, img, all_t, jpg = tr.finger(f, wav[f], ph["lift"], s + AFTER, frames_guess(ph))
        d = g[f"opentouch/digit360/{f}/camera/frames"]
        o = d.id.get_offset()
        ref = np.frombuffer(raw[o:o + 16 * len(d)], REF)
        same = all(raw[int(ref["a"][k]) + 32:int(ref["a"][k]) + 32 + int(ref["n"][k])] == v for k, v in jpg.items())
        tt = g[f"opentouch/digit360/{f}/camera/camera.csv"]["time_perf"] - ph["lift"]
        print(f"{f}: {len(jpg)} frames {min(jpg)}..{max(jpg)} t {t[0]:.2f}..{t[-1]:.2f}, identical {same}, times identical "
              f"{np.allclose(tt, all_t, atol=1e-5)}, traffic so far {tr.traffic / 1e6:.1f} MB, {time.time() - t0:.0f} s", flush=True)


def find(trial: str):
    for n in sorted(b for b in BITS if b.startswith("data")):
        for i in directory(n):
            if i.filename.endswith(trial + ".h5"):
                return n, i
    raise KeyError(trial)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-gb", type=float, default=10.0, help="stop once this much was downloaded")
    ap.add_argument("--check", nargs=2, metavar=("TRIAL", "LOCAL_H5"))
    a = ap.parse_args()
    if a.check:
        return check(a.check[0], Path(a.check[1]))
    set_bits(__import__("fetch_grasp_stability").list_bitstreams())
    sub = pd.read_csv(OUT / "tactile_subset.csv")
    want = {f"{o}/{t}": s for o, t, s in zip(sub.object, sub.trial, sub.start)}
    jobs = []
    for n in sorted(b for b in BITS if b.startswith("data")):
        for i in directory(n):
            key = i.filename[:-3]
            assert re.fullmatch(r"[\w.+\-]+/[\w.+\-]+", key)
            if key in want and not (OUT / "tactile" / f"{key}.npz").exists():
                jobs.append((n, i, want[key], OUT / "tactile" / f"{key}.npz"))
    # whole objects in random order, so that stopping at the traffic limit leaves complete objects
    order = {o: k for k, o in enumerate(np.random.default_rng(1).permutation(sorted(sub.object.unique())))}
    jobs.sort(key=lambda j: (order[j[1].filename.split("/")[0]], j[1].filename))
    jobs = jobs[: a.limit]
    print(f"{len(want)} trials in the subset, {len(jobs)} to fetch", flush=True)
    t0, done, traffic, failed = time.time(), 0, 0, []
    with ProcessPoolExecutor(a.workers, initializer=set_bits, initargs=(dict(BITS),)) as ex:
        futs = {ex.submit(fetch, *j): j[1].filename for j in jobs}
        for f in as_completed(futs):
            try:
                traffic += f.result()
                done += 1
            except Exception as e:
                failed.append((futs[f], repr(e)[:200]))
            if traffic > a.max_gb * 1e9:
                print(f"traffic limit of {a.max_gb} GB reached: stopping (finished trials are kept)", flush=True)
                ex.shutdown(cancel_futures=True)
                break
            if (done + len(failed)) % 20 == 0:
                print(f"  {done}/{len(jobs)}  {traffic / 1e9:.2f} GB  {len(failed)} failed  {time.time() - t0:.0f} s", flush=True)
    print(f"done {done}, failed {len(failed)}, {traffic / 1e9:.2f} GB (without failed), {time.time() - t0:.0f} s")
    for x in failed[:30]:
        print("  FAILED", *x)


if __name__ == "__main__":
    main()
