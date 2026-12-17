"""Fetch robot, hand, F/T, phase and label data of the TU Dresden grasp-stability trials without the images.

The trials are deflate-compressed HDF5 files (~110 MB) inside 20 zips. Everything except images and audio lies at the start of
each file, so only the first 0.33 MB are read. The label object lies in the last 6.2 kB; the file end is decoded on its own
from a late deflate block on. (Guessing the label from strings at the file start was wrong in 1 of 200 tests.)

Output: data/grasp_stability/lowdim/<object>/<trial>.npz, data/grasp_stability/dataset.csv (license: CC BY-NC-ND 4.0, keep local)

Usage:
    python scripts/fetch_grasp_lowdim.py --limit 5        # first 5 trials per zip
    python scripts/fetch_grasp_lowdim.py                  # all trials (resumable)
    python scripts/fetch_grasp_lowdim.py --check          # compare labels with the per-object counts in dataset.csv
"""

from __future__ import annotations

import argparse
import io
import re
import shutil
import struct
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from fetch_grasp_stability import API, list_bitstreams

OUT = Path("data/grasp_stability")
STREAMS = {"ft": "xarm/xarm_ft.csv", "ee": "xarm/xarm_eepos.csv", "ee_cmd": "xarm/xarm_action.csv", "arm_q": "xarm/xarm_jpos.csv",
           "hand_q": "tilburg/tilburg_pos.csv", "hand_qd": "tilburg/tilburg_vel.csv", "hand_cmd": "tilburg/tilburg_action.csv"}
PHASES = ("reach", "grasp", "lift", "post_lift")
BITS: dict = {}


def set_bits(bits: dict) -> None:
    BITS.update(bits)


def read(name: str, a: int, b: int, tries: int = 7) -> bytes:
    err = None
    for t in range(tries):
        try:
            req = urllib.request.Request(f"{API}/bitstreams/{BITS[name]['uuid']}/content", headers={"Range": f"bytes={a}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=40) as r:
                if r.status == 206:                          # the server sometimes ignores the range: never read the whole zip
                    d = r.read()
                    if len(d) == b - a:
                        return d
                    err = IOError("short read")
                else:
                    err = IOError(f"HTTP {r.status}")
        except OSError as e:
            err = e
        time.sleep(min(2 ** t, 30))
    raise IOError(f"{name} {a}-{b}: {err!r}")


class Sparse(io.RawIOBase):
    """File of known size of which only some pieces are present, the rest reads as zeros."""

    def __init__(self, size: int, pieces: list[tuple[int, bytes]]):
        self.size, self.pieces, self.pos = size, pieces, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, o, w=0):
        self.pos = o + (0, self.pos, self.size)[w]
        return self.pos

    def has(self, a: int, b: int) -> bool:
        return any(s <= a and b <= s + len(d) for s, d in self.pieces)

    def readinto(self, buf):
        n = max(0, min(len(buf), self.size - self.pos))
        out = bytearray(n)
        for s, d in self.pieces:
            a, b = max(s, self.pos), min(s + len(d), self.pos + n)
            if a < b:
                out[a - self.pos:b - self.pos] = d[a - s:b - s]
        buf[:n] = out
        self.pos += n
        return n


def directory(name: str) -> list[zipfile.ZipInfo]:
    size = BITS[name]["size"]
    tail = read(name, size - 400_000, size)
    z = zipfile.ZipFile(Sparse(size, [(size - len(tail), tail)]))
    m = [i for i in z.infolist() if i.filename.endswith(".h5")]
    assert m and all(i.header_offset > 0 or k == 0 or i.filename for k, i in enumerate(m))
    return m


def inflate_from(t) -> bytes | None:
    """Decode deflate data from a block start on. Keeps only the end that does not depend on the unknown history."""
    ys = []
    for fill in (b"\0", b"\xff"):                            # two made-up histories: bytes that agree are reliable
        o = zlib.decompressobj(-15, zdict=fill * 32768)
        try:
            y = o.decompress(t)
        except zlib.error:
            return None
        if not o.eof or o.unused_data:
            return None
        ys.append(np.frombuffer(y, np.uint8))
    diff = np.flatnonzero(ys[0] != ys[1])
    y = ys[0][diff[-1] + 1 if len(diff) else 0:]
    return y.tobytes() if len(y) > 6300 else None            # label object and data lie in the last 6.2 kB


def block_starts(t: bytes):
    """Candidate block starts as byte strings, from the back: stored blocks, then dynamic Huffman blocks at any bit."""
    u = np.frombuffer(t, np.uint8)
    w = u[:-1].astype(np.uint16) | (u[1:].astype(np.uint16) << 8)
    for q in np.flatnonzero(((w[1:-2] ^ w[3:]) == 0xFFFF) & (w[1:-2] > 100))[::-1]:      # LEN / ~LEN
        yield b"\0" + t[q + 1:]
    nxt = np.append(u[1:], 0).astype(np.uint16)
    shifted = [((u | (nxt << 8)) >> k).astype(np.uint8) for k in range(8)]
    cand = []
    for k, x in enumerate(shifted):                          # BTYPE = 2, HLIT <= 29, HDIST <= 29
        h = x[:-1].astype(np.uint16) | (x[1:].astype(np.uint16) << 8)
        q = np.flatnonzero(((h >> 1) & 3 == 2) & ((h >> 3) & 31 <= 29) & ((h >> 8) & 31 <= 29))
        cand.append(q * 8 + k)
    data = [x.tobytes() for x in shifted]
    for c in np.sort(np.concatenate(cand))[::-1]:
        if len(t) - c // 8 > 1500:
            yield memoryview(data[c % 8])[c // 8:]


def file_ends(name: str, start: int, info: zipfile.ZipInfo):
    """Yield reliable uncompressed ends of a member, from longer and longer compressed ends."""
    end = start + info.compress_size
    for k in (80_000, 250_000, 800_000):
        t = read(name, end - k, end)
        first = True
        for n, y in enumerate(y for y in map(inflate_from, block_starts(t)) if y):
            yield y, k if first else 0                       # a false start can decode by chance: the caller tries the next
            first = False
            if n >= 15:
                break
        if first:
            yield b"", k


def label_from_end(name: str, start: int, info: zipfile.ZipInfo, head: bytes) -> tuple[str, str, int]:
    """Read the label through the regular HDF5 references, with file start and end present."""
    traffic = 0
    for y, k in file_ends(name, start, info):
        traffic += k
        if not y:
            continue
        f = Sparse(info.file_size, [(0, head), (info.file_size - len(y), y)])
        try:
            h = h5py.File(f)
            d = h[next(iter(h))]["grasp/grasp_label.csv"]
            assert f.has(d.id.get_offset(), d.id.get_offset() + d.id.get_storage_size())
            rows = {text(a): text(b) for a, b in d[()]}
            if rows.get("manual") in ("0", "1") and set(rows) <= {"manual", "automatic"} or rows and set(rows) == {"automatic"}:
                return rows.get("manual", ""), rows.get("automatic", ""), traffic
        except (OSError, RuntimeError, KeyError, AssertionError, ValueError):
            continue
    raise IOError("label not readable")


def text(v) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def fetch(name: str, info: zipfile.ZipInfo, dst: Path) -> int:
    traffic = 0
    for size in (327_680, 655_360, 2_000_000):
        raw = read(name, info.header_offset, info.header_offset + size)
        traffic += size
        o = 30 + sum(struct.unpack("<HH", raw[26:30]))
        head = zlib.decompressobj(-15).decompress(raw[o:])
        f = Sparse(info.file_size, [(0, head)])
        try:
            h = h5py.File(f)
            g = h[next(iter(h))]
            sets = {k: g[p] for k, p in {**STREAMS, "phase": "grasp/grasp_phases.csv"}.items()}
            assert all(f.has(d.id.get_offset(), d.id.get_offset() + d.id.get_storage_size()) for d in sets.values() if len(d))
            tab = {k: pd.DataFrame(d[()]) for k, d in sets.items()}
            ph = {text(p): t for p, t in zip(tab["phase"].phase, tab["phase"].perf_time)}
            assert "lift" in ph
            break
        except (OSError, RuntimeError, KeyError, AssertionError, ValueError) as e:
            err = e
    else:
        raise IOError(f"head not readable: {err!r}")
    label, auto, k = label_from_end(name, info.header_offset + o, info, head)
    traffic += k
    t0 = ph["lift"]
    out = {"label": np.int8(label if label in ("0", "1") else -1), "auto": np.int8(auto if auto in ("0", "1") else -1),
           "phase_t": np.array([ph.get(p, np.nan) - t0 for p in PHASES])}
    for k in STREAMS:
        d = tab[k].select_dtypes("number")
        out[f"{k}_t"] = (d.perf_time - t0).to_numpy(np.float32)
        out[k] = d.drop(columns="perf_time").to_numpy(np.float32)
        assert np.all(np.diff(out[f"{k}_t"]) >= 0) and len(d) > 50, f"{k}: {len(d)} rows or time not increasing"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dst)
    return traffic


def check() -> None:
    ref = pd.read_csv(OUT / "dataset.csv").set_index("object_name")
    rows = []
    for p in (OUT / "lowdim").glob("*/*.npz"):
        if not p.name.endswith(".tmp.npz"):
            z = np.load(p)
            rows.append((p.parent.name, int(z["label"]), int(z["auto"])))
    d = pd.DataFrame(rows, columns=["object", "label", "auto"])
    g = d.groupby("object").label.agg(n="size", ok=lambda s: (s == 1).sum())
    g = ref[["num_trials", "num_successful_trials"]].join(g).fillna(0).astype(int)
    bad = g[(g.n != g.num_trials) | (g.ok != g.num_successful_trials)]
    print(f"{len(d)} trials, {d.object.nunique()} objects, stable {(d.label == 1).mean():.3f}, without label {(d.label < 0).sum()}, "
          f"manual = automatic in {(d.label == d.auto).mean():.4f}")
    print(f"{len(g) - len(bad)} of {len(g)} objects match dataset.csv in trials and successes")
    print(bad.head(20).to_string() if len(bad) else "")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="trials per zip")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    BITS.update(list_bitstreams())
    OUT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(read("toolkit.zip", 0, BITS["toolkit.zip"]["size"]))) as z:
        (OUT / "dataset.csv").write_bytes(z.read("src/data/dataset.csv"))
    jobs = []
    for n in sorted(b for b in BITS if b.startswith("data")):
        m = directory(n)
        assert all(re.fullmatch(r"[\w.+\-]+/[\w.+\-]+\.h5", i.filename) and ".." not in i.filename for i in m), n
        jobs += [(n, i, OUT / "lowdim" / i.filename.replace(".h5", ".npz")) for i in m[: a.limit]]
    todo = [j for j in jobs if not j[2].exists()]
    print(f"{len(jobs)} trials listed, {len(todo)} to fetch", flush=True)
    t0, done, traffic, failed = time.time(), 0, 0, []
    with ProcessPoolExecutor(a.workers, initializer=set_bits, initargs=(dict(BITS),)) as ex:
        futs = {ex.submit(fetch, *j): j[1].filename for j in todo}
        for f in as_completed(futs):
            try:
                traffic += f.result()
                done += 1
            except Exception as e:
                failed.append((futs[f], repr(e)[:200]))
            if (done + len(failed)) % 100 == 0:
                print(f"  {done}/{len(todo)}  {traffic / 1e9:.2f} GB  {len(failed)} failed  {time.time() - t0:.0f} s", flush=True)
                if shutil.disk_usage(OUT).free < 1 << 30 or len(failed) > 500:
                    print("stopping: disk nearly full or too many failures")
                    ex.shutdown(cancel_futures=True)
                    break
    print(f"done {done}, failed {len(failed)}, at least {traffic / 1e9:.2f} GB, {time.time() - t0:.0f} s")
    for x in failed[:20]:
        print("  FAILED", *x)


if __name__ == "__main__":
    main()
