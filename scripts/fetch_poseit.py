"""Fetch only the small sensor CSVs of PoseIt (arXiv 2209.05022) from the public Google Drive zips.

weiss.zip (764 GB) and gelsight.zip (844 GB) are almost entirely images. Drive supports HTTP range requests, so the
zip directory is streamed once (659 / 931 MB of traffic, not stored) and only the wanted members are read.

Output: data/poseit/<archive>/listing.json         all CSV members (offset, size, CRC), also the ones not fetched
        data/poseit/<archive>/trials/<trial>.zip   the CSVs of one trial; only written when complete, CRC-checked

Usage:
    python scripts/fetch_poseit.py list                 # stream the zip directory, write listing.json
    python scripts/fetch_poseit.py fetch --limit 5      # first trials only
    python scripts/fetch_poseit.py fetch                # all trials (resumable)
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import threading
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

FILE_ID = {"gelsight": "1EitCcpHoPEQKnlpqWKp02io2WpIxBrEe", "weiss": "124lVr6WTHDo5XbIGO-DWWcNpq7BBm8Mg"}
SMALL = ("weiss.csv", "f_t.csv", "gripper.csv", "label.csv", "label_old.csv", "stages.csv")   # robot.csv: 1.3 MB each
CHUNK = 8 << 20
GAP = 64 << 10                 # members closer than this are read with one request
MIN_FREE = 1 << 30             # stop below 1 GB of free disk space


class Blocked(RuntimeError):
    """Drive answered with a web page (quota / sign-in) instead of file bytes."""


def get(fid: str, start: int, end: int, tries: int = 5) -> tuple[bytes, int]:
    """Bytes [start, end) and the total file size."""
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}", "User-Agent": "Mozilla/5.0"})
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206:
                    raise Blocked(f"status {r.status}, {r.headers.get('Content-Type')}: quota reached or sign-in needed")
                total = int(r.headers["Content-Range"].split("/")[1])
                b = r.read()
            if len(b) == min(end, total) - start:
                return b, total
            err: Exception = IOError("short read")
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise Blocked(f"HTTP {e.code}") from e
            err = e
        except (OSError, TimeoutError) as e:
            err = e
        time.sleep(2 ** t)
    raise err


def directory(fid: str):
    """Yield (name, method, crc, compressed size, size, local header offset) for every member."""
    _, total = get(fid, 0, 1)
    tail, _ = get(fid, total - 66000, total)
    k = tail.rfind(b"PK\x06\x06")
    assert k >= 0, "no zip64 end record"
    n, size, off = struct.unpack("<QQQ", tail[k + 32:k + 56])
    print(f"{n} members, directory {size / 1e6:.0f} MB", flush=True)
    with ThreadPoolExecutor(4) as ex:
        buf, seen = b"", 0
        starts = list(range(off, off + size, CHUNK))
        for i in range(0, len(starts), 4):           # 4 chunks at a time keep memory small
            for b, _ in ex.map(lambda s: get(fid, s, min(s + CHUNK, off + size)), starts[i:i + 4]):
                buf += b
                p = 0
                while p + 46 <= len(buf):
                    assert buf[p:p + 4] == b"PK\x01\x02", "lost directory sync"
                    method = struct.unpack_from("<H", buf, p + 10)[0]
                    crc, cs, us, nl, xl, cl = struct.unpack_from("<IIIHHH", buf, p + 16)
                    o = struct.unpack_from("<I", buf, p + 42)[0]
                    q = p + 46 + nl + xl + cl
                    if q > len(buf):
                        break
                    name = buf[p + 46:p + 46 + nl]
                    if name.endswith(b".csv"):
                        x, e = p + 46 + nl, p + 46 + nl + xl
                        while x + 4 <= e:
                            h, ln = struct.unpack_from("<HH", buf, x)
                            if h == 1:               # zip64 values, in this fixed order, only where needed
                                v = list(struct.unpack_from(f"<{ln // 8}Q", buf, x + 4))
                                us = v.pop(0) if us == 0xFFFFFFFF else us
                                cs = v.pop(0) if cs == 0xFFFFFFFF else cs
                                o = v.pop(0) if o == 0xFFFFFFFF else o
                            x += 4 + ln
                        yield name.decode("utf8"), method, crc, cs, us, o
                    seen += 1
                    p = q
                buf = buf[p:]
            print(f"  {min(i + 4, len(starts))}/{len(starts)} chunks, {seen} members", flush=True)
    assert seen == n and not buf, (seen, n, len(buf))


def cmd_list(root: Path, fid: str) -> None:
    trials: dict[str, dict] = {}
    for name, *rest in directory(fid):
        parts = name.split("/")
        if len(parts) < 3 or not all(re.fullmatch(r"[\w.+-]+", s) and s.strip(".") for s in parts[1:]):
            print("  skipped unexpected path", repr(name))
            continue
        # some trial folders are nested inside another trial -> keep the full path in the key
        trials.setdefault("__".join(parts[1:-1]), {})[parts[-1]] = rest
    tmp = root / "listing.tmp"
    tmp.write_text(json.dumps(trials))
    tmp.replace(root / "listing.json")
    print(f"{len(trials)} trials -> {root / 'listing.json'}")


def member(blob: bytes, base: int, m: list) -> bytes | None:
    method, crc, cs, us, o = m
    h = o - base
    assert blob[h:h + 4] == b"PK\x03\x04", "bad local header"
    d = h + 30 + sum(struct.unpack_from("<HH", blob, h + 26))
    if d + cs > len(blob):
        return None
    raw = blob[d:d + cs]
    out = zlib.decompressobj(-15).decompress(raw) if method == 8 else raw
    assert len(out) == us and zlib.crc32(out) == crc, "CRC mismatch"
    return out


def fetch_trial(fid: str, trial: str, files: dict, dst: Path) -> int:
    items = sorted(((f, files[f]) for f in SMALL if f in files), key=lambda kv: kv[1][4])
    end = lambda m: m[4] + 30 + 400 + m[2]           # local header + name + extra field (upper bound)
    groups: list[list] = []
    for it in items:
        if groups and it[1][4] - end(groups[-1][-1][1]) < GAP:
            groups[-1].append(it)
        else:
            groups.append([it])
    got, traffic = {}, 0
    for g in groups:
        a, b = g[0][1][4], max(end(m) for _, m in g)
        blob, _ = get(fid, a, b)
        traffic += len(blob)
        for f, m in g:
            got[f] = member(blob, a, m)
            assert got[f] is not None, f"{trial}/{f}: truncated"
    tmp = dst / f"{trial}.tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for f, data in got.items():
            z.writestr(f, data)
    tmp.replace(dst / f"{trial}.zip")
    return traffic


def cmd_fetch(root: Path, fid: str, limit: int | None, workers: int) -> None:
    trials = json.loads((root / "listing.json").read_text())
    dst = root / "trials"
    dst.mkdir(exist_ok=True)
    todo = [t for t in sorted(trials)[:limit] if not (dst / f"{t}.zip").exists()]
    print(f"{len(trials)} trials listed, {len(todo)} to fetch", flush=True)
    stop, t0, done, traffic, failed = threading.Event(), time.time(), 0, 0, []

    def job(t: str) -> int | None:
        if stop.is_set():
            return None
        if shutil.disk_usage(root).free < MIN_FREE:
            stop.set()
            raise RuntimeError("less than 1 GB of free disk space")
        try:
            return fetch_trial(fid, t, trials[t], dst)
        except Blocked:
            stop.set()                               # do not hammer Drive, run again later
            raise

    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(job, t): t for t in todo}
        for f in as_completed(futs):
            try:
                n = f.result()
            except Exception as e:                   # one bad trial must not stop the rest
                failed.append((futs[f], repr(e)))
                if len(failed) >= 20:
                    stop.set()
                continue
            if n is None:
                continue
            done += 1
            traffic += n
            if done % 100 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}  {traffic / 1e6:.0f} MB  {time.time() - t0:.0f} s", flush=True)
    print(f"done {done}, failed {len(failed)}, {traffic / 1e6:.1f} MB, {time.time() - t0:.0f} s")
    for t, e in failed[:10]:
        print("  FAILED", t, e)
    if failed or stop.is_set():
        raise SystemExit("incomplete, run the same command again to resume")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["list", "fetch"])
    ap.add_argument("--archive", choices=list(FILE_ID), default="weiss")
    ap.add_argument("--out", type=Path, default=Path("data/poseit"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    root = a.out / a.archive
    root.mkdir(parents=True, exist_ok=True)
    if a.cmd == "list":
        cmd_list(root, FILE_ID[a.archive])
    else:
        cmd_fetch(root, FILE_ID[a.archive], a.limit, a.workers)


if __name__ == "__main__":
    main()
