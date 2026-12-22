"""Download the pinned server wheels over many connections, and check every hash.

    python fetch_wheels.py --list              # rebuild wheels.json from requirements-server.txt (needs the network)
    python fetch_wheels.py FOLDER --limit 900  # download what FOLDER does not hold yet

The server needs about 4 GB of wheels. An installer that uses one connection took over an hour on a machine whose
connections to the package index were slow. Here a slow part is dropped and asked for again on a new connection.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
PART = 8 * 1024 * 1024
WORKERS = 32
PART_SECONDS = 60       # a part that takes longer is asked for again
TRIES = 8
PLATFORM = re.compile(r"(cp312-cp312|abi3|py3-none|py2\.py3-none)-.*(manylinux[^-]*x86_64|linux_x86_64|any)(\.|-|$)")


class TooSlow(Exception):
    pass


def choose(files: list, hashes: set) -> dict:
    """The one wheel of a release to use: a pinned hash, this platform, the most specific build, then the largest."""
    good = [item for item in files if item["packagetype"] == "bdist_wheel" and item["digests"]["sha256"] in hashes
            and PLATFORM.search(item["filename"]) and "musllinux" not in item["filename"]]
    order = lambda item: (0 if "cp312-cp312" in item["filename"] else 1 if "abi3" in item["filename"] else 2, -item["size"])
    best = min(good, key=order)
    return {"file": best["filename"], "url": best["url"], "sha256": best["digests"]["sha256"], "bytes": best["size"]}


def list_wheels(requirements: str) -> list:
    hashes = set(re.findall(r"sha256:([0-9a-f]{64})", requirements))
    pins = re.findall(r"^([a-z0-9][a-z0-9._-]*)==([^ ;\\]+)", requirements, re.M)

    def one(pin):
        with urllib.request.urlopen(f"https://pypi.org/pypi/{pin[0]}/{pin[1]}/json", timeout=30) as reply:
            return choose(json.load(reply)["urls"], hashes)

    with ThreadPoolExecutor(8) as pool:
        return list(pool.map(one, pins))


def parts(size: int) -> list:
    return [(start, min(start + PART, size) - 1) for start in range(0, size, PART)]


def download_part(url: str, path: Path, first: int, last: int, seconds: float, done) -> None:
    """One range of one file, written in place; done is told about every piece that arrived."""
    end, at = time.monotonic() + seconds, first
    request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=20) as reply, open(path, "r+b") as out:
        if reply.status != 206 and not (reply.status == 200 and first == 0):
            raise OSError(f"HTTP {reply.status} for a range")
        out.seek(first)
        while at <= last and (piece := reply.read(min(1 << 16, last + 1 - at))):
            out.write(piece)
            at += len(piece)
            done(len(piece))
            if time.monotonic() > end:
                raise TooSlow
    if at != last + 1:
        raise OSError("a part ended early")


def digest(path: Path) -> str:
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(wheels: list, folder: Path, limit: float, say=print, part_seconds: float = PART_SECONDS, every: float = 15) -> None:
    """Every wheel, whole and with the right hash, or SystemExit with the reason after at most limit seconds."""
    folder.mkdir(parents=True, exist_ok=True)
    todo = [item for item in wheels if not (folder / item["file"]).is_file()]
    total, got, lock = sum(item["bytes"] for item in todo), [0, 0], threading.Lock()
    start = time.monotonic()
    stop = threading.Event()

    def done(count: int) -> None:
        with lock:
            got[0] += count

    def one(item: dict, first: int, last: int) -> None:
        for number in range(1, TRIES + 1):
            if stop.is_set():
                return
            try:
                return download_part(item["url"], folder / (item["file"] + ".part"), first, last, part_seconds, done)
            except (OSError, TooSlow) as error:
                with lock:
                    got[1] += 1
                if number == TRIES:
                    raise SystemExit(f"{item['file']}: a part failed {TRIES} times, last {type(error).__name__}: {error}") from None
                time.sleep(min(number, 5))

    def watch() -> None:
        while not stop.wait(every):
            passed = time.monotonic() - start
            say(f"wheels: {got[0] / 1e9:.2f} GB received of {total / 1e9:.2f}, {got[0] / 1e6 / passed:.1f} MB/s, {got[1]} parts asked again")
            if passed > limit:
                stop.set()

    for item in todo:
        with open(folder / (item["file"] + ".part"), "wb") as file:
            file.truncate(item["bytes"])
    threading.Thread(target=watch, daemon=True).start()
    pool = ThreadPoolExecutor(WORKERS)
    try:
        jobs = [pool.submit(one, item, *part) for item in sorted(todo, key=lambda item: -item["bytes"]) for part in parts(item["bytes"])]
        for job in as_completed(jobs):
            job.result()
        if time.monotonic() - start > limit or stop.is_set():
            raise SystemExit(f"the wheels were not here after {limit:.0f} s: {got[0] / 1e9:.2f} of {total / 1e9:.2f} GB. This machine's network is too slow.")
    finally:
        stop.set()
        pool.shutdown(cancel_futures=True)
    for item in todo:
        path = folder / (item["file"] + ".part")
        if digest(path) != item["sha256"]:
            raise SystemExit(f"{item['file']} does not have the pinned hash")
        os.replace(path, folder / item["file"])
    say(f"wheels: {len(todo)} files, {total / 1e9:.2f} GB, every hash right, {time.monotonic() - start:.0f} s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--limit", type=float, default=900)
    args = parser.parse_args()
    if args.list:
        wheels = list_wheels((ROOT / "requirements-server.txt").read_text())
        (ROOT / "wheels.json").write_text(json.dumps(wheels, indent=0) + "\n")
        print(f"{len(wheels)} wheels, {sum(item['bytes'] for item in wheels) / 1e9:.2f} GB")
        return 0
    if args.folder is None:
        parser.error("name a folder")
    fetch(json.loads((ROOT / "wheels.json").read_text()), args.folder, args.limit, lambda text: print(text, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
