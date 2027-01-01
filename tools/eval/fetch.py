#!/usr/bin/env python3
"""Download the everyday-scene videos listed in videos.json (about 200 MB) and check their sha256."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen

MANIFEST = Path(__file__).with_name("videos.json")


def fetch(video: dict, out: Path) -> str:
    """Return the sha256 of the local file, downloading it first when it is missing."""
    path = out / video["file"]
    if not path.exists():
        url = video.get("url") or "https://commons.wikimedia.org/wiki/Special:FilePath/" + quote(video["commons"])
        headers = {"User-Agent": "video-test-client/1.0"}
        if "bytes" in video:
            headers["Range"] = f"bytes=0-{video['bytes'] - 1}"
        for attempt in range(4):
            try:
                data = urlopen(Request(url, headers=headers), timeout=120).read()
                break
            except HTTPError as exc:
                if exc.code != 429 or attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        path.write_bytes(data)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    bad = 0
    for video in json.loads(MANIFEST.read_text(encoding="utf-8"))["videos"]:
        digest = fetch(video, args.out)
        ok = digest == video.get("sha256")
        bad += not ok
        print(f"{'ok      ' if ok else 'MISMATCH'} {video['file']} {digest}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
