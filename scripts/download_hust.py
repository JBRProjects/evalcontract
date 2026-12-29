#!/usr/bin/env python3
"""Download HUST bearing files from Mendeley and verify publisher SHA-256.

Source: Mendeley Data DOI 10.17632/cbv7jyx4p9 (CC BY 4.0). Files land in
data/raw/hust/ (git-ignored). Existing files with a matching hash are
skipped; a hash mismatch fails loudly and is never silently overwritten
with a fresh download. No fault classifier is trained here.
"""

import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "raw" / "hust"
API = "https://data.mendeley.com/public-api/datasets/cbv7jyx4p9"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(API, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        files = json.load(resp)["files"]
    mat = [f for f in files if f["filename"].endswith(".mat")]
    print(f"HUST: {len(mat)} .mat files, {sum(f['size'] for f in mat) / 1e9:.2f} GB to {DEST}")
    failures = 0
    for i, entry in enumerate(sorted(mat, key=lambda f: f["filename"]), 1):
        path = DEST / entry["filename"]
        expected = entry["content_details"]["sha256_hash"]
        if path.exists() and sha256(path) == expected:
            print(f"[{i}/{len(mat)}] skip (verified) {entry['filename']}")
            continue
        if path.exists():
            print(f"[{i}/{len(mat)}] hash mismatch on existing file, redownloading {entry['filename']}")
            path.unlink()
        req = urllib.request.Request(
            entry["content_details"]["download_url"],
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                                   "AppleWebKit/537.36 Chrome/120 Safari/537.36"},
        )
        with urllib.request.urlopen(req, timeout=300) as resp, path.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        got = sha256(path)
        if got != expected:
            failures += 1
            print(f"[{i}/{len(mat)}] CHECKSUM MISMATCH {entry['filename']}: {got} != {expected}")
        else:
            print(f"[{i}/{len(mat)}] ok {entry['filename']}")
    if failures:
        print(f"FAILED: {failures} checksum mismatches")
        return 1
    print("All HUST files downloaded and verified.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
