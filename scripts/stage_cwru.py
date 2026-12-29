#!/usr/bin/env python3
"""Stage CWRU: download (official host), load-check every file, extract the
drive-end channel, resample normal-baseline files 48 kHz -> 12 kHz
(anti-aliased, factor 1/4), and record SHA-256 into the manifest.

Raw .mat files stay in data/raw/cwru/ (git-ignored, ~120 MB total).
Processed single-channel arrays land in data/processed/cwru/<num>.npz
(git-ignored). Fault files are already 12 kHz and are not resampled.
Normal-baseline rate basis: CWRU documents the normal baseline at 48 kHz;
staged file lengths + shaft-harmonic spacing confirm it (DECISIONS.md).
No fault classifier is trained here.
"""

import csv
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "cwru"
PROCESSED = ROOT / "data" / "processed" / "cwru"
MANIFEST = ROOT / "data" / "manifest_cwru.csv"
CHECKSUMS = ROOT / "data" / "checksums_cwru.sha256"
BASE = "https://engineering.case.edu/sites/default/files"
TARGET_FS = 12000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys()) if rows else []

    checksum_lines = []
    failures = []
    print(f"{'file':>8} {'label':>8} {'raw_n':>8} {'fs_in':>6} {'processed_n':>12}")
    for row in rows:
        name = row["source_file"]
        num = int(Path(name).stem)
        path = RAW / name
        if not path.exists():
            url = f"{BASE}/{name}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=300) as resp, path.open("wb") as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
            except (OSError, urllib.error.URLError) as exc:
                failures.append(f"{name}: download failed: {exc!r}")
                continue
        digest = sha256(path)
        checksum_lines.append(f"{digest}  {name}")
        row["sha256"] = digest
        try:
            data = loadmat(path)
            key = f"X{num:03d}_DE_time"
            signal = np.asarray(data[key]).ravel().astype(float)
        except (KeyError, OSError, ValueError) as exc:
            failures.append(f"{name}: load failed: {exc!r}")
            continue
        fs_in = 48000 if row["label"] == "healthy" else TARGET_FS
        processed = (
            resample_poly(signal, 1, 4) if fs_in != TARGET_FS else signal
        ).astype(np.float32)
        np.savez_compressed(
            PROCESSED / f"{num}.npz",
            data=processed,
            fs_in=np.array([fs_in]),
            fs_out=np.array([TARGET_FS]),
            raw_n=np.array([len(signal)]),
        )
        row["source_note"] = (
            f"CWRU DE; raw fs {fs_in} Hz, raw_n={len(signal)}; "
            + ("resampled x1/4 to 12 kHz at staging" if fs_in != TARGET_FS else "12 kHz as recorded")
        )
        print(f"{name:>8} {row['label']:>8} {len(signal):>8} {fs_in:>6} {len(processed):>12}")

    with MANIFEST.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    CHECKSUMS.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"checksums: {len(checksum_lines)} -> {CHECKSUMS}")
    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"Staged {len(rows)} CWRU files; all loaded; processed in {PROCESSED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
