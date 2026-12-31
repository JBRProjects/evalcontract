#!/usr/bin/env python3
"""Stage PU one bearing at a time (disk-tight workflow).

For each manifest bearing: download <CODE>.rar from the KAt DataCenter
index (https://groups.uni-paderborn.de/kat/BearingDataCenter/, CC BY-NC 4.0),
record SHA-256 (publisher provides none), extract with bsdtar/libarchive,
load-check every .mat, extract the vibration channel to
data/processed/pu/<CODE>.npz (float32, one array per recording), then delete
the .rar and extracted .mat files. Checksums for every .mat are kept in
data/checksums_pu.sha256 so deletion loses no integrity record.
A bearing already present in data/processed/pu/ is skipped.
No fault classifier is trained here.
"""

import csv
import hashlib
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest_pu.csv"
RAW_RAR = ROOT / "data" / "raw" / "pu_rar"
TMP = ROOT / "data" / "raw" / "pu_tmp"
PROCESSED = ROOT / "data" / "processed" / "pu"
CHECKSUMS = ROOT / "data" / "checksums_pu.sha256"
INDEX = "https://groups.uni-paderborn.de/kat/BearingDataCenter"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_vibration(obj, depth=0):
    """Best-effort vibration array from a loaded PU .mat structure."""
    candidates = []
    if depth > 6:
        return None
    if isinstance(obj, dict):
        for key, value in obj.items():
            if "vibration" in str(key).lower() and isinstance(value, np.ndarray):
                candidates.append(value)
            found = find_vibration(value, depth + 1)
            if found is not None:
                candidates.append(found)
    elif isinstance(obj, np.ndarray) and obj.dtype == object:
        for item in obj.ravel():
            found = find_vibration(item, depth + 1)
            if found is not None:
                candidates.append(found)
    elif isinstance(obj, np.void) and obj.dtype.names:
        for field in obj.dtype.names:
            if "vibration" in field.lower():
                candidates.append(obj[field])
            if field == "Data":
                candidates.append(obj[field])
            found = find_vibration(obj[field], depth + 1)
            if found is not None:
                candidates.append(found)
    numeric = [
        c for c in candidates
        if isinstance(c, np.ndarray) and np.issubdtype(c.dtype, np.number) and c.size > 1000
    ]
    if not numeric:
        return None
    return max(numeric, key=lambda c: c.size)


def download(url: str, dest: Path) -> None:
    curl = shutil.which("curl")
    if curl:
        result = subprocess.run(
            [curl, "-fsSL", "-o", str(dest), url],
            capture_output=True, text=True, timeout=1200, check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"curl failed ({result.returncode}) for {url}: {result.stderr.strip()[:200]}"
            )
        return
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                               "AppleWebKit/537.36 Chrome/120 Safari/537.36"},
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} for {url}")
        with dest.open("wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)


def main() -> int:
    RAW_RAR.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    bearings = sorted({r["bearing_id"] for r in rows})
    expected = {}
    for row in rows:
        expected.setdefault(row["bearing_id"], set()).add(row["source_file"])

    checksum_lines = []
    if CHECKSUMS.exists():
        checksum_lines = CHECKSUMS.read_text(encoding="utf-8").splitlines()
    recorded = {line.split()[-1].lstrip("*"): line.split()[0] for line in checksum_lines if len(line.split()) == 2}

    failures = []
    for i, code in enumerate(bearings, 1):
        out_npz = PROCESSED / f"{code}.npz"
        if out_npz.exists():
            print(f"[{i}/{len(bearings)}] skip (processed) {code}")
            continue
        rar = RAW_RAR / f"{code}.rar"
        try:
            if not rar.exists():
                print(f"[{i}/{len(bearings)}] downloading {code}.rar ...")
                download(f"{INDEX}/{code}.rar", rar)
            print(f"[{i}/{len(bearings)}] {code}: rar sha256 {sha256(rar)}")
            if TMP.exists():
                shutil.rmtree(TMP)
            TMP.mkdir(parents=True)
            extract = subprocess.run(
                ["tar", "-xf", str(rar), "-C", str(TMP)],
                check=False, capture_output=True, text=True, timeout=600,
            )
            if extract.returncode != 0:
                raise RuntimeError(f"tar extract failed: {extract.stderr.strip()[:300]}")
            mats = sorted(TMP.rglob("*.mat"))
            arrays = {}
            for mat in mats:
                digest = sha256(mat)
                if recorded.get(mat.name) not in (None, digest):
                    raise RuntimeError(f"checksum mismatch vs earlier record: {mat.name}")
                recorded[mat.name] = digest
                signal = find_vibration(loadmat(mat))
                if signal is None:
                    raise RuntimeError(f"no vibration channel found in {mat.name}")
                arrays[mat.stem] = np.asarray(signal).ravel().astype(np.float32)
            missing = expected[code] - {f"{stem}.mat" for stem in arrays}
            if missing:
                raise RuntimeError(f"{code}: {len(missing)} manifest files missing after extract, e.g. {sorted(missing)[:3]}")
            np.savez_compressed(out_npz, **arrays)
            print(f"[{i}/{len(bearings)}] {code}: extracted {len(arrays)} recordings -> {out_npz.name}")
            rar.unlink()
            shutil.rmtree(TMP)
        except (OSError, RuntimeError, ValueError, KeyError,
                subprocess.SubprocessError, urllib.error.URLError) as exc:
            failures.append(f"{code}: {exc!r}")
            print(f"[{i}/{len(bearings)}] FAILED {code}: {exc!r}")

    CHECKSUMS.write_text(
        "\n".join(f"{recorded[name]}  {name}" for name in sorted(recorded)) + "\n",
        encoding="utf-8",
    )
    print(f"checksums recorded: {len(recorded)} -> {CHECKSUMS}")
    if failures:
        print("FAILURES:")
        for failure in failures:
            print(f"  {failure}")
        return 1
    print(f"Staged {len(bearings)} PU bearings into {PROCESSED}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
