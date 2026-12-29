#!/usr/bin/env python3
"""Stage Paderborn (PU) files and generate/verify their SHA-256 checksums.

PU (~20.8 GB unzipped) is distributed by the KAt DataCenter, University of
Paderborn (CC BY-NC 4.0 per Lessmeier et al. 2016; research use with
attribution). There is no stable direct-download URL to hard-code, so this
script does not fabricate one: place the downloaded .mat files (or a copy)
under data/raw/pu/ --flat or in per-bearing folders-- and this script
verifies every file listed in data/manifest_pu.csv is present and writes
data/checksums_pu.sha256. Missing files are reported, never invented.
"""

import argparse
import csv
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "raw" / "pu"
MANIFEST = ROOT / "data" / "manifest_pu.csv"
CHECKSUMS = ROOT / "data" / "checksums_pu.sha256"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-dir", type=Path, default=None,
                        help="copy .mat files from this directory tree into data/raw/pu/")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    if args.from_dir is not None:
        copied = 0
        for src in args.from_dir.rglob("*.mat"):
            dst = DEST / src.name
            if not dst.exists():
                shutil.copy2(src, dst)
                copied += 1
        print(f"copied {copied} files from {args.from_dir} into {DEST}")
    with MANIFEST.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    lines, missing = [], []
    for row in rows:
        path = DEST / row["source_file"]
        if path.exists():
            lines.append(f"{sha256(path)}  {row['source_file']}")
        else:
            missing.append(row["source_file"])
    if lines:
        CHECKSUMS.write_text("\n".join(lines) + "\n")
    print(f"present: {len(lines)}/{len(rows)}; missing: {len(missing)}")
    for name in missing[:10]:
        print(f"  missing e.g. {name}")
    if missing:
        print("Download PU from the KAt DataCenter (CC BY-NC 4.0), place files in data/raw/pu/, rerun.")
        return 1
    print(f"wrote {CHECKSUMS}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
