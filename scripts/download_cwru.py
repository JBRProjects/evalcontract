#!/usr/bin/env python3
"""Download the CWRU 12 kHz drive-end subset listed in data/manifest_cwru.csv.

Default base URL is the historical Case Western Reserve Bearing Data Center
layout. The site has been restructured more than once (certificate/hostname
changes are known), so pass --base-url if the hosting moved; never disable
TLS verification. Downloaded files land in data/raw/cwru/ (git-ignored) and
their SHA-256 sums are written to data/checksums_cwru.sha256; existing files
with a matching recorded sum are skipped.
"""

import argparse
import csv
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "raw" / "cwru"
MANIFEST = ROOT / "data" / "manifest_cwru.csv"
CHECKSUMS = ROOT / "data" / "checksums_cwru.sha256"
DEFAULT_BASE = "https://csegroups.case.edu/bearingdatacenter/files/12kDriveEnd"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=DEFAULT_BASE)
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    recorded = {}
    if CHECKSUMS.exists():
        for line in CHECKSUMS.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                recorded[parts[1].lstrip("*")] = parts[0]
    lines = []
    failures = 0
    for i, row in enumerate(rows, 1):
        name = row["source_file"]
        path = DEST / name
        if path.exists() and recorded.get(name) == sha256(path):
            print(f"[{i}/{len(rows)}] skip (verified) {name}")
        else:
            url = f"{args.base_url.rstrip('/')}/{name}"
            print(f"[{i}/{len(rows)}] downloading {url}")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            try:
                with urllib.request.urlopen(req, timeout=300) as resp, path.open("wb") as out:
                    while chunk := resp.read(1 << 20):
                        out.write(chunk)
            except (OSError, urllib.error.URLError) as exc:  # fail loudly, keep going
                failures += 1
                print(f"  FAILED {name}: {exc!r}")
                continue
        lines.append(f"{sha256(path)}  {name}")
    CHECKSUMS.write_text("\n".join(lines) + "\n")
    print(f"wrote {CHECKSUMS} ({len(lines)} files); failures={failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
