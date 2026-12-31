#!/usr/bin/env python3
"""Bounded-backoff probe of the PU KAt index, timestamp-logged.

Attempts the index URL at t=0, +15s, +30s, +60s (bounded: 4 attempts).
Every attempt (UTC timestamp, HTTP status) is appended to
docs/pu_staging_attempts.log. On HTTP 200 it runs scripts/stage_pu.py;
otherwise it exits 1 leaving the D7 tag gate blocked. Manifest
regeneration is never treated as staging proof.
"""

import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
URL = "https://groups.uni-paderborn.de/kat/BearingDataCenter/KA01.rar"
LOG = ROOT / "docs" / "pu_staging_attempts.log"
DELAYS = [0, 15, 30, 60]


def probe() -> str:
    result = subprocess.run(
        ["curl", "-s", "-o", "NUL" if sys.platform.startswith("win") else "/dev/null",
         "-w", "%{http_code}", URL],
        capture_output=True, text=True, timeout=120, check=False,
    )
    return result.stdout.strip() or f"curl-exit-{result.returncode}"


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for attempt, delay in enumerate(DELAYS, 1):
        if delay:
            time.sleep(delay)
        stamp = datetime.now(timezone.utc).isoformat()
        status = probe()
        line = f"{stamp} attempt={attempt} url={URL} http_status={status}"
        print(line, flush=True)
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if status == "200":
            print("Source reachable; running scripts/stage_pu.py ...", flush=True)
            return subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "stage_pu.py")], check=False
            ).returncode
    print("Still unreachable after bounded backoff; D7 remains blocked. No staging claimed.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
