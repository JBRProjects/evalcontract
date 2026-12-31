#!/usr/bin/env python3
"""Build recording-level manifests in data/ from documented inventories.

One row per recording. Columns: recording_id, dataset, label, bearing_id,
condition, repetition, fault_size, bearing_size, damage_source, source_file,
sha256, in_primary_task, source_note.

CWRU and PU rows come from verified documented schemes (see DECISIONS.md);
their sha256 cells stay blank until the files are downloaded and hashed by
the download scripts. HUST rows come from the actual Mendeley file
inventory (public API), including the publisher sha256 for every file.
"""

import csv
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

COLUMNS = [
    "recording_id", "dataset", "label", "bearing_id", "condition",
    "repetition", "fault_size", "bearing_size", "damage_source",
    "source_file", "sha256", "in_primary_task", "source_note",
]


def _write(name: str, rows: list[dict]) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / name
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


def cwru_rows() -> list[dict]:
    """12 kHz drive-end subset: normal 97-100; IR 105-108/169-172/209-212;
    Ball 118-121/185-188/222-225; Outer@6 130-133/197-200/234-237 (loads 0-3)."""
    rows = []
    groups = [
        ("healthy", None, "DE_healthy", [97, 98, 99, 100]),
        ("inner", "0.007", "DE_inner_0.007", [105, 106, 107, 108]),
        ("inner", "0.014", "DE_inner_0.014", [169, 170, 171, 172]),
        ("inner", "0.021", "DE_inner_0.021", [209, 210, 211, 212]),
        ("ball", "0.007", "DE_ball_0.007", [118, 119, 120, 121]),
        ("ball", "0.014", "DE_ball_0.014", [185, 186, 187, 188]),
        ("ball", "0.021", "DE_ball_0.021", [222, 223, 224, 225]),
        ("outer", "0.007", "DE_outer_0.007", [130, 131, 132, 133]),
        ("outer", "0.014", "DE_outer_0.014", [197, 198, 199, 200]),
        ("outer", "0.021", "DE_outer_0.021", [234, 235, 236, 237]),
    ]
    for label, size, bearing, files in groups:
        for load, num in enumerate(files):
            rows.append({
                "recording_id": f"cwru_{num}",
                "dataset": "cwru",
                "label": label,
                "bearing_id": bearing,
                "condition": str(load),
                "repetition": 1,
                "fault_size": size or "",
                "bearing_size": "",
                "damage_source": "healthy" if label == "healthy" else "artificial",
                "source_file": f"{num}.mat",
                "sha256": "",
                "in_primary_task": "true",
                "source_note": "CWRU 12k DE file-number mapping; normal 97-100 sampling rate to re-verify at load time (preregistration D2)",
            })
    return rows


PU_CONDITIONS = ["N15_M07_F10", "N09_M07_F10", "N15_M01_F10", "N15_M07_F04"]


def pu_rows() -> list[dict]:
    """PU subsets from Lessmeier et al. (2016) Tables 4-6 and Vieira et al.

    Healthy K001-K006 (shared by both damage-source tasks); natural outer
    KA04/15/16/22/30, inner KI04/14/16/17/18/21; artificial outer
    KA01/03/05/06/07/08/09, inner KI01/03/05/07/08. 4 conditions x 20 reps.
    """
    subsets = [
        ("healthy", "healthy", [f"K00{i}" for i in range(1, 7)]),
        ("outer", "natural", ["KA04", "KA15", "KA16", "KA22", "KA30"]),
        ("inner", "natural", ["KI04", "KI14", "KI16", "KI17", "KI18", "KI21"]),
        ("outer", "artificial", ["KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09"]),
        ("inner", "artificial", ["KI01", "KI03", "KI05", "KI07", "KI08"]),
    ]
    rows = []
    for label, source, codes in subsets:
        for code in codes:
            for cond in PU_CONDITIONS:
                for rep in range(1, 21):
                    rows.append({
                        "recording_id": f"{cond}_{code}_{rep}",
                        "dataset": "pu",
                        "label": label,
                        "bearing_id": code,
                        "condition": cond,
                        "repetition": rep,
                        "fault_size": "",
                        "bearing_size": "",
                        "damage_source": source,
                        "source_file": f"{cond}_{code}_{rep}.mat",
                        "sha256": "",
                        "in_primary_task": "true",
                        "source_note": "PU <condition>_<bearing>_<rep>.mat; six-healthy version (K001-K006) incl KI17 (Vieira sec.4.2.2); checksum pending download",
                    })
    return rows


HUST_LABELS = {
    "N": "healthy", "I": "inner", "O": "outer", "B": "ball",
    "IB": "combined_inner_ball", "IO": "combined_inner_outer",
    "OB": "combined_outer_ball",
}
HUST_LOADS = {"00": "0", "02": "200", "04": "400"}


def parse_hust_filename(filename: str):
    """'<prefix><size digit><load 00|02|04>.mat' -> (prefix, size, load) or None."""
    if not filename.endswith(".mat"):
        return None
    stem = filename[:-4]
    load, stem = stem[-2:], stem[:-2]
    size, prefix = stem[-1], stem[:-1]
    if load not in HUST_LOADS or prefix not in HUST_LABELS or not size.isdigit():
        return None
    return prefix, size, HUST_LOADS[load]


def hust_rows(files: list[dict]) -> list[dict]:
    rows = []
    for entry in files:
        parsed = parse_hust_filename(entry["filename"])
        if parsed is None:
            continue
        prefix, size, load = parsed
        label = HUST_LABELS[prefix]
        rows.append({
            "recording_id": entry["filename"][:-4],
            "dataset": "hust",
            "label": label,
            "bearing_id": f"HUST_{prefix}{size}",
            "condition": load,
            "repetition": 1,
            "fault_size": "",
            "bearing_size": f"620{size}",
            "damage_source": "artificial" if prefix != "N" else "healthy",
            "source_file": entry["filename"],
            "sha256": entry.get("content_details", {}).get("sha256_hash", ""),
            "in_primary_task": "true" if prefix in ("N", "I", "O", "B") else "false",
            "source_note": "Mendeley public-API file inventory (publisher sha256); specimen = prefix+size",
        })
    rows.sort(key=lambda r: r["source_file"])
    return rows


def fetch_hust_files() -> list[dict]:
    url = "https://data.mendeley.com/public-api/datasets/cbv7jyx4p9"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["files"]


def main() -> None:
    _write("manifest_cwru.csv", cwru_rows())
    _write("manifest_pu.csv", pu_rows())
    _write("manifest_hust.csv", hust_rows(fetch_hust_files()))


if __name__ == "__main__":
    main()
