"""Selective reproducible downloader for PVS (Passive Vehicular Sensors) CSVs.

Downloads only sensor/label/settings CSVs (skipping ~44 GB of MP4 videos)
for PVS 1, 2, 3, 4, and 7 from the Kaggle dataset endpoint and verifies
row alignment between sensor streams and ground-truth labels.
"""

from __future__ import annotations

import io
import os
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATASET_SLUG = "jefmenegazzo/pvs-passive-vehicular-sensors-datasets"
SUBSETS = [1, 2, 3, 4, 7]
FILES = [
    "dataset_gps_mpu_left.csv",
    "dataset_labels.csv",
    "dataset_settings_left.csv",
]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def download_file(subset_id: int, filename: str, dest_path: Path) -> str:
    """Download a single CSV from Kaggle, transparently handling ZIP streams."""
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return "cached"

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    remote_rel = f"PVS {subset_id}/{filename}"
    encoded = urllib.parse.quote(remote_rel, safe="")
    url = (
        f"https://www.kaggle.com/api/v1/datasets/download/"
        f"{DATASET_SLUG}?fileName={encoded}"
    )

    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=180) as resp:
        raw = resp.read()

    if raw[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            members = zf.namelist()
            if not members:
                raise RuntimeError(f"Empty zip archive for {remote_rel}")
            target_member = next(
                (m for m in members if Path(m).name == filename), members[0]
            )
            tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
            with zf.open(target_member) as src, open(tmp_path, "wb") as dst:
                dst.write(src.read())
            os.replace(tmp_path, dest_path)
        return "downloaded_zip"

    tmp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
    with open(tmp_path, "wb") as dst:
        dst.write(raw)
    os.replace(tmp_path, dest_path)
    return "downloaded_raw"


def verify_alignment(subset_dir: Path) -> tuple[int, int, float]:
    """Check row counts of gps_mpu_left and labels and sampling rate."""
    mpu_path = subset_dir / "dataset_gps_mpu_left.csv"
    lbl_path = subset_dir / "dataset_labels.csv"

    # Read only timestamp column for fast verification
    ts = pd.read_csv(mpu_path, usecols=["timestamp"])
    lbl = pd.read_csv(lbl_path)
    n_mpu = len(ts)
    n_lbl = len(lbl)
    if n_mpu != n_lbl:
        raise ValueError(
            f"Row mismatch in {subset_dir.name}: mpu={n_mpu}, labels={n_lbl}"
        )
    dt = ts["timestamp"].diff().dropna()
    fs = float(1.0 / dt.median())
    return n_mpu, n_lbl, fs


def main() -> None:
    print(f"Downloading PVS subsets {SUBSETS} into {DATA_DIR} ...")
    summary_rows = []
    for sid in SUBSETS:
        subset_dir = DATA_DIR / f"PVS_{sid}"
        statuses = {}
        for fname in FILES:
            dest = subset_dir / fname
            status = download_file(sid, fname, dest)
            size_mb = dest.stat().st_size / (1024 * 1024)
            statuses[fname] = f"{status} ({size_mb:.2f} MB)"
            print(f"  [PVS {sid}] {fname}: {statuses[fname]}")

        n_mpu, n_lbl, fs = verify_alignment(subset_dir)
        summary_rows.append((sid, n_mpu, n_lbl, fs))

    print("\n=== Alignment Summary ===")
    print(f"{'Subset':<8} {'MPU Rows':>10} {'Label Rows':>12} {'Est. Fs (Hz)':>14}")
    for sid, n_mpu, n_lbl, fs in summary_rows:
        print(f"PVS_{sid:<4} {n_mpu:>10,} {n_lbl:>12,} {fs:>14.2f}")


if __name__ == "__main__":
    main()
