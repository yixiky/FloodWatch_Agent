"""Decode raw KMA HSP radar rainfall files and match them to drainage units.

Each 10-minute RDR_HSP_EXT_*.bin.gz file is decoded to a 500 m rain-rate grid,
and every drainage unit takes the value of its nearest grid cell (KD-tree).

Output: one row per (unit_id, timestamp) with rain_rate_mmhr, for August 2022.
Run:    python run.py hsp
"""
from __future__ import annotations

import glob
import gzip
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from floodwatch import config

HSP_ROOT = config.HSP_ROOT
LATLON_NC = config.HSP_LATLON_NC
UNITS_GPKG = config.UNITS_GPKG
OUT_PARQUET = config.HSP_UNITS

NX, NY = 2305, 2881
KST = timezone(timedelta(hours=9))
UTC = timezone.utc

FNAME_RE = re.compile(r"_(\d{12})\.bin\.gz$")


def read_hsp(file_name: str) -> np.ndarray:
    """Decode one RDR_HSP_EXT_*.bin.gz file to a (NY, NX) mm/hr rain-rate grid."""
    with open(file_name, "rb") as f:
        decompressed = gzip.decompress(f.read())
    rain_rate = (
        np.frombuffer(decompressed, dtype="<i2", offset=4, count=NX * NY)
        .astype(np.float32)
        .reshape(NY, NX)
    )
    rain_rate[rain_rate <= -30000] = np.nan
    rain_rate /= 100.0
    return rain_rate


def list_hsp_files(date_str: str) -> list[str]:
    day_dir = HSP_ROOT / date_str
    return sorted(glob.glob(str(day_dir / "RDR_HSP_EXT_*.bin.gz")))


def file_timestamp_kst(fpath: str) -> pd.Timestamp:
    m = FNAME_RE.search(Path(fpath).name)
    if m is None:
        raise ValueError(f"cannot parse timestamp from {fpath}")
    return pd.Timestamp(datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=KST))


def build_unit_index() -> tuple[pd.DataFrame, np.ndarray]:
    units = gpd.read_file(UNITS_GPKG)[["unit_id", "lon", "lat"]]

    grid = xr.open_dataset(LATLON_NC)
    grid_lon = grid["lon"].values.ravel()
    grid_lat = grid["lat"].values.ravel()
    tree = cKDTree(np.column_stack([grid_lon, grid_lat]))

    _, idx = tree.query(np.column_stack([units["lon"].values, units["lat"].values]))
    return units, idx


def main():
    print("Building unit -> grid-cell index...", flush=True)
    units, flat_idx = build_unit_index()
    print(f"{len(units)} units matched to HSP grid cells", flush=True)

    dates = pd.date_range(config.PERIOD_START, config.PERIOD_END, freq="D")
    rows = []
    for d in dates:
        date_str = d.strftime("%Y%m%d")
        files = list_hsp_files(date_str)
        if not files:
            print(f"SKIP {date_str} - no files found", flush=True)
            continue
        for fpath in files:
            ts = file_timestamp_kst(fpath)
            grid = read_hsp(fpath)
            vals = grid.ravel()[flat_idx]
            rows.append(pd.DataFrame({
                "unit_id": units["unit_id"].values,
                "timestamp": ts,
                "rain_rate_mmhr": vals,
            }))
        print(f"{date_str}  {len(files)} files decoded", flush=True)

    out = pd.concat(rows, ignore_index=True)
    out["rain_rate_mmhr"] = out["rain_rate_mmhr"].fillna(0.0).clip(lower=0.0)
    Path(OUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET)
    print(f"\nWrote {len(out)} rows -> {OUT_PARQUET}", flush=True)
    print(f"timestamps: {out.timestamp.nunique()}  units: {out.unit_id.nunique()}", flush=True)


if __name__ == "__main__":
    main()
