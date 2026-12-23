"""Decode archived KMA LDAPS forecast GRIB files and match them to drainage
units, hour by hour, for the four long-lead runs per day (03/09/15/21 KST,
h000..h012).

Uses the same KD-tree nearest-neighbour matching as hsp_to_units.py, applied
to the curvilinear ~1.5 km LDAPS grid.

Output: one row per (issue_time, unit_id, forecast_hour), hourly rain_mm
(the increment for that forecast hour, mm/hr-equivalent since it's a 1h
accumulation), for August 2022.
Run:    python run.py ldaps
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.spatial import cKDTree

from floodwatch import config

LDAPS_ROOT = config.LDAPS_ROOT
UNITS_GPKG = config.UNITS_GPKG
OUT_PARQUET = config.LDAPS_UNITS

ISSUE_HOURS = (3, 9, 15, 21)
HORIZON_HOURS = 12


def ldaps_file(date: pd.Timestamp, issue_hour: int, hour: int) -> Path:
    return LDAPS_ROOT / f"{date:%Y}" / f"{date:%m}" / f"l015_ncpc_unis_{date:%Y%m%d}{issue_hour:02d}KST_h{hour:03d}.grib"


def load_issuance_cube(date: pd.Timestamp, issue_hour: int, horizon_hours: int = HORIZON_HOURS):
    """(horizon_hours+1, ny, nx) cumulative ncpcp (mm) + lat/lon grid for one issuance."""
    accum, lat, lon = None, None, None
    for k, h in enumerate(range(horizon_hours + 1)):
        p = ldaps_file(date, issue_hour, h)
        if not p.exists():
            raise FileNotFoundError(str(p))
        with xr.open_dataset(p, engine="cfgrib") as ds:
            v = ds["ncpcp"].values.astype("float32")
            if accum is None:
                lat, lon = ds["latitude"].values, ds["longitude"].values
                accum = np.zeros((horizon_hours + 1, *v.shape), dtype="float32")
            accum[k] = np.nan_to_num(v, nan=0.0)
    return accum, lat, lon


def build_unit_index(grid_lon: np.ndarray, grid_lat: np.ndarray):
    units = gpd.read_file(UNITS_GPKG)[["unit_id", "lon", "lat"]]
    tree = cKDTree(np.column_stack([grid_lon.ravel(), grid_lat.ravel()]))
    _, idx = tree.query(np.column_stack([units["lon"].values, units["lat"].values]))
    return units, idx


def main():
    dates = pd.date_range(config.PERIOD_START, config.PERIOD_END, freq="D")
    rows = []
    unit_idx_cache = None
    units = None

    for d in dates:
        for issue_hour in ISSUE_HOURS:
            try:
                accum, lat, lon = load_issuance_cube(d, issue_hour)
            except FileNotFoundError as e:
                print(f"SKIP {d:%Y-%m-%d} {issue_hour:02d}KST - {e}", flush=True)
                continue

            if unit_idx_cache is None:
                units, unit_idx_cache = build_unit_index(lon, lat)

            hourly = np.clip(np.diff(accum, axis=0), 0.0, None)  # (12, ny, nx) mm per hour
            flat = hourly.reshape(hourly.shape[0], -1)
            per_unit = flat[:, unit_idx_cache]  # (12, n_units)

            issue_time = pd.Timestamp(f"{d:%Y-%m-%d} {issue_hour:02d}:00:00")
            for fh in range(hourly.shape[0]):
                rows.append(pd.DataFrame({
                    "unit_id": units["unit_id"].values,
                    "issue_time": issue_time,
                    "forecast_hour": fh + 1,
                    "rain_mm": per_unit[fh],
                }))
            print(f"{d:%Y-%m-%d} {issue_hour:02d}KST  decoded", flush=True)

    out = pd.concat(rows, ignore_index=True)
    Path(OUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET)
    print(f"\nWrote {len(out)} rows -> {OUT_PARQUET}", flush=True)
    print(f"issuances: {out.issue_time.nunique()}  units: {out.unit_id.nunique()}", flush=True)


if __name__ == "__main__":
    main()
