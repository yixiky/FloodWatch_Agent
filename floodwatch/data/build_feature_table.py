"""Merge HSP antecedent features, LDAPS forecast features, static terrain
features, and flood-occurrence labels into one per-unit, per-day training
table for August 2022.

Granularity: one row per (unit_id, date). HSP gives same-day and trailing
antecedent rain. LDAPS gives the 03 KST run's 12 h-ahead forecast for that
date (the earliest run of the day).

Run: python run.py features
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from floodwatch import config

HSP_PARQUET = config.HSP_UNITS
LDAPS_PARQUET = config.LDAPS_UNITS
LABELS_PARQUET = config.LABELS
UNITS_GPKG = config.UNITS_GPKG
OUT_PARQUET = config.FEATURE_TABLE

STATIC_COLS = ["unit_id", "impervious", "area_m2", "perimeter_m", "compactness", "dem_valid_frac", "lc_group"]


def build_hsp_daily_features() -> pd.DataFrame:
    hsp = pd.read_parquet(HSP_PARQUET)
    hsp["timestamp"] = hsp["timestamp"].dt.tz_localize(None)
    hsp["date"] = hsp["timestamp"].dt.normalize()
    hsp["rain_mm_10min"] = hsp["rain_rate_mmhr"] * (10.0 / 60.0)

    daily = hsp.groupby(["unit_id", "date"]).agg(
        rain_mm_day=("rain_mm_10min", "sum"),
        wet_n_10min=("rain_rate_mmhr", lambda s: (s > 0).sum()),
    ).reset_index()

    # hourly max within the day, for rmax1h-style intensity
    hsp["hour"] = hsp["timestamp"].dt.floor("h")
    hourly = hsp.groupby(["unit_id", "hour"])["rain_mm_10min"].sum().reset_index(name="rain_mm_hr")
    hourly["date"] = hourly["hour"].dt.normalize()
    rmax1h = hourly.groupby(["unit_id", "date"])["rain_mm_hr"].max().reset_index(name="rmax1h_mm")

    daily = daily.merge(rmax1h, on=["unit_id", "date"], how="left")
    daily = daily.sort_values(["unit_id", "date"])

    # trailing antecedent-rain windows, per unit
    daily["api1_mm"] = daily.groupby("unit_id")["rain_mm_day"].transform(lambda s: s.rolling(1, min_periods=1).sum())
    daily["api3_mm"] = daily.groupby("unit_id")["rain_mm_day"].transform(lambda s: s.rolling(3, min_periods=1).sum())
    daily["api7_mm"] = daily.groupby("unit_id")["rain_mm_day"].transform(lambda s: s.rolling(7, min_periods=1).sum())
    return daily


def build_ldaps_daily_features() -> pd.DataFrame:
    ldaps = pd.read_parquet(LDAPS_PARQUET)
    ldaps = ldaps[ldaps["issue_time"].dt.hour == 3].copy()  # 03 KST run of each day
    ldaps["date"] = ldaps["issue_time"].dt.normalize()

    def rolling_max_sum(g: pd.DataFrame, window: int) -> pd.Series:
        g = g.sort_values("forecast_hour")
        return g["rain_mm"].rolling(window, min_periods=1).sum().max()

    agg = ldaps.groupby(["unit_id", "date"]).apply(
        lambda g: pd.Series({
            "fc_rain_12h_mm": g["rain_mm"].sum(),
            "fc_r1h_max_mm": g["rain_mm"].max(),
            "fc_r3h_max_mm": rolling_max_sum(g, 3),
            "fc_r6h_max_mm": rolling_max_sum(g, 6),
        }),
        include_groups=False,
    ).reset_index()
    return agg


def main():
    print("Building HSP daily features...", flush=True)
    hsp_daily = build_hsp_daily_features()
    print(f"  {len(hsp_daily)} unit-day rows", flush=True)

    print("Building LDAPS daily forecast features...", flush=True)
    ldaps_daily = build_ldaps_daily_features()
    print(f"  {len(ldaps_daily)} unit-day rows", flush=True)

    static = gpd.read_file(UNITS_GPKG)[STATIC_COLS]
    labels = pd.read_parquet(LABELS_PARQUET)

    out = labels.merge(hsp_daily, on=["unit_id", "date"], how="left")
    out = out.merge(ldaps_daily, on=["unit_id", "date"], how="left")
    out = out.merge(static, on="unit_id", how="left")

    Path(OUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET)
    print(f"\nWrote {len(out)} rows, {out.shape[1]} columns -> {OUT_PARQUET}", flush=True)
    print(f"columns: {out.columns.tolist()}", flush=True)
    print(f"missing LDAPS rows (03KST issuance not present): {out.fc_rain_12h_mm.isna().sum()}", flush=True)
    print(f"positive labels: {out.flooded.sum()} / {len(out)}", flush=True)


if __name__ == "__main__":
    main()
