"""Build per-unit, per-day flood-occurrence labels for the study area from
Seoul's official flood-trace survey (SEL_FLOODMAP_2022.shp).

Spatial join: a drainage unit is labeled flooded on a given date if its
polygon intersects any flood-trace polygon whose parsed event date matches.
Severity (max recorded depth, m) is kept as an auxiliary column.

F_SAT_YMD is messy in the source data (plain "20220808", "20220808 - 0906",
"2022-12-30" all appear) -- parsed by stripping non-digits and taking the
first 8 characters, which recovers YYYYMMDD in every observed variant.

Run: python run.py labels
"""
from __future__ import annotations

import re
from pathlib import Path

import geopandas as gpd
import pandas as pd

from floodwatch import config

FLOODMAP_SHP = config.FLOODMAP_SHP
UNITS_GPKG = config.UNITS_GPKG
OUT_PARQUET = config.LABELS

STUDY_DISTRICTS = config.STUDY_DISTRICTS
DATE_RANGE = pd.date_range(config.PERIOD_START, config.PERIOD_END, freq="D")


def parse_date(raw) -> str | None:
    digits = re.sub(r"\D", "", str(raw))
    if len(digits) < 8:
        return None
    ymd = digits[:8]
    try:
        return pd.Timestamp(ymd).strftime("%Y-%m-%d")
    except ValueError:
        return None


def main():
    units = gpd.read_file(UNITS_GPKG)[["unit_id", "geometry"]]
    print(f"{len(units)} drainage units loaded", flush=True)

    flood = gpd.read_file(FLOODMAP_SHP)
    flood = flood[flood.GU_NAM.isin(STUDY_DISTRICTS)].copy()
    print(f"{len(flood)} flood-trace polygons in the study districts (all dates)", flush=True)

    flood["event_date"] = flood["F_SAT_YMD"].apply(parse_date)
    flood = flood[flood["event_date"].notna()]
    flood["event_date"] = pd.to_datetime(flood["event_date"])
    flood = flood[(flood.event_date >= config.PERIOD_START) & (flood.event_date <= config.PERIOD_END)]
    print(f"{len(flood)} flood-trace polygons parsed to August 2022 dates", flush=True)
    print(flood.event_date.dt.date.value_counts().sort_index(), flush=True)

    if units.crs != flood.crs:
        flood = flood.to_crs(units.crs)

    joined = gpd.sjoin(units, flood[["event_date", "F_SHIM", "geometry"]], how="inner", predicate="intersects")
    print(f"{len(joined)} unit-flood intersections", flush=True)

    per_unit_day = (
        joined.groupby(["unit_id", "event_date"])
        .agg(max_depth_m=("F_SHIM", "max"))
        .reset_index()
        .rename(columns={"event_date": "date"})
    )
    per_unit_day["flooded"] = 1

    full_grid = pd.MultiIndex.from_product(
        [units["unit_id"].values, DATE_RANGE], names=["unit_id", "date"]
    ).to_frame(index=False)

    out = full_grid.merge(per_unit_day, on=["unit_id", "date"], how="left")
    out["flooded"] = out["flooded"].fillna(0).astype(int)
    out["max_depth_m"] = out["max_depth_m"].fillna(0.0)

    Path(OUT_PARQUET).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT_PARQUET)
    print(f"\nWrote {len(out)} rows -> {OUT_PARQUET}", flush=True)
    print(f"positive unit-days: {out.flooded.sum()}  unique flooded units: {out[out.flooded==1].unit_id.nunique()}", flush=True)
    print(f"flooded dates: {sorted(out[out.flooded==1].date.dt.date.unique())}", flush=True)


if __name__ == "__main__":
    main()
