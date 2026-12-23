"""Paths and settings for the whole pipeline, in one place.

Every path can be overridden with an environment variable or a line in the
project's .env file (see .env.example), so no script holds a machine-specific
path.
"""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(REPO_ROOT / ".env")


def _path(var: str, default: Path) -> Path:
    return Path(os.getenv(var, str(default)))


# Working directory for everything the pipeline writes
DATA_DIR = _path("FLOODWATCH_DATA_DIR", REPO_ROOT / "data")

# Raw inputs (not redistributed)
HSP_ROOT = _path("HSP_ROOT", DATA_DIR / "raw" / "HSP")                      # RDR_HSP_EXT_*.bin.gz, one folder per day
HSP_LATLON_NC = _path("HSP_LATLON_NC", DATA_DIR / "raw" / "rdr_500m_latlon.nc")
LDAPS_ROOT = _path("LDAPS_ROOT", DATA_DIR / "raw" / "LDAPS")                 # l015_ncpc_unis_*.grib, YYYY/MM folders
FLOODMAP_SHP = _path("FLOODMAP_SHP", DATA_DIR / "raw" / "SEL_FLOODMAP_2022.shp")
UNITS_GPKG = _path("UNITS_GPKG", DATA_DIR / "geometry" / "units.gpkg")      # drainage-unit polygons + static attributes

# Intermediate and output files
PROCESSED_DIR = DATA_DIR / "processed"
HSP_UNITS = PROCESSED_DIR / "hsp_units_202208.parquet"
LDAPS_UNITS = PROCESSED_DIR / "ldaps_units_202208.parquet"
LABELS = PROCESSED_DIR / "labels_202208.parquet"
FEATURE_TABLE = PROCESSED_DIR / "feature_table_202208.parquet"
MODEL_DIR = PROCESSED_DIR / "model"
DASHBOARD_DIR = PROCESSED_DIR / "dashboard"

# Study setup
STUDY_DISTRICTS = ["관악구", "구로구", "영등포구", "동작구"]   # Gwanak, Guro, Yeongdeungpo, Dongjak
PERIOD_START, PERIOD_END = "2022-08-01", "2022-08-31"
TRAIN_END = "2022-08-24"          # chronological split: test = 25-31 Aug
