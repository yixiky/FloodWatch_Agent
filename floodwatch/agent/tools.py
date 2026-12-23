"""Deterministic query tools used by the LLM agent and the dashboard.

No LLM calls here on purpose: this module is pure pandas/geopandas lookups
over the already-trained Watch (HSP) and Warning (LDAPS) tiers, so the
numbers behind any briefing are deterministic and independently checkable,
not something the model invents.
"""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd

from floodwatch import config

MODEL_ROOT = config.MODEL_DIR
UNITS_PATH = config.UNITS_GPKG

_units_cache: pd.DataFrame | None = None


def _load_units() -> pd.DataFrame:
    global _units_cache
    if _units_cache is None:
        gdf = gpd.read_file(UNITS_PATH, columns=["unit_id", "lon", "lat", "lc_name"])
        _units_cache = pd.DataFrame(gdf.drop(columns="geometry", errors="ignore"))
    return _units_cache


def _load_tier(tier: str):
    assert tier in ("watch", "warning"), f"unknown tier: {tier}"
    out_dir = MODEL_ROOT / tier
    preds = pd.read_parquet(out_dir / "test_predictions.parquet")
    shap_df = pd.read_parquet(out_dir / "shap_values_test.parquet")
    return preds, shap_df


def available_dates(tier: str) -> list[str]:
    preds, _ = _load_tier(tier)
    return sorted(pd.to_datetime(preds["date"]).dt.strftime("%Y-%m-%d").unique().tolist())


def top_drivers_for_row(shap_row: pd.Series, n: int = 3) -> list[dict]:
    ranked = shap_row.reindex(shap_row.abs().sort_values(ascending=False).index)
    return [
        {"feature": feat, "shap_value": round(float(val), 5)}
        for feat, val in ranked.head(n).items()
    ]


def get_risk_summary(tier: str, date: str, top_n: int = 10) -> dict:
    """Top-N highest-risk drainage units for one tier on one date, with
    location, score, ensemble uncertainty, and each unit's top SHAP drivers.
    """
    preds, shap_df = _load_tier(tier)
    score_col = f"{tier}_score"
    unc_col = f"{tier}_uncertainty_std"

    day = preds[pd.to_datetime(preds["date"]).dt.strftime("%Y-%m-%d") == date]
    if day.empty:
        return {"tier": tier, "date": date, "error": "no predictions for this date", "units": []}

    day = day.sort_values(score_col, ascending=False).head(top_n)
    units_meta = _load_units().set_index("unit_id")

    rows = []
    for idx, row in day.iterrows():
        meta = units_meta.loc[row["unit_id"]] if row["unit_id"] in units_meta.index else None
        rows.append({
            "unit_id": row["unit_id"],
            "lon": None if meta is None else round(float(meta["lon"]), 5),
            "lat": None if meta is None else round(float(meta["lat"]), 5),
            "land_cover": None if meta is None else meta["lc_name"],
            "score": round(float(row[score_col]), 4),
            "uncertainty_std": round(float(row[unc_col]), 4),
            "actually_flooded": bool(row["flooded"]),
            "top_drivers": top_drivers_for_row(shap_df.loc[idx], n=3),
        })

    return {
        "tier": tier,
        "date": date,
        "base_rate": round(float(preds["flooded"].mean()), 5),
        "units": rows,
    }


def get_combined_briefing(date: str, top_n: int = 5) -> dict:
    """Both tiers side by side for the same date, for the agent to reason
    over when deciding what to tell a person about today's risk.
    """
    return {
        "date": date,
        "watch": get_risk_summary("watch", date, top_n=top_n),
        "warning": get_risk_summary("warning", date, top_n=top_n),
    }
