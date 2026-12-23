"""Train one tier of the two-tier flood-risk model.

- Flood Watch:   observed radar rain (HSP) + static features. Current conditions.
- Flood Warning: 12 h forecast rain (LDAPS) + static features. Forward-looking.

The two tiers never share rainfall inputs, so they act as independent signals.
Chronological split: train up to config.TRAIN_END, test on the rest of August.

Run: python run.py train watch
     python run.py train warning
"""
from __future__ import annotations

import sys

import pandas as pd

from floodwatch import config
from floodwatch.models.ensemble import STATIC_FEATURES, prepare_X, train_and_explain

TIER_FEATURES = {
    "watch": ["rain_mm_day", "wet_n_10min", "rmax1h_mm", "api1_mm", "api3_mm", "api7_mm"] + STATIC_FEATURES,
    "warning": ["fc_rain_12h_mm", "fc_r1h_max_mm", "fc_r3h_max_mm", "fc_r6h_max_mm"] + STATIC_FEATURES,
}


def main(tier: str):
    assert tier in TIER_FEATURES, f"tier must be one of {list(TIER_FEATURES)}"
    label = tier.upper()
    out_dir = config.MODEL_DIR / tier

    df = pd.read_parquet(config.FEATURE_TABLE)
    X = prepare_X(df, TIER_FEATURES[tier])
    y = df["flooded"].astype(int)
    is_train = df["date"] <= config.TRAIN_END

    X_train, y_train = X[is_train], y[is_train]
    X_test, y_test = X[~is_train], y[~is_train]
    print(f"{label} train: {len(X_train)} rows, {y_train.sum()} positive", flush=True)
    print(f"{label} test:  {len(X_test)} rows, {y_test.sum()} positive", flush=True)

    models, test_probs, ensemble_mean, ensemble_std, shap_df = train_and_explain(
        X_train, y_train, X_test, y_test, out_dir, label
    )

    predictions = df.loc[~is_train, ["unit_id", "date", "flooded", "max_depth_m"]].copy()
    predictions[f"{tier}_score"] = ensemble_mean
    predictions[f"{tier}_uncertainty_std"] = ensemble_std
    for name in test_probs:
        predictions[f"prob_{name}"] = test_probs[name]
    predictions.to_parquet(out_dir / "test_predictions.parquet")
    print(f"\nSaved Flood {tier.capitalize()} model + predictions + full SHAP matrix "
          f"({shap_df.shape[1]} features, {shap_df.shape[0]} rows) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
