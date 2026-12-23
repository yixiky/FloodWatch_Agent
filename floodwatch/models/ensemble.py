"""4-model ensemble (Random Forest, XGBoost, LightGBM, CatBoost) + SHAP.

Shared by both tiers, so Flood Watch and Flood Warning are trained identically
except for the feature columns that feed them.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

STATIC_FEATURES = ["impervious", "area_m2", "perimeter_m", "compactness", "dem_valid_frac"]


def prepare_X(df: pd.DataFrame, numeric_features: list[str]) -> pd.DataFrame:
    lc_dummies = pd.get_dummies(df["lc_group"], prefix="lc")
    return pd.concat([df[numeric_features], lc_dummies], axis=1)


def train_and_explain(X_train, y_train, X_test, y_test, out_dir: Path, tier_name: str):
    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    models = {
        "random_forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced", n_jobs=-1, random_state=0,
        ),
        "xgboost": xgb.XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            scale_pos_weight=pos_weight, eval_metric="aucpr", random_state=0,
        ),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=400, learning_rate=0.05,
            scale_pos_weight=pos_weight, random_state=0, verbose=-1,
        ),
        "catboost": CatBoostClassifier(
            iterations=400, depth=6, learning_rate=0.05,
            scale_pos_weight=pos_weight, random_state=0, verbose=False,
        ),
    }

    test_probs = {}
    for name, model in models.items():
        print(f"[{tier_name}] training {name}...", flush=True)
        model.fit(X_train, y_train)
        p = model.predict_proba(X_test)[:, 1]
        test_probs[name] = p
        print(f"  [{tier_name}] {name}: ROC-AUC={roc_auc_score(y_test, p):.4f}  "
              f"PR-AUC={average_precision_score(y_test, p):.4f}", flush=True)

    prob_matrix = np.column_stack(list(test_probs.values()))
    ensemble_mean = prob_matrix.mean(axis=1)
    ensemble_std = prob_matrix.std(axis=1)
    print(f"[{tier_name}] ENSEMBLE: ROC-AUC={roc_auc_score(y_test, ensemble_mean):.4f}  "
          f"PR-AUC={average_precision_score(y_test, ensemble_mean):.4f}", flush=True)

    explainer = shap.TreeExplainer(models["xgboost"])
    shap_values = explainer.shap_values(X_test)
    shap_df = pd.DataFrame(shap_values, columns=X_test.columns, index=X_test.index)

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "models.pkl", "wb") as f:
        pickle.dump(models, f)
    shap_df.to_parquet(out_dir / "shap_values_test.parquet")
    X_test.to_parquet(out_dir / "X_test.parquet")

    return models, test_probs, ensemble_mean, ensemble_std, shap_df
