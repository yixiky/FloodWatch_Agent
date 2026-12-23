"""Generate inspection figures + a text notes file for a trained tier
(Flood Watch or Flood Warning): ROC curve, PR curve, SHAP summary bar plot,
and a NOTES.txt with metrics, top drivers, class balance, and caveats.

Run: python run.py evaluate watch
     python run.py evaluate warning
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (PrecisionRecallDisplay, RocCurveDisplay,
                              average_precision_score, roc_auc_score)

from floodwatch import config

MODEL_ROOT = config.MODEL_DIR


def main(tier: str):
    assert tier in ("watch", "warning")
    score_col = f"{tier}_score"
    out_dir = MODEL_ROOT / tier
    figs_dir = out_dir / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)

    preds = pd.read_parquet(out_dir / "test_predictions.parquet")
    shap_df = pd.read_parquet(out_dir / "shap_values_test.parquet")
    y_true = preds["flooded"].values
    y_score = preds[score_col].values

    roc_auc = roc_auc_score(y_true, y_score)
    pr_auc = average_precision_score(y_true, y_score)

    # --- ROC curve ---
    fig, ax = plt.subplots(figsize=(5, 5))
    RocCurveDisplay.from_predictions(y_true, y_score, ax=ax, name=f"{tier} ensemble")
    ax.set_title(f"Flood {tier.capitalize()} - ROC curve (test: Aug 25-31)")
    fig.tight_layout()
    fig.savefig(figs_dir / "roc_curve.png", dpi=130)
    plt.close(fig)

    # --- PR curve ---
    fig, ax = plt.subplots(figsize=(5, 5))
    PrecisionRecallDisplay.from_predictions(y_true, y_score, ax=ax, name=f"{tier} ensemble")
    base_rate = y_true.mean()
    ax.axhline(base_rate, color="gray", linestyle="--", label=f"random baseline ({base_rate:.4f})")
    ax.legend()
    ax.set_title(f"Flood {tier.capitalize()} - Precision-Recall curve (test: Aug 25-31)")
    fig.tight_layout()
    fig.savefig(figs_dir / "pr_curve.png", dpi=130)
    plt.close(fig)

    # --- SHAP summary (mean |SHAP| per feature, full set, no truncation) ---
    mean_abs_shap = shap_df.abs().mean().sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(7, max(4, 0.3 * len(mean_abs_shap))))
    ax.barh(mean_abs_shap.index, mean_abs_shap.values, color="#1b7a6f")
    ax.set_xlabel("mean |SHAP value|")
    ax.set_title(f"Flood {tier.capitalize()} - SHAP driver importance (all {len(mean_abs_shap)} features)")
    fig.tight_layout()
    fig.savefig(figs_dir / "shap_summary.png", dpi=130)
    plt.close(fig)

    # --- SHAP beeswarm-style scatter (per-feature value spread), top 15 for readability ---
    top15 = mean_abs_shap.sort_values(ascending=False).head(15).index.tolist()
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, feat in enumerate(reversed(top15)):
        vals = shap_df[feat].values
        ax.scatter(vals, [i] * len(vals), s=3, alpha=0.15, color="#c45a4a" if vals.mean() >= 0 else "#3f8f6e")
    ax.set_yticks(range(len(top15)))
    ax.set_yticklabels(list(reversed(top15)))
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on flood-risk prediction)")
    ax.set_title(f"Flood {tier.capitalize()} - SHAP value spread (top 15 of {len(mean_abs_shap)} features)")
    fig.tight_layout()
    fig.savefig(figs_dir / "shap_spread_top15.png", dpi=130)
    plt.close(fig)

    # --- text notes ---
    notes = []
    notes.append(f"Flood {tier.capitalize()} model - inspection notes")
    notes.append("=" * 50)
    notes.append(f"Test window: 2022-08-25 to 2022-08-31 (chronological holdout)")
    notes.append(f"Test rows: {len(preds)}   positives: {int(y_true.sum())}   base rate: {base_rate:.4%}")
    notes.append(f"ROC-AUC: {roc_auc:.4f}")
    notes.append(f"PR-AUC:  {pr_auc:.4f}  ({pr_auc / base_rate:.1f}x random baseline)")
    notes.append(f"Uncertainty: cross-model std, mean={preds[f'{tier}_uncertainty_std'].mean():.4f}, "
                 f"max={preds[f'{tier}_uncertainty_std'].max():.4f}")
    notes.append("")
    notes.append(f"Top drivers by mean |SHAP| (all {len(mean_abs_shap)} features, full list):")
    for feat, val in mean_abs_shap.sort_values(ascending=False).items():
        notes.append(f"  {feat:30s} {val:.5f}")
    notes.append("")
    notes.append("Caveats:")
    notes.append("- Single month (Aug 2022) of data; most positive labels cluster around the Aug 8 event.")
    notes.append("- Train/test base rates differ substantially (train has the Aug 8 event, test does not),")
    notes.append("  so PR-AUC here is a conservative, harder estimate than a random split would give.")
    notes.append("- Uncertainty is ensemble cross-model spread (4 algorithms), not a calibrated interval.")

    (figs_dir.parent / "NOTES.txt").write_text("\n".join(notes))
    print(f"[{tier}] saved figs to {figs_dir} and NOTES.txt to {figs_dir.parent}", flush=True)
    print(f"[{tier}] ROC-AUC={roc_auc:.4f}  PR-AUC={pr_auc:.4f}  ({pr_auc/base_rate:.1f}x baseline)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
