"""Phase 37 — LIME Local Explainability & SHAP Comparison (strictly post-hoc, zero production edits).

Explains RAW model probability outputs for identical RELIANCE.NS evaluation samples:
1. XGBoost (predict_proba, 3-class SELL=0, HOLD=1, BUY=2)
2. ExtraTrees (predict_proba, 3-class)
3. L2 Logistic Regression (predict_proba via scaled input wrapper, 3-class)
Compares local LIME feature rankings vs SHAP (Phase 36), measures perturbation range
validity (in-bounds [-1, 1] fraction), and stability across 5 random seeds.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from scipy.stats import spearmanr
import shap
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from experiments.phase34_refinement.run_phase34_refinement import _prepare_frame, _purged_3way_split
from experiments.phase36_shap.run_phase36_shap import normalize_shap_multiclass
from src.backtesting.costs import estimate_round_trip_cost_pct
from src.features.feature_pipeline import FACTOR_COLUMNS

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "phase37_lime"
PLOT_DIR = OUT_DIR / "plots"
SEED = 42
CLASS_NAMES = ["SELL", "HOLD", "BUY"]


def lime_weights_by_feature(exp: Any, class_idx: int, n_features: int) -> np.ndarray:
    """Extract ordered LIME feature weights aligned to FACTOR_COLUMNS."""
    vec = np.zeros(n_features, dtype=float)
    for feat_idx, weight in exp.as_map()[class_idx]:
        vec[int(feat_idx)] = float(weight)
    return vec


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#0F172B")
    ax.tick_params(colors="#CBD5E1", labelsize=8.5)
    for sp in ax.spines.values():
        sp.set_color("#334155")
    ax.grid(color="#1E293B", linewidth=0.6, alpha=0.8)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams["figure.facecolor"] = "#070D1B"
    plt.rcParams["text.color"] = "#E6EDF7"
    plt.rcParams["axes.labelcolor"] = "#CBD5E1"
    plt.rcParams["axes.titlecolor"] = "#F8FAFC"

    rt_cost = float(estimate_round_trip_cost_pct())
    df = _prepare_frame(ROOT / "data" / "processed" / "features.csv", rt_cost)
    sub = df[df["warmup_complete"].astype(bool) & df["dir_cls_5"].notna()].dropna(subset=FACTOR_COLUMNS)
    tr, cal, ev = _purged_3way_split(sub, "mat_date_5")
    tr_full = pd.concat([tr, cal])

    Xtr = tr_full[FACTOR_COLUMNS].values
    ytr = tr_full["dir_cls_5"].astype(int).values
    Xev = ev[FACTOR_COLUMNS].values
    n_f = len(FACTOR_COLUMNS)

    xgb_clf = xgb.XGBClassifier(
        n_estimators=80, max_depth=3, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, reg_alpha=0.5, reg_lambda=1.5, random_state=SEED,
        eval_metric="mlogloss", verbosity=0,
    ).fit(Xtr, ytr)
    et_clf = ExtraTreesClassifier(
        n_estimators=150, max_depth=5, min_samples_leaf=10, random_state=SEED, n_jobs=1,
    ).fit(Xtr, ytr)
    lr_pipe = Pipeline([
        ("sc", StandardScaler()),
        ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=SEED)),
    ]).fit(Xtr, ytr)

    models = {
        "XGBoost": xgb_clf,
        "ExtraTrees": et_clf,
        "LogReg": lr_pipe,
    }

    # Pick representative sample per predicted class (using XGBoost predictions), fallback to last/first/mid
    xgb_pred = np.argmax(xgb_clf.predict_proba(Xev), axis=1)
    rep_indices: dict[str, int] = {}
    for ci, cname in enumerate(CLASS_NAMES):
        matches = np.where(xgb_pred == ci)[0]
        rep_indices[cname] = int(matches[-1]) if len(matches) else len(Xev) - 1

    # Perturbation range validity check (do Gaussian samples stay inside [-1, 1]?)
    rng = np.random.default_rng(SEED)
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    perturbed = rng.normal(loc=mu, scale=sd, size=(1000, n_f))
    in_bounds_frac = float(np.mean((perturbed >= -1.0) & (perturbed <= 1.0)))

    # SHAP references on representative samples (XGB raw margin, ET raw prob, LR log-odds)
    xgb_sh = normalize_shap_multiclass(shap.TreeExplainer(xgb_clf).shap_values(Xev), len(Xev), n_f, 3)
    et_sh = normalize_shap_multiclass(shap.TreeExplainer(et_clf).shap_values(Xev), len(Xev), n_f, 3)
    lr_xs_tr = lr_pipe.named_steps["sc"].transform(Xtr)
    lr_xs_ev = lr_pipe.named_steps["sc"].transform(Xev)
    lr_sh = normalize_shap_multiclass(shap.LinearExplainer(lr_pipe.named_steps["clf"], lr_xs_tr).shap_values(lr_xs_ev), len(Xev), n_f, 3)
    shap_map = {"XGBoost": xgb_sh, "ExtraTrees": et_sh, "LogReg": lr_sh}

    # LIME explanations, SHAP comparison, and 5-seed stability
    seeds = [11, 22, 33, 44, 55]
    local_results: dict[str, Any] = {}
    agreement_summary: dict[str, float] = {}
    stability_summary: dict[str, float] = {}

    for mname, model in models.items():
        local_results[mname] = {}
        rhos_shap: list[float] = []
        rhos_stab: list[float] = []
        for ci, cname in enumerate(CLASS_NAMES):
            idx = rep_indices[cname]
            x_row = Xev[idx]
            dt_str = ev.index[idx].strftime("%Y-%m-%d")

            seed_vecs: list[np.ndarray] = []
            for sd_val in seeds:
                lime_exp = LimeTabularExplainer(
                    training_data=Xtr,
                    feature_names=FACTOR_COLUMNS,
                    class_names=CLASS_NAMES,
                    mode="classification",
                    discretize_continuous=True,
                    random_state=sd_val,
                )
                ex = lime_exp.explain_instance(
                    x_row, model.predict_proba, num_features=n_f, num_samples=800, labels=(ci,)
                )
                seed_vecs.append(lime_weights_by_feature(ex, ci, n_f))

            base_vec = seed_vecs[0]
            # Pairwise Spearman stability across seeds
            pair_rhos = [
                float(spearmanr(seed_vecs[a], seed_vecs[b])[0])
                for a in range(len(seed_vecs))
                for b in range(a + 1, len(seed_vecs))
            ]
            pair_rhos = [r for r in pair_rhos if np.isfinite(r)]
            stab_mean = float(np.mean(pair_rhos)) if pair_rhos else 0.0
            rhos_stab.append(stab_mean)

            sh_vec = shap_map[mname][idx, :, ci]
            sr = float(spearmanr(base_vec, sh_vec)[0])
            sr = sr if np.isfinite(sr) else 0.0
            rhos_shap.append(sr)

            local_results[mname][cname] = {
                "date": dt_str,
                "output_scale": "raw_probability (LIME) vs " + (
                    "raw_margin (SHAP)" if mname == "XGBoost" else ("raw_probability (SHAP)" if mname == "ExtraTrees" else "std_log_odds (SHAP)")
                ),
                "lime_weights": {f: round(float(v), 5) for f, v in zip(FACTOR_COLUMNS, base_vec)},
                "shap_values": {f: round(float(v), 5) for f, v in zip(FACTOR_COLUMNS, sh_vec)},
                "rank_agreement_spearman": round(sr, 4),
                "seed_stability_spearman": round(stab_mean, 4),
            }

        agreement_summary[mname] = round(float(np.mean(rhos_shap)), 4)
        stability_summary[mname] = round(float(np.mean(rhos_stab)), 4)

    # Plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))
    _style_ax(ax1); _style_ax(ax2)
    mnames = list(models.keys())
    ax1.bar(mnames, [agreement_summary[m] for m in mnames], color="#3B82F6")
    ax1.axhline(0, color="#94A3B8", linestyle="--")
    ax1.set_ylim(-1, 1)
    ax1.set_title("LIME vs SHAP Local Rank Agreement (Mean ρ)", fontsize=10, fontweight="bold")
    ax2.bar(mnames, [stability_summary[m] for m in mnames], color="#10B981")
    ax2.set_ylim(0, 1.05)
    ax2.set_title("LIME 5-Seed Perturbation Stability (Mean ρ)", fontsize=10, fontweight="bold")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "01_lime_shap_agreement_and_stability.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    # Save representative XGBoost BUY side-by-side normalized bar
    xgb_buy = local_results["XGBoost"]["BUY"]
    lw = np.array([xgb_buy["lime_weights"][f] for f in FACTOR_COLUMNS])
    sw = np.array([xgb_buy["shap_values"][f] for f in FACTOR_COLUMNS])
    lw_n = lw / max(np.max(np.abs(lw)), 1e-9)
    sw_n = sw / max(np.max(np.abs(sw)), 1e-9)
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    _style_ax(ax)
    x = np.arange(n_f); w = 0.35
    ax.bar(x - w / 2, lw_n, width=w, label="LIME (norm prob weight)", color="#8B5CF6")
    ax.bar(x + w / 2, sw_n, width=w, label="SHAP (norm margin value)", color="#3B82F6")
    ax.set_xticks(x, [c.replace("factor_", "") for c in FACTOR_COLUMNS], rotation=15)
    ax.axhline(0, color="#94A3B8", linestyle="--")
    ax.set_title(f"XGBoost BUY Normalized Attribution — {xgb_buy['date']} (LIME vs SHAP)", fontsize=10.5, fontweight="bold")
    ax.legend(facecolor="#0F172B", edgecolor="#334155")
    fig.tight_layout(); fig.savefig(PLOT_DIR / "02_xgb_buy_lime_vs_shap_local.png", dpi=140, facecolor="#070D1B"); plt.close(fig)

    out = {
        "dataset": "RELIANCE.NS (strict maturity-purged split)",
        "perturbation_in_bounds_pct": round(in_bounds_frac * 100.0, 2),
        "agreement_mean_spearman": agreement_summary,
        "stability_5seed_mean_spearman": stability_summary,
        "local_explanations": local_results,
    }
    (OUT_DIR / "phase37_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"in_bounds_pct": out["perturbation_in_bounds_pct"], "agreement": agreement_summary, "stability": stability_summary}, indent=2))


if __name__ == "__main__":
    main()
