"""
SHAP Explainability Module — Decode Labs Project 2
Generates feature-level explanations for the best classification model.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import os

RESET  = "\033[0m"; BOLD = "\033[1m"; CYAN = "\033[96m"
GREEN  = "\033[92m"; DIM  = "\033[2m"

def section(title):
    print(f"\n{CYAN}{'─'*64}{RESET}")
    print(f"{BOLD}{CYAN}  ▸ {title}{RESET}")
    print(f"{CYAN}{'─'*64}{RESET}")

def log(label, value):
    print(f"  {DIM}{label:<30}{RESET} {GREEN}{BOLD}{value}{RESET}")


def run_shap_analysis(pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame, out_dir: str):
    """
    Compute SHAP values for a fitted Pipeline and save explanation plots.
    Works with tree-based models (TreeExplainer) and falls back to
    KernelExplainer for others.
    """
    section("SHAP EXPLAINABILITY ANALYSIS")

    model      = pipeline.named_steps["clf"]
    scaler     = pipeline.named_steps["scaler"]
    X_tr_sc    = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
    X_te_sc    = pd.DataFrame(scaler.transform(X_test),  columns=X_test.columns)

    # Choose fastest-appropriate explainer
    tree_types = ("RandomForest", "GradientBoosting", "ExtraTree", "DecisionTree", "XGB", "LGBM")
    is_tree    = any(t in type(model).__name__ for t in tree_types)

    log("Model type",   type(model).__name__)
    log("Explainer",    "TreeExplainer" if is_tree else "KernelExplainer (sample=50)")
    log("SHAP version", shap.__version__)

    if is_tree:
        explainer  = shap.TreeExplainer(model)
        shap_vals  = explainer.shap_values(X_tr_sc)          # list[n_classes] or 2-D array
    else:
        bg         = shap.sample(X_tr_sc, 50)
        explainer  = shap.KernelExplainer(model.predict_proba, bg)
        shap_vals  = explainer.shap_values(X_te_sc[:30])

    # Normalise: always work with class-0 slice for summary (multi-class trees give list)
    sv = shap_vals[0] if isinstance(shap_vals, list) else shap_vals

    plt.rcParams.update({
        "figure.facecolor": "#0d1117", "axes.facecolor": "#161b22",
        "axes.edgecolor": "#30363d",   "axes.labelcolor": "#c9d1d9",
        "xtick.color": "#8b949e",      "ytick.color": "#8b949e",
        "text.color": "#c9d1d9",       "font.family": "monospace",
        "grid.color": "#21262d",
    })

    # ── Plot 1: SHAP Summary (beeswarm) ─────────────────────────
    fig, ax = plt.subplots(figsize=(10, 7), facecolor="#0d1117")
    shap.summary_plot(
        sv, X_tr_sc,
        plot_type="dot",
        color_bar=True,
        show=False,
        max_display=13,
    )
    fig = plt.gcf()
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle("SHAP Feature Impact — Beeswarm (Class 0)",
                 color="#c9d1d9", fontweight="bold", fontsize=12, y=1.01)
    p1 = os.path.join(out_dir, "shap_summary.png")
    plt.savefig(p1, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    # ── Plot 2: SHAP Bar (mean |SHAP|) ──────────────────────────
    mean_abs = np.abs(sv).mean(axis=0)
    feat_imp = pd.Series(mean_abs, index=X_train.columns).sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#0d1117")
    colors  = ["#58a6ff" if v >= feat_imp.quantile(0.75) else "#d2a8ff" for v in feat_imp]
    ax.barh(feat_imp.index, feat_imp.values, color=colors, edgecolor="none", height=0.6)
    ax.set_facecolor("#161b22")
    ax.spines[:].set_color("#30363d")
    ax.set_title("Mean |SHAP| — Global Feature Importance",
                 color="#58a6ff", fontweight="bold", pad=12)
    ax.set_xlabel("Mean |SHAP Value|")
    for spine in ax.spines.values():
        spine.set_color("#30363d")
    p2 = os.path.join(out_dir, "shap_bar.png")
    plt.savefig(p2, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    # ── Plot 3: SHAP Waterfall for one test sample ───────────────
    exp = shap.Explanation(
        values         = sv[0],
        base_values    = explainer.expected_value[0] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value,
        data           = X_tr_sc.iloc[0].values,
        feature_names  = list(X_train.columns),
    )
    plt.figure(figsize=(10, 6), facecolor="#0d1117")
    shap.waterfall_plot(exp, show=False, max_display=13)
    fig = plt.gcf()
    fig.patch.set_facecolor("#0d1117")
    fig.suptitle("SHAP Waterfall — Single Prediction Explanation (Sample 0, Class 0)",
                 color="#c9d1d9", fontweight="bold", fontsize=11)
    p3 = os.path.join(out_dir, "shap_waterfall.png")
    plt.savefig(p3, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    log("Beeswarm plot", p1)
    log("Bar plot",      p2)
    log("Waterfall plot",p3)

    # Return top-5 features by mean |SHAP| for display
    top5 = feat_imp.sort_values(ascending=False).head(5)
    print(f"\n  {BOLD}Top 5 features by mean |SHAP| (Class 0):{RESET}")
    for feat, val in top5.items():
        print(f"    {feat:<35} {val:.4f}")

    return shap_vals, feat_imp


if __name__ == "__main__":
    # Stand-alone test
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    raw = load_wine(as_frame=True)
    X   = raw.data
    y   = raw.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipe = Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=42))])
    pipe.fit(X_tr, y_tr)

    out = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out, exist_ok=True)
    run_shap_analysis(pipe, X_tr, X_te, out)