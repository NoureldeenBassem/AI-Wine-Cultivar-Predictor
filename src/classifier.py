"""
╔══════════════════════════════════════════════════════════════════╗
║         DATA CLASSIFICATION USING AI — DECODE LABS              ║
║         Project 2 | AI Internship Program                        ║
╚══════════════════════════════════════════════════════════════════╝
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import time
import os

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, roc_auc_score
)
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────
# TERMINAL STYLING
# ─────────────────────────────────────────────

RESET   = "\033[0m"
BOLD    = "\033[1m"
CYAN    = "\033[96m"
GREEN   = "\033[92m"
YELLOW  = "\033[93m"
MAGENTA = "\033[95m"
RED     = "\033[91m"
BLUE    = "\033[94m"
DIM     = "\033[2m"

def section(title):
    width = 64
    print(f"\n{CYAN}{'─' * width}{RESET}")
    print(f"{BOLD}{CYAN}  ▸ {title}{RESET}")
    print(f"{CYAN}{'─' * width}{RESET}")

def log(label, value, color=GREEN):
    print(f"  {DIM}{label:<30}{RESET} {color}{BOLD}{value}{RESET}")

def banner():
    print(f"""
{CYAN}╔══════════════════════════════════════════════════════════════════╗
║      DATA CLASSIFICATION USING AI  ·  DECODE LABS              ║
║      Project 2  ·  AI Internship Program  ·  2025               ║
╚══════════════════════════════════════════════════════════════════╝{RESET}""")


# ─────────────────────────────────────────────
# 1. DATA LOADING
# ─────────────────────────────────────────────

def load_data():
    section("LOADING DATASET")
    raw = load_wine(as_frame=True)
    df  = raw.frame.copy()
    df["target_name"] = df["target"].map(dict(enumerate(raw.target_names)))

    log("Dataset",       "UCI Wine Recognition")
    log("Samples",       f"{df.shape[0]}")
    log("Features",      f"{df.shape[1] - 2}")
    log("Target Classes",", ".join(raw.target_names))
    log("Missing Values", str(df.isnull().sum().sum()))

    return df, raw.target_names


# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df):
    section("PREPROCESSING")

    X = df.drop(columns=["target", "target_name"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    log("Train Set Size", f"{X_train.shape[0]} samples")
    log("Test Set Size",  f"{X_test.shape[0]} samples")
    log("Scaling",        "StandardScaler (zero-mean, unit-variance)")
    log("Split Strategy", "Stratified 80 / 20")

    return X_train, X_test, y_train, y_test, list(X.columns)


# ─────────────────────────────────────────────
# 3. MODEL TRAINING
# ─────────────────────────────────────────────

MODELS = {
    "Random Forest":         RandomForestClassifier(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1),
    "Gradient Boosting":     GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=42),
    "Support Vector Machine":SVC(kernel="rbf", C=1.5, probability=True, random_state=42),
    "Logistic Regression":   LogisticRegression(max_iter=1000, C=1.0, random_state=42),
}

def train_models(X_train, X_test, y_train, y_test):
    section("MODEL TRAINING & EVALUATION")
    scaler  = StandardScaler()
    results = {}

    for name, model in MODELS.items():
        pipe = Pipeline([("scaler", scaler), ("clf", model)])

        t0 = time.time()
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0

        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)

        cv   = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cvs  = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")
        auc  = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")
        acc  = accuracy_score(y_test, y_pred)

        results[name] = {
            "pipeline": pipe,
            "y_pred":   y_pred,
            "y_prob":   y_prob,
            "accuracy": acc,
            "cv_mean":  cvs.mean(),
            "cv_std":   cvs.std(),
            "auc":      auc,
            "time":     elapsed,
        }

        bar   = "█" * int(acc * 20)
        color = GREEN if acc >= 0.95 else YELLOW if acc >= 0.90 else RED
        print(f"\n  {BOLD}{MAGENTA}{name}{RESET}")
        print(f"  {'Accuracy':<22} {color}{acc:.4f}  {bar}{RESET}")
        print(f"  {'CV Score (5-fold)':<22} {cvs.mean():.4f} ± {cvs.std():.4f}")
        print(f"  {'ROC-AUC (macro)':<22} {auc:.4f}")
        print(f"  {'Training Time':<22} {elapsed:.3f}s")

    return results


# ─────────────────────────────────────────────
# 4. BEST MODEL DEEP-DIVE
# ─────────────────────────────────────────────

def best_model_report(results, y_test, target_names):
    best_name = max(results, key=lambda k: results[k]["accuracy"])
    best      = results[best_name]

    section(f"BEST MODEL → {best_name}")
    log("Test Accuracy",  f"{best['accuracy'] * 100:.2f}%")
    log("CV Score",       f"{best['cv_mean'] * 100:.2f}% ± {best['cv_std'] * 100:.2f}%")
    log("ROC-AUC",        f"{best['auc']:.4f}")

    print(f"\n{BOLD}  Classification Report:{RESET}")
    report = classification_report(
        y_test, best["y_pred"],
        target_names=[f"Class_{n}" for n in target_names],
        digits=4
    )
    for line in report.splitlines():
        print(f"  {line}")

    return best_name, best


# ─────────────────────────────────────────────
# 5. VISUALIZATIONS
# ─────────────────────────────────────────────

def visualize(df, results, best_name, best, y_test, feature_names, target_names, out_dir):
    section("GENERATING VISUALIZATIONS")

    plt.rcParams.update({
        "figure.facecolor": "#0d1117",
        "axes.facecolor":   "#161b22",
        "axes.edgecolor":   "#30363d",
        "axes.labelcolor":  "#c9d1d9",
        "xtick.color":      "#8b949e",
        "ytick.color":      "#8b949e",
        "text.color":       "#c9d1d9",
        "grid.color":       "#21262d",
        "grid.linestyle":   "--",
        "font.family":      "monospace",
    })

    accent  = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff"]
    palette = {name: accent[i % len(accent)] for i, name in enumerate(target_names)}

    # ── Fig 1: Dashboard ─────────────────────────────────────────
    fig = plt.figure(figsize=(18, 13), facecolor="#0d1117")
    fig.suptitle("Data Classification · Decode Labs — Project 2",
                 fontsize=15, color="#c9d1d9", fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.38)

    # (A) Model Comparison Bar
    ax1 = fig.add_subplot(gs[0, :2])
    names = list(results.keys())
    accs  = [results[n]["accuracy"] for n in names]
    bars  = ax1.barh(names, accs, color=accent[:len(names)], height=0.5, edgecolor="none")
    ax1.set_xlim(0.85, 1.0)
    ax1.axvline(max(accs), color="#f78166", linestyle="--", linewidth=1, alpha=0.6)
    for bar, acc in zip(bars, accs):
        ax1.text(acc + 0.001, bar.get_y() + bar.get_height() / 2,
                 f"{acc:.4f}", va="center", fontsize=9, color="#c9d1d9")
    ax1.set_title("Model Accuracy Comparison", color="#58a6ff", fontweight="bold")
    ax1.set_xlabel("Test Accuracy")

    # (B) Confusion Matrix
    ax2 = fig.add_subplot(gs[0, 2])
    cm   = confusion_matrix(y_test, best["y_pred"])
    cmap = sns.color_palette("Blues", as_cmap=True)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax2,
                xticklabels=target_names, yticklabels=target_names,
                linewidths=0.5, linecolor="#0d1117", cbar=False)
    ax2.set_title(f"Confusion Matrix\n{best_name}", color="#58a6ff", fontweight="bold")
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")

    # (C) Feature Importance (Random Forest)
    ax3 = fig.add_subplot(gs[1, :2])
    rf  = results["Random Forest"]["pipeline"].named_steps["clf"]
    imp = pd.Series(rf.feature_importances_, index=feature_names).sort_values(ascending=True)
    colors_imp = [accent[0] if v >= imp.quantile(0.75) else accent[3] for v in imp]
    ax3.barh(imp.index, imp.values, color=colors_imp, height=0.6, edgecolor="none")
    ax3.set_title("Feature Importances (Random Forest)", color="#58a6ff", fontweight="bold")
    ax3.set_xlabel("Importance Score")

    # (D) CV Score Comparison
    ax4 = fig.add_subplot(gs[1, 2])
    cv_means = [results[n]["cv_mean"] for n in names]
    cv_stds  = [results[n]["cv_std"]  for n in names]
    ax4.barh(names, cv_means, xerr=cv_stds, color=accent[:len(names)],
             height=0.5, edgecolor="none", capsize=4, error_kw={"ecolor": "#8b949e"})
    ax4.set_xlim(0.85, 1.0)
    ax4.set_title("Cross-Validation Scores\n(5-Fold ± Std Dev)", color="#58a6ff", fontweight="bold")
    ax4.set_xlabel("CV Accuracy")

    path1 = os.path.join(out_dir, "dashboard.png")
    plt.savefig(path1, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    # ── Fig 2: EDA ───────────────────────────────────────────────
    fig2, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0d1117")
    fig2.suptitle("Exploratory Data Analysis — Wine Dataset",
                  fontsize=13, color="#c9d1d9", fontweight="bold")

    top2 = imp.sort_values(ascending=False).head(2).index.tolist()
    for i, (f1, f2) in enumerate([(top2[0], top2[1])]):
        for j, cls in enumerate(df["target_name"].unique()):
            sub = df[df["target_name"] == cls]
            axes[0].scatter(sub[f1], sub[f2], label=cls,
                            color=accent[j], alpha=0.75, s=50, edgecolors="none")
    axes[0].set_xlabel(f1); axes[0].set_ylabel(f2)
    axes[0].set_title("Top-2 Feature Scatter by Class", color="#58a6ff", fontweight="bold")
    axes[0].legend(fontsize=8)

    top5 = imp.sort_values(ascending=False).head(5).index.tolist()
    for j, cls in enumerate(df["target_name"].unique()):
        sub = df[df["target_name"] == cls]
        axes[1].plot(top5, sub[top5].mean().values, marker="o",
                     label=cls, color=accent[j], linewidth=2)
    axes[1].set_title("Mean Feature Profile (Top 5) by Class", color="#58a6ff", fontweight="bold")
    axes[1].set_xlabel("Feature"); axes[1].set_ylabel("Mean Value (Raw)")
    axes[1].legend(fontsize=8)

    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#8b949e")
        ax.spines[:].set_color("#30363d")

    path2 = os.path.join(out_dir, "eda.png")
    plt.savefig(path2, dpi=150, bbox_inches="tight", facecolor="#0d1117")
    plt.close()

    log("Dashboard saved", path1)
    log("EDA plot saved",  path2)


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    banner()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out_dir, exist_ok=True)

    df, target_names          = load_data()
    X_tr, X_te, y_tr, y_te, feats = preprocess(df)
    results                   = train_models(X_tr, X_te, y_tr, y_te)
    best_name, best           = best_model_report(results, y_te, target_names)
    visualize(df, results, best_name, best, y_te, feats, target_names, out_dir)

    section("SUMMARY")
    for name, r in sorted(results.items(), key=lambda x: -x[1]["accuracy"]):
        medal = "🥇" if name == best_name else "  "
        print(f"  {medal} {name:<30} Acc: {r['accuracy']:.4f}  AUC: {r['auc']:.4f}")

    print(f"\n{GREEN}{BOLD}  ✔  Pipeline complete. Outputs saved to /outputs/{RESET}\n")


if __name__ == "__main__":
    main()
