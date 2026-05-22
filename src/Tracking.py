"""
MLflow Experiment Tracking — Decode Labs Project 2
Logs every model's metrics, parameters, and artifacts to a local MLflow run.
"""

import warnings
warnings.filterwarnings("ignore")

import os, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

RESET  = "\033[0m"; BOLD = "\033[1m"; CYAN = "\033[96m"
GREEN  = "\033[92m"; DIM  = "\033[2m"; MAGENTA = "\033[95m"

def section(title):
    print(f"\n{CYAN}{'─'*64}{RESET}")
    print(f"{BOLD}{CYAN}  ▸ {title}{RESET}")
    print(f"{CYAN}{'─'*64}{RESET}")

def log(label, value):
    print(f"  {DIM}{label:<30}{RESET} {GREEN}{BOLD}{value}{RESET}")


def setup_experiment(experiment_name: str = "DecodeLabsProject2", tracking_uri: str = None):
    """Configure MLflow tracking URI and experiment."""
    if tracking_uri is None:
        base = os.path.join(os.path.dirname(__file__), "..", "mlruns")
        # Force the absolute path to use forward slashes and the correct Windows file URI format
        tracking_uri = "file:///" + os.path.abspath(base).replace("\\", "/")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    log("MLflow tracking URI", tracking_uri)
    log("Experiment",          experiment_name)
    return tracking_uri


def log_model_run(
    model_name:   str,
    pipeline,
    params:       dict,
    X_train:      pd.DataFrame,
    X_test:       pd.DataFrame,
    y_train,
    y_test,
    cv_mean:      float,
    cv_std:       float,
    out_dir:      str,
):
    """
    Open one MLflow run per model and log:
      - params  : all hyperparameters
      - metrics : accuracy, f1, roc_auc, cv_mean, cv_std, train_time
      - model   : serialised sklearn pipeline
      - tags    : project / intern metadata
    """
    with mlflow.start_run(run_name=model_name):

        # Tags
        mlflow.set_tags({
            "project":      "DecodeLabsProject2",
            "dataset":      "UCI Wine Recognition",
            "intern":       "AI Intern",
            "model_family": model_name,
        })

        # Parameters
        mlflow.log_params(params)

        # Fit & time
        t0 = time.time()
        pipeline.fit(X_train, y_train)
        train_time = time.time() - t0

        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)

        acc   = accuracy_score(y_test, y_pred)
        f1    = f1_score(y_test, y_pred, average="macro")
        auc   = roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")

        # Metrics
        mlflow.log_metrics({
            "test_accuracy": round(acc,   4),
            "f1_macro":      round(f1,    4),
            "roc_auc_macro": round(auc,   4),
            "cv_mean":       round(cv_mean, 4),
            "cv_std":        round(cv_std,  4),
            "train_time_s":  round(train_time, 4),
        })

        # Log sklearn model
        mlflow.sklearn.log_model(pipeline, artifact_path="model")

        run_id = mlflow.active_run().info.run_id

    return {"run_id": run_id, "accuracy": acc, "f1": f1, "auc": auc, "time": train_time}


def log_all_models(results: dict, X_train, X_test, y_train, y_test,
                   out_dir: str, experiment_name: str = "DecodeLabsProject2"):
    """
    Loop over all trained models, log each one, and print a summary table.
    `results` is the dict returned by classifier.train_models().
    """
    section("MLFLOW EXPERIMENT TRACKING")
    setup_experiment(experiment_name)

    PARAM_MAP = {
        "Random Forest":          {"n_estimators": 200, "max_depth": "None", "random_state": 42},
        "Gradient Boosting":      {"n_estimators": 150, "learning_rate": 0.1, "random_state": 42},
        "Support Vector Machine": {"kernel": "rbf", "C": 1.5, "probability": True},
        "Logistic Regression":    {"max_iter": 1000, "C": 1.0, "random_state": 42},
    }

    summary = {}
    for name, r in results.items():
        print(f"  {MAGENTA}{BOLD}Logging:{RESET} {name} ...", end=" ", flush=True)
        params = PARAM_MAP.get(name, {})
        info   = log_model_run(
            model_name = name,
            pipeline   = r["pipeline"],
            params     = params,
            X_train    = X_train,
            X_test     = X_test,
            y_train    = y_train,
            y_test     = y_test,
            cv_mean    = r["cv_mean"],
            cv_std     = r["cv_std"],
            out_dir    = out_dir,
        )
        summary[name] = info
        print(f"{GREEN}✔  run_id={info['run_id'][:8]}...{RESET}")

    # Summary table
    print(f"\n  {'Model':<30} {'Acc':>7} {'F1':>7} {'AUC':>7}  Run ID (short)")
    print(f"  {'─'*30} {'─'*7} {'─'*7} {'─'*7}  {'─'*10}")
    for name, s in sorted(summary.items(), key=lambda x: -x[1]["accuracy"]):
        print(f"  {name:<30} {s['accuracy']:>7.4f} {s['f1']:>7.4f} {s['auc']:>7.4f}  {s['run_id'][:10]}")

    best = max(summary, key=lambda k: summary[k]["accuracy"])
    print(f"\n  {GREEN}{BOLD}Best logged model: {best} (Acc={summary[best]['accuracy']:.4f}){RESET}")
    print(f"  {DIM}View UI: mlflow ui --backend-store-uri ./mlruns{RESET}")

    return summary


if __name__ == "__main__":
    from sklearn.datasets import load_wine
    from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline

    raw = load_wine(as_frame=True)
    X, y = raw.data, raw.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    MODELS = {
        "Random Forest":          RandomForestClassifier(n_estimators=200, random_state=42),
        "Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, random_state=42),
        "Support Vector Machine": SVC(kernel="rbf", C=1.5, probability=True, random_state=42),
        "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    }

    mock_results = {}
    scaler = StandardScaler()
    cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, m in MODELS.items():
        pipe = Pipeline([("scaler", scaler), ("clf", m)])
        cvs  = cross_val_score(pipe, X_tr, y_tr, cv=cv, scoring="accuracy")
        mock_results[name] = {"pipeline": pipe, "cv_mean": cvs.mean(), "cv_std": cvs.std()}

    out = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(out, exist_ok=True)
    log_all_models(mock_results, X_tr, X_te, y_tr, y_te, out)