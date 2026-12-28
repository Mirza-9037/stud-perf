"""Evaluation with explicit class meaning and training-only model selection."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             f1_score, log_loss, precision_score, recall_score, roc_auc_score)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.config import EARLY_FEATURES, FEATURES, PASS_MARK, SEED
from src.modeling import make_model, pass_probability
from src.uncertainty import performance_intervals


def calculate_metrics(y, probability) -> dict:
    pred = np.asarray(probability) >= .5
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "pass_precision": float(precision_score(y, pred, zero_division=0)),
        "pass_recall": float(recall_score(y, pred, zero_division=0)),
        "fail_recall": float(recall_score(1 - np.asarray(y), ~pred, zero_division=0)),
        "pass_f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "pass_average_precision": float(average_precision_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
    }


def split_indices(y):
    return train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=SEED)


def compare_baselines(frame, y, train, test, selected_calibrated: bool) -> pd.DataFrame:
    """Reference models on the same split. They never change which model the app uses."""
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    X_train, y_train = frame.iloc[train], y.iloc[train]

    def fitted(build, features):
        def predict(X_fit, y_fit, X_new):
            return pass_probability(build().fit(X_fit[features], y_fit), X_new[features])
        return predict

    def logistic():
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                             LogisticRegression(random_state=SEED))

    candidates = [
        ("Selected Naive Bayes", FEATURES,
         fitted(lambda: make_model(selected_calibrated), FEATURES)),
        ("Logistic regression", FEATURES, fitted(logistic, FEATURES)),
        ("Rule: pass if G2 >= 10", ["G2"],
         lambda X_fit, y_fit, X_new: (X_new["G2"] >= PASS_MARK).to_numpy(dtype=float)),
        ("Early warning Naive Bayes", EARLY_FEATURES,
         fitted(lambda: make_model(False, EARLY_FEATURES), EARLY_FEATURES)),
        ("Early warning logistic regression", EARLY_FEATURES, fitted(logistic, EARLY_FEATURES)),
        ("Training pass rate only", [],
         lambda X_fit, y_fit, X_new: np.full(len(X_new), y_fit.mean())),
    ]
    rows = []
    for name, features, predict in candidates:
        folds = [calculate_metrics(y_train.iloc[valid], predict(
            X_train.iloc[fit], y_train.iloc[fit], X_train.iloc[valid]))
            for fit, valid in cv.split(X_train, y_train)]
        result = calculate_metrics(y.iloc[test], predict(X_train, y_train, frame.iloc[test]))
        is_rule = name.startswith("Rule")  # a yes/no rule has no probability to score
        rows.append({
            "model": name, "inputs": ", ".join(features) or "none",
            "cv_accuracy": np.mean([f["accuracy"] for f in folds]),
            "cv_fail_recall": np.mean([f["fail_recall"] for f in folds]),
            "test_accuracy": result["accuracy"], "test_pass_recall": result["pass_recall"],
            "test_fail_recall": result["fail_recall"],
            "test_roc_auc": np.nan if is_rule else result["roc_auc"],
            "test_brier": np.nan if is_rule else result["brier_score"],
        })
    return pd.DataFrame(rows)


def run_experiment(frame: pd.DataFrame, y: pd.Series) -> dict:
    """Select raw/calibrated Bayes by CV Brier; test is evaluated afterwards."""
    train, test = split_indices(y)
    X_train, y_train = frame.iloc[train], y.iloc[train]
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    candidates = {"Naive Bayes": False, "Calibrated Naive Bayes": True}
    for name, calibrated in candidates.items():
        for fold, (fit, valid) in enumerate(cv.split(X_train, y_train), 1):
            model = make_model(calibrated).fit(X_train.iloc[fit], y_train.iloc[fit])
            rows.append({"model": name, "fold": fold, **calculate_metrics(
                y_train.iloc[valid], pass_probability(model, X_train.iloc[valid]))})
    folds = pd.DataFrame(rows)
    comparison = folds.groupby("model").agg(
        cv_brier_mean=("brier_score", "mean"), cv_brier_std=("brier_score", "std"),
        cv_log_loss=("log_loss", "mean"), cv_roc_auc=("roc_auc", "mean"),
        cv_fail_recall=("fail_recall", "mean"), cv_accuracy=("accuracy", "mean"),
    ).sort_values(["cv_brier_mean", "cv_log_loss"]).reset_index()
    selected_name = comparison.iloc[0]["model"]
    raw = make_model().fit(X_train, y_train)
    model = (make_model(True).fit(X_train, y_train)
             if candidates[selected_name] else raw)
    probability = pass_probability(model, frame.iloc[test])
    raw_probability = pass_probability(raw, frame.iloc[test])
    baseline = np.full(len(test), y_train.mean())
    test_metrics = pd.DataFrame([
        {"model": "Selected Bayes model", **calculate_metrics(y.iloc[test], probability)},
        {"model": "Raw Bayes reference", **calculate_metrics(y.iloc[test], raw_probability)},
        {"model": "Training-prior baseline", **calculate_metrics(y.iloc[test], baseline)},
    ])
    return {"baselines": compare_baselines(frame, y, train, test, candidates[selected_name]),
            "model": model, "raw_model": raw, "model_name": selected_name,
            "train_indices": train, "test_indices": test, "fold_metrics": folds,
            "comparison": comparison, "test_metrics": test_metrics,
            "test_y": y.iloc[test].to_numpy(), "test_probability": probability,
            "intervals": performance_intervals(y.iloc[test], probability, raw_probability),
            "raw_test_probability": raw_probability}
