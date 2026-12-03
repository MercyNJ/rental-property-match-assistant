"""Model evaluation: hold-out metrics and repeated, property-grouped cross-validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from src.config import CV_FOLDS, CV_REPEATS, RANDOM_STATE
from src.data_pipeline import FEATURE_COLUMNS, get_target

METRIC_NAMES = ["accuracy", "precision", "recall", "f1"]


def compute_metrics(y_true, y_pred) -> dict:
    """Metrics for the positive class (suitable = Yes = 1).

    zero_division=0 means a model that never predicts 'suitable' scores 0 precision
    instead of raising a warning.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        # rows = actual [No, Yes]; columns = predicted [No, Yes]
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }


def evaluate_holdout(models: dict, train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Fit each model on the training properties and score it on the unseen test properties."""
    X_train, y_train = train[FEATURE_COLUMNS], get_target(train)
    X_test, y_test = test[FEATURE_COLUMNS], get_target(test)
    results = {}
    for name, pipeline in models.items():
        fitted = clone(pipeline).fit(X_train, y_train)
        y_pred = fitted.predict(X_test)
        results[name] = compute_metrics(y_test, y_pred)
        results[name]["classification_report"] = classification_report(
            y_test, y_pred, labels=[0, 1], target_names=["Not suitable", "Suitable"],
            zero_division=0,
        )
        results[name]["n_test"] = int(len(y_test))
    return results


def grouped_cv_splits(df: pd.DataFrame, n_splits: int = CV_FOLDS, n_repeats: int = CV_REPEATS,
                      seed: int = RANDOM_STATE):
    """Yield (train_idx, test_idx) for repeated stratified K-fold grouped by property_id.

    Grouping keeps all records of one property on the same side of every split, so
    a model is never tested on a property it saw during training.
    """
    y, groups = get_target(df), df["property_id"]
    for repeat in range(n_repeats):
        # A different seed per repeat gives each repetition a different shuffle.
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        yield from splitter.split(df, y, groups)


def cross_validate_models(
    models: dict,
    df: pd.DataFrame,
    n_splits: int = CV_FOLDS,
    n_repeats: int = CV_REPEATS,
    seed: int = RANDOM_STATE,
) -> dict:
    """Repeated stratified *grouped* K-fold cross-validation.

    Groups are property ids, so records of one property never straddle train and
    test. Each model gets the same splits. Results are the mean and standard
    deviation over all runs, plus the confusion matrix summed over all test folds.
    """
    X, y = df[FEATURE_COLUMNS], get_target(df)
    splits = list(grouped_cv_splits(df, n_splits, n_repeats, seed))
    results = {}
    for name, pipeline in models.items():
        rows, cm = [], np.zeros((2, 2), dtype=int)
        for train_idx, test_idx in splits:
            fitted = clone(pipeline).fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = fitted.predict(X.iloc[test_idx])
            m = compute_metrics(y.iloc[test_idx], pred)
            rows.append({k: m[k] for k in METRIC_NAMES})
            cm += np.array(m["confusion_matrix"])
        table = pd.DataFrame(rows)
        results[name] = {
            metric: {"mean": float(table[metric].mean()), "std": float(table[metric].std(ddof=1))}
            for metric in METRIC_NAMES
        }
        results[name]["n_runs"] = int(len(table))
        results[name]["confusion_matrix_total"] = cm.tolist()
    return results


def feature_importances(fitted_pipeline, top_n: int = 15) -> list[dict]:
    """Impurity-based importances of a fitted tree-ensemble pipeline, largest first."""
    names = fitted_pipeline.named_steps["preprocess"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]  # drop the "num__" / "cat__" prefixes
    importances = fitted_pipeline.named_steps["model"].feature_importances_
    order = np.argsort(importances)[::-1][:top_n]
    return [{"feature": names[i], "importance": float(importances[i])} for i in order]
