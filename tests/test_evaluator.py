import numpy as np
from src.modeling.evaluator import (
    compare_models,
    find_best_threshold,
    plot_threshold_tuning,
    threshold_analysis,
)


def test_threshold_analysis_columns_and_range():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])

    df = threshold_analysis(y_true, y_proba)
    assert list(df.columns) == ["threshold", "precision", "recall", "f1", "fpr"]
    assert len(df) > 0
    assert ((df["recall"] >= 0.0) & (df["recall"] <= 1.0)).all()
    assert ((df["f1"] >= 0.0) & (df["f1"] <= 1.0)).all()


def test_find_best_threshold_with_and_without_min_recall():
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.7, 0.8, 0.9])

    best_f1 = find_best_threshold(y_true, y_proba, metric="f1")
    assert set(best_f1.keys()) == {"threshold", "precision", "recall", "f1"}
    assert 0.0 < best_f1["threshold"] < 1.0

    best_rec = find_best_threshold(y_true, y_proba, metric="f1", min_recall=0.95)
    assert best_rec["recall"] >= 0.95


def test_compare_models_returns_sorted_dataframe():
    df = compare_models()
    assert len(df) >= 5
    assert df["test_auc"].is_monotonic_decreasing