"""Model evaluation: metrics, leakage-safe cross-validation splits, model comparison."""
from src.data_pipeline import get_target
from src.evaluate import compute_metrics, cross_validate_models, grouped_cv_splits
from src.train import PRIMARY_MODEL, build_models


def test_compute_metrics_on_known_values():
    m = compute_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert m["accuracy"] == 0.5 and m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]   # rows actual No/Yes, columns predicted


def test_cv_splits_never_share_a_property(properties):
    splits = list(grouped_cv_splits(properties, n_splits=5, n_repeats=2))
    assert len(splits) == 10
    ids = properties["property_id"].to_numpy()
    for train_idx, test_idx in splits:
        assert set(ids[train_idx]).isdisjoint(ids[test_idx])


def test_cv_splits_are_stratified(properties):
    y = get_target(properties).to_numpy()
    for _, test_idx in grouped_cv_splits(properties, n_splits=5, n_repeats=1):
        assert abs(y[test_idx].mean() - y.mean()) < 0.06


def test_cross_validation_reports_all_metrics_and_beats_baseline(properties):
    models = build_models()
    cv = cross_validate_models(models, properties, n_splits=3, n_repeats=1)
    for res in cv.values():
        assert {"accuracy", "precision", "recall", "f1", "n_runs", "confusion_matrix_total"} <= set(res)
        assert sum(map(sum, res["confusion_matrix_total"])) == len(properties)
    baseline = cv["Baseline (majority class)"]
    assert cv[PRIMARY_MODEL]["f1"]["mean"] > baseline["f1"]["mean"] + 0.3
    assert cv[PRIMARY_MODEL]["accuracy"]["mean"] > baseline["accuracy"]["mean"]
