"""End-to-end training run."""
import json

import joblib

from src.train import train_and_save


def test_training_end_to_end_writes_model_and_real_metrics(tmp_path):
    # The metrics folder does not exist yet, so training must create it.
    model_path, metrics_path = tmp_path / "m.joblib", tmp_path / "reports" / "metrics.json"
    metrics = train_and_save(verbose=False, save_figures=False, save_data=False,
                             model_path=model_path, metrics_path=metrics_path)
    assert model_path.exists() and metrics_path.exists()
    assert hasattr(joblib.load(model_path), "predict_proba")

    saved = json.loads(metrics_path.read_text())
    assert saved["primary_model"] == "Random Forest"
    assert set(saved["holdout"]) == {"Baseline (majority class)", "Logistic Regression", "Random Forest"}
    cv = saved["cross_validation"]["Random Forest"]
    assert all(0 <= cv[m]["mean"] <= 1 for m in ["accuracy", "precision", "recall", "f1"])
    # The trained model must beat the majority-class baseline on accuracy.
    base = saved["cross_validation"]["Baseline (majority class)"]["accuracy"]["mean"]
    assert cv["accuracy"]["mean"] > base
    assert metrics["dataset"]["n_records"] >= 1000
    assert "synthetic" in metrics["dataset"]["source"]
