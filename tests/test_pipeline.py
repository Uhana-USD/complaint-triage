import json
import pathlib
import joblib
import numpy as np
import pandas as pd
import pytest

D = pathlib.Path("data/processed")
M = pathlib.Path("models")
R = pathlib.Path("reports")


def test_processed_splits_and_labels():
    labels = json.loads((D / "labels.json").read_text())
    assert len(labels) == 6
    assert len(set(labels)) == 6

    for split in ["train.csv", "val.csv", "test.csv"]:
        df = pd.read_csv(D / split)
        assert {"text", "y"}.issubset(df.columns)
        assert len(df) > 0
        assert df["text"].isna().sum() == 0
        assert set(df["y"].unique()).issubset(set(range(len(labels))))


def test_baseline_model_inference():
    model_path = M / "baseline.joblib"
    if not model_path.exists():
        pytest.skip("models/baseline.joblib not present locally")

    clf = joblib.load(model_path)
    samples = [
        "Inaccurate late payment reported on my Equifax credit report.",
        "Mortgage servicer miscalculated my property tax escrow balance.",
    ]
    probs = clf.predict_proba(samples)
    assert probs.shape == (2, 6)
    np.testing.assert_allclose(probs.sum(axis=1), np.ones(2), atol=1e-5)


def test_experiment_log_and_probabilities():
    exp_df = pd.read_csv(R / "experiments.csv")
    assert len(exp_df) >= 3
    assert "val_macro_f1" in exp_df.columns
    assert exp_df["val_macro_f1"].max() > 0.80

    proba_path = R / "distilbert_len384_test_proba.npy"
    test_df = pd.read_csv(D / "test.csv")
    proba = np.load(proba_path)
    assert proba.shape == (len(test_df), 6)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(len(test_df)), atol=1e-4)


def test_lime_explainer_smoke():
    from src.explain import ComplaintExplainer

    explainer = ComplaintExplainer()
    res = explainer.explain_text(
        "Debt collector keeps calling my workplace without sending written validation.",
        num_features=4,
        num_samples=20,
    )
    assert res["pred_label"] in explainer.labels
    assert len(res["weights"]) == 4
    assert pytest.approx(sum(res["probabilities"].values()), abs=1e-4) == 1.0
