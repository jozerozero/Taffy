"""Offline test of the taffy-predict command line with a tiny randomly initialised checkpoint."""
import json

import numpy as np
import pandas as pd

from taffy.cli import main
from test_smoke import save_tiny


def _csv(tmp_path, rng):
    X = rng.normal(size=(60, 4))
    frame = pd.DataFrame(X, columns=list("abcd")).assign(cat=["u", "v", "w"] * 20)
    frame["label"] = np.where(X[:, 0] > 0, "pos", "neg")
    frame["value"] = X[:, 1] * 2.0
    frame.iloc[:40].to_csv(tmp_path / "train.csv", index=False)
    frame.iloc[40:].to_csv(tmp_path / "test.csv", index=False)


def test_cli_classification(tmp_path):
    _csv(tmp_path, np.random.default_rng(0))
    model = save_tiny(tmp_path / "cls", max_classes=10)
    for name in ("train", "test"):
        pd.read_csv(tmp_path / f"{name}.csv").drop(columns="value").to_csv(tmp_path / f"{name}_c.csv", index=False)
    main(["--task", "classification", "--train", str(tmp_path / "train_c.csv"), "--test", str(tmp_path / "test_c.csv"),
          "--target", "label", "--output", str(tmp_path / "out"), "--device", "cpu", "--model", str(model)])
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert list(pred.columns) == ["row", "prediction", "proba_neg", "proba_pos"] and len(pred) == 20
    assert 0.0 <= json.loads((tmp_path / "out" / "metrics.json").read_text())["accuracy"] <= 1.0


def test_cli_regression_quantiles(tmp_path):
    _csv(tmp_path, np.random.default_rng(1))
    model = save_tiny(tmp_path / "reg", max_classes=0, num_quantiles=9)
    for name in ("train", "test"):
        pd.read_csv(tmp_path / f"{name}.csv").drop(columns="label").to_csv(tmp_path / f"{name}_r.csv", index=False)
    main(["--task", "regression", "--train", str(tmp_path / "train_r.csv"), "--test", str(tmp_path / "test_r.csv"),
          "--target", "value", "--output", str(tmp_path / "out"), "--device", "cpu", "--model", str(model),
          "--quantiles", "0.1", "0.9"])
    pred = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert list(pred.columns) == ["row", "prediction", "q0.1", "q0.9"] and len(pred) == 20
    assert (pred["q0.1"] <= pred["q0.9"]).all()
    assert np.isfinite(json.loads((tmp_path / "out" / "metrics.json").read_text())["rmse"])
