"""Command line: fit Taffy on a training CSV and predict a test CSV.

The training CSV must contain the target column; the test CSV may omit it. The split is used as given.

Example::

    taffy-predict --task classification --train train.csv --test test.csv --target label --output out/

Writes ``out/predictions.csv`` (predictions, plus class probabilities or quantiles) and ``out/metrics.json``
(accuracy, or RMSE and MAE, when the test CSV contains the target).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import torch

from taffy import TaffyClassifier, TaffyRegressor


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(
        prog="taffy-predict", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--task", choices=("classification", "regression"), required=True)
    p.add_argument("--train", required=True, help="training CSV, including the target column")
    p.add_argument("--test", required=True, help="test CSV; the target column is optional")
    p.add_argument("--target", required=True, help="name of the target column")
    p.add_argument("--output", required=True, help="new directory for predictions.csv and metrics.json")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model", default=None, help="local checkpoint directory or Hugging Face repo id (default: official)")
    p.add_argument(
        "--quantiles",
        type=float,
        nargs="+",
        default=None,
        metavar="Q",
        help="regression only: also write these quantiles, e.g. --quantiles 0.05 0.5 0.95",
    )
    a = p.parse_args(argv)
    if a.quantiles is not None and a.task != "regression":
        p.error("--quantiles is only available for --task regression")

    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    if a.target not in train:
        p.error(f"target column '{a.target}' is not in {a.train}")
    y_train = train.pop(a.target)
    y_test = test.pop(a.target) if a.target in test else None
    if list(train.columns) != list(test.columns):
        p.error("the training and test CSV files must have the same feature columns in the same order")

    torch.manual_seed(42)
    np.random.seed(42)
    metrics = {"task": a.task, "train_rows": len(train), "test_rows": len(test), "features": train.shape[1]}
    if a.task == "classification":
        est = TaffyClassifier(model_path=a.model, device=a.device).fit(train, y_train)
        proba = est.predict_proba(test)
        pred = est.classes_[proba.argmax(axis=1)]
        frame = pd.DataFrame(proba, columns=[f"proba_{c}" for c in est.classes_])
        frame.insert(0, "prediction", pred)
        if y_test is not None:
            metrics["accuracy"] = float(np.mean(pred == y_test.to_numpy()))
    else:
        est = TaffyRegressor(model_path=a.model, device=a.device).fit(train, y_train.to_numpy(dtype=np.float64))
        if a.quantiles is None:
            pred = np.asarray(est.predict(test), dtype=np.float64)
            frame = pd.DataFrame({"prediction": pred})
        else:
            outs = est.predict(test, output_type=["mean", "quantiles"], alphas=a.quantiles)
            pred = np.asarray(outs["mean"], dtype=np.float64)
            frame = pd.DataFrame({"prediction": pred})
            for q, col in zip(a.quantiles, np.asarray(outs["quantiles"]).T):
                frame[f"q{q:g}"] = col
        if y_test is not None:
            err = pred - y_test.to_numpy(dtype=np.float64)
            metrics.update(rmse=float(np.sqrt(np.mean(err**2))), mae=float(np.mean(np.abs(err))))
    frame.to_csv(out / "predictions.csv", index_label="row")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
