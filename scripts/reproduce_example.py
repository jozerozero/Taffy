"""Reproduce the bundled diabetes example with the paper protocol: 192 of 256 test rows correct (accuracy 0.75).

Usage: python scripts/reproduce_example.py [--device cuda|cpu] [--model <local dir or HF repo id>]
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from taffy import TaffyClassifier

EXPECTED_CORRECT = 192


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model", default=None, help="local release directory or Hugging Face repo id (default: official)")
    a = p.parse_args()
    data = np.load(Path(__file__).resolve().parents[1] / "examples" / "diabetes.npz")
    torch.manual_seed(42)
    np.random.seed(42)
    clf = TaffyClassifier(model_path=a.model, device=a.device)
    clf.fit(data["X_train"], data["y_train"])
    correct = int((clf.predict(data["X_test"]) == data["y_test"]).sum())
    print(f"diabetes: {correct}/{len(data['y_test'])} correct (paper: {EXPECTED_CORRECT}/256)")
    raise SystemExit(0 if correct == EXPECTED_CORRECT else 1)


if __name__ == "__main__":
    main()
