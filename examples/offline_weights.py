"""Download the weights once into a local directory, then use them without network access.

A directory with config.json and model.safetensors can be passed as model_path, for example on a machine without
internet access after copying the directory there.
"""
from pathlib import Path

from huggingface_hub import snapshot_download
from sklearn.datasets import load_iris

from taffy import TaffyClassifier

root = Path("taffy-weights")
cls_dir = snapshot_download("WhyNotZJ/taffy-classifier", local_dir=root / "taffy-classifier")
snapshot_download("WhyNotZJ/taffy-regressor", local_dir=root / "taffy-regressor")

X, y = load_iris(return_X_y=True)
clf = TaffyClassifier(model_path=cls_dir)  # no download: the weights are read from cls_dir in fit
clf.fit(X[::2], y[::2])
print("weights read from", cls_dir, "- accuracy on the other half:", (clf.predict(X[1::2]) == y[1::2]).mean())
