"""Offline smoke tests: a tiny randomly initialised Taffy saved in the release format, run through both estimators.

They check the API and file format only (no pretrained weights, no accuracy). Run: pytest tests/
"""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from safetensors.torch import save_file

from taffy import Taffy, TaffyClassifier, TaffyRegressor

TINY = dict(embed_dim=16, col_num_blocks=1, col_nhead=2, col_num_inds=8, row_num_blocks=1, row_nhead=2, row_num_cls=2,
            icl_num_blocks=2, icl_nhead=2, icl_num_loops=2)


def save_tiny(path, **cfg):
    torch.manual_seed(0)
    model = Taffy(**TINY, **cfg)
    path.mkdir()
    (path / "config.json").write_text(json.dumps({**TINY, **cfg}))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path / "model.safetensors"))
    return path


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 5)).astype(np.float32)
    return X[:40], X[40:], (X[:40, 0] > 0).astype(int), X[:40, 1] * 3.0 + 1.0


def test_classifier_numpy_and_frame(tmp_path, data):
    Xtr, Xte, yc, _ = data
    clf = TaffyClassifier(model_path=save_tiny(tmp_path / "cls", max_classes=10), device="cpu", n_estimators=4)
    proba = clf.fit(Xtr, yc).predict_proba(Xte)
    assert proba.shape == (20, 2) and np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    frame = pd.DataFrame(Xtr, columns=list("abcde")).assign(cat=["x", "y"] * 20)
    test = pd.DataFrame(Xte, columns=list("abcde")).assign(cat=["y", "z"] * 10)
    assert clf.fit(frame, yc).predict(test).shape == (20,)


def test_regressor_numpy_and_frame(tmp_path, data):
    Xtr, Xte, _, yr = data
    reg = TaffyRegressor(model_path=save_tiny(tmp_path / "reg", max_classes=0, num_quantiles=9), device="cpu",
                         n_estimators=2)
    pred = reg.fit(Xtr, yr).predict(Xte)
    assert pred.shape == (20,) and np.isfinite(pred).all()
    frame = pd.DataFrame(Xtr, columns=list("abcde")).assign(empty=np.nan)
    assert reg.fit(frame, np.exp(yr)).predict(pd.DataFrame(Xte, columns=list("abcde")).assign(empty=1.0)).shape == (20,)
