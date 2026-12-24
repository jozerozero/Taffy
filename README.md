<div align="center">

# TAFFY: A Task-Adaptive Tabular Foundation Model with In-Context Diversity

[![Paper](https://img.shields.io/badge/ICLR%202027-OpenReview-8C1B13)](https://openreview.net/forum?id=kplY1m9O5W)
[![Classifier](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-taffy--classifier-FFD21E)](https://huggingface.co/WhyNotZJ/taffy-classifier)
[![Regressor](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-taffy--regressor-FFD21E)](https://huggingface.co/WhyNotZJ/taffy-regressor)
[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](pyproject.toml)

</div>

**TAFFY** is a pretrained transformer for tabular **classification** and **regression** by in-context learning.
You give it a labelled training table and it predicts the test rows in a single forward pass, with no gradient
steps and no hyperparameter tuning on your data.

This repository contains the **inference code only**: the network, scikit-learn style estimators, and the
preprocessing used in the paper. The pretraining data generator and the training code are not part of this
release.

## News

- **2026-12**: TAFFY is accepted at ICLR 2027. Model weights and inference code are released.

## Models

| Estimator | Task | Model | Parameters | Weights |
|---|---|---|---|---|
| `TaffyClassifier` | classification: up to 20 classes natively, more through hierarchical classification | 4 loops | 27.6 M | [`WhyNotZJ/taffy-classifier`](https://huggingface.co/WhyNotZJ/taffy-classifier) |
| `TaffyRegressor` | regression: 999 predicted quantiles, point prediction = mean | 3 loops | 28.6 M | [`WhyNotZJ/taffy-regressor`](https://huggingface.co/WhyNotZJ/taffy-regressor) |

The weights are downloaded from Hugging Face on first use and cached. No account or token is needed.

## Installation

```bash
pip install "git+https://github.com/jozerozero/Taffy"
```

From source, with the offline tests:

```bash
git clone https://github.com/jozerozero/Taffy taffy && cd taffy
pip install -e ".[test]"
pytest
```

Python 3.10 or newer. A CUDA GPU is strongly recommended. CPU works, but it is slow and needs a lot of memory on
large or wide tables. On a machine without a GPU, install the CPU build of PyTorch first to save disk space:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Quick start

```python
from taffy import TaffyClassifier, TaffyRegressor

clf = TaffyClassifier()                 # the paper's inference protocol by default
clf.fit(X_train, y_train)               # stores the training rows as context
proba = clf.predict_proba(X_test)
pred = clf.predict(X_test)

reg = TaffyRegressor()
reg.fit(X_train, y_train)
y_pred = reg.predict(X_test)                                                  # mean
q = reg.predict(X_test, output_type="quantiles", alphas=[0.05, 0.5, 0.95])    # (n_test, 3)
```

`X` can be a NumPy array or a pandas DataFrame with numeric and categorical (string) columns. Missing values are
allowed. No scaling or encoding is needed beforehand.

### Examples

- [`examples/classification.py`](examples/classification.py): accuracy and ROC AUC on scikit-learn's breast cancer data.
- [`examples/regression.py`](examples/regression.py): point predictions and 90 % prediction intervals from the quantiles.
- [`examples/offline_weights.py`](examples/offline_weights.py): download the weights once, then load them from a local directory.
- [`scripts/reproduce_example.py`](scripts/reproduce_example.py): checks the paper's result on the bundled diabetes split
  (192 / 256 test rows correct).

### Command line

Installing the package adds `taffy-predict`, which fits on a training CSV and predicts a test CSV:

```bash
taffy-predict --task classification --train train.csv --test test.csv --target label --output results/
taffy-predict --task regression --train train.csv --test test.csv --target price --output results/ --quantiles 0.05 0.95
```

It writes `predictions.csv` (predictions, plus class probabilities or the requested quantiles) and `metrics.json`
(accuracy, or RMSE and MAE, when the test CSV contains the target column).

## Usage tips

- **Predict all test rows in one call.** `fit` only stores the training rows; every `predict` call processes them
  again, so predicting row by row is much slower than one call on the whole test set. For repeated predictions on
  the same training set, `kv_cache=True` caches the training-set computation (faster, more memory; the paper's
  numbers use `kv_cache=False`).
- **Do not preprocess the features yourself.** No scaling or one-hot encoding is needed; pass categorical columns as
  strings in a DataFrame.
- **Use a GPU.** If memory runs out, lower `batch_size` (ensemble members per forward pass). The largest
  intermediate result is moved to CPU memory automatically when GPU memory is short (`offload_mode="auto"`).
- **Trade accuracy for speed** with fewer ensemble members, for example `n_estimators=8` for the classifier
  (the paper uses 32 for classification and 8 for regression).

## Inference protocol

The estimator defaults are the settings behind every number in the paper.

| | `TaffyClassifier` | `TaffyRegressor` |
|---|---|---|
| looped in-context blocks | 4 loops | 3 loops |
| ensemble members | 32 | 8 |
| feature order per member | Latin-square shuffles | Latin-square shuffles |
| class order per member | cyclic shifts | – |
| feature normalisations | none, power transform | none, power transform |
| batch size (members per pass) | 8 | 1 |
| outlier threshold | 4.0 | 4.0 |
| softmax temperature | 0.9, logits averaged | – |
| target transform | – | robust asinh for skewed or heavy-tailed targets (`target_transform="auto"`) |
| precision | FP32; no AMP, Flash Attention or KV cache | same |
| random state | 42 | 42 |

## Reproducibility

[`requirements-paper.txt`](requirements-paper.txt) pins the library versions used for the paper (Python 3.12.3):

```bash
pip install -r requirements-paper.txt
pip install -e . --no-deps
python scripts/reproduce_example.py          # add --device cpu without a GPU
```

We checked this release against the code that produced the paper's numbers. On an NVIDIA A100-SXM4-40GB with
these versions, the predictions are byte-identical on all 224 regression datasets and on the 400 classification
datasets we re-ran. Other hardware or library versions agree up to floating-point rounding.

We also ran the [Quick start](#quick-start) code, with its defaults, on all 457 classification and 224 regression
benchmark datasets on NVIDIA RTX 6000 Ada GPUs. It gives the same Table 1 average rank in every suite as the paper
run's raw outputs, and each classification dataset's correct count is within one test sample of the paper run.

## Repository layout

```
src/taffy/
  model/        the network: column embedding, row interaction, looped in-context learner, quantile head
  estimators/   TaffyClassifier, TaffyRegressor, and their ensemble and preprocessing code
  data.py       DataFrame preprocessing fitted on the training rows, and the regression target transform
  hub.py        loading checkpoints from Hugging Face or a local directory
  cli.py        the taffy-predict command
examples/       classification, regression with intervals, offline weights, the bundled diabetes split
scripts/        reproduction of the bundled example
tests/          offline tests with a tiny random model (no download)
```

## Citation

```bibtex
@inproceedings{taffy2027,
  title     = {{TAFFY}: A Task-Adaptive Tabular Foundation Model with In-Context Diversity},
  author    = {Zijian Li and Xiangchen Song and Gongxu Luo and Jie Qiao and Ruichu Cai and Zhenhao Chen and
               Xinshuai Dong and Fan Feng and Guangyi Chen and Kun Zhang},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.07559}
}
```

## License

The code and the model weights are released under the BSD 3-Clause license, see [`LICENSE`](LICENSE). Parts of
the code are derived from other open-source projects; their copyright notices and licenses are in
[`LICENSES/`](LICENSES).
