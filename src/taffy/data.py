"""Preparation of pandas DataFrames and regression targets for Taffy.

Every object in this module is fitted on the training (support) data only and
then applied unchanged to any later data, so no information from the test set
reaches the preprocessing.

- :class:`FrameOrdinalEncoder` turns a DataFrame into a ``float32`` array
  (classification): numeric columns are median-imputed, other columns are
  ordinal-encoded by their sorted training vocabulary.
- :class:`FrameCanonicalizer` turns a DataFrame into a canonical DataFrame
  (regression): numeric columns become ``float64`` with missing values kept as
  NaN, other columns become strings with a missing-value token, and columns
  that are entirely missing in the training data are dropped.
- :class:`RegressionTargetTransform` optionally maps heavy-tailed regression
  targets through a scaled inverse hyperbolic sine.

Column kinds are inferred from the values, not the dtypes: a column is numeric
when every non-missing training value can be parsed as a number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional

import numpy as np
import pandas as pd

__all__ = [
    "MISSING_MARKERS",
    "MISSING_CATEGORY",
    "normalize_missing",
    "FrameOrdinalEncoder",
    "FrameCanonicalizer",
    "RegressionTargetTransform",
]

#: String values that are read as missing.
MISSING_MARKERS = ("?", "", "None", "nan")

#: Category that replaces missing values in non-numeric columns.
MISSING_CATEGORY = "__MISSING__"


def _decode_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.generic):
        return value.item()
    return value


def normalize_missing(series: pd.Series) -> pd.Series:
    """Decode bytes and NumPy scalars, and replace missing-value markers with NaN.

    Parameters
    ----------
    series : pandas.Series
        One column of the input data.

    Returns
    -------
    pandas.Series
        The column with values in :data:`MISSING_MARKERS` replaced by NaN.
    """
    result = series.map(_decode_scalar)
    return result.replace({marker: np.nan for marker in MISSING_MARKERS})


def _is_numeric(raw: pd.Series, parsed: pd.Series) -> bool:
    """True when every non-missing value of ``raw`` parsed as a number."""
    return bool((~raw.notna() | parsed.notna()).all())


class _FrameTransformer:
    """Shared input checks for the support-fitted DataFrame transformers."""

    def _check_frame(self, X: Any, fitting: bool = False) -> pd.DataFrame:
        if fitting:
            if not isinstance(X, pd.DataFrame):
                raise TypeError(f"{type(self).__name__} expects a pandas DataFrame, got {type(X).__name__}.")
            if X.empty:
                raise ValueError("The training DataFrame is empty.")
            return X

        if not hasattr(self, "columns_"):
            raise RuntimeError(f"This {type(self).__name__} instance is not fitted yet. Call 'fit' first.")
        if not isinstance(X, pd.DataFrame):
            X = np.asarray(X)
            if X.ndim != 2 or X.shape[1] != len(self.columns_):
                raise ValueError(
                    f"Expected 2-D input with {len(self.columns_)} columns, got an array of shape {X.shape}."
                )
            X = pd.DataFrame(X, columns=self.columns_)
        elif list(X.columns) != self.columns_:
            raise ValueError("The columns of X differ from the columns seen during fit.")
        if X.empty:
            raise ValueError("The input DataFrame is empty.")
        return X

    def fit(self, X: pd.DataFrame, y: Any = None):
        """Fit on the training DataFrame ``X``. ``y`` is ignored."""
        self._fit(X)
        return self

    def fit_transform(self, X: pd.DataFrame, y: Any = None):
        """Fit on ``X`` and return the transformed training data. ``y`` is ignored."""
        return self._fit(X)


class FrameOrdinalEncoder(_FrameTransformer):
    """Encode a DataFrame as a ``float32`` array, fitted on the training data.

    For each column, missing-value markers are first replaced by NaN (see
    :func:`normalize_missing`). Then:

    - numeric columns (every non-missing training value parses as a number):
      infinite values count as missing, and missing values are filled with the
      training median (0 if the median is undefined);
    - other columns: missing values become :data:`MISSING_CATEGORY`, values are
      compared as strings, and each value is replaced by its index in the
      sorted training vocabulary; values not seen during training become -1.

    Attributes
    ----------
    columns_ : list
        Column labels seen during ``fit``.

    numeric_ : list of bool
        Whether each column is treated as numeric.

    fill_values_ : list of float or None
        Training median used to fill each numeric column (None for the others).

    categories_ : list of list of str or None
        Sorted training vocabulary of each non-numeric column (None for the others).
    """

    def _fit(self, X: pd.DataFrame) -> np.ndarray:
        X = self._check_frame(X, fitting=True)
        self.columns_ = list(X.columns)
        self.numeric_: List[bool] = []
        self.fill_values_: List[Optional[float]] = []
        self.categories_: List[Optional[List[str]]] = []
        self._mappings: List[Optional[dict]] = []

        columns = []
        for index in range(X.shape[1]):
            raw = normalize_missing(X.iloc[:, index])
            parsed = pd.to_numeric(raw, errors="coerce")
            if _is_numeric(raw, parsed):
                finite = parsed.replace([np.inf, -np.inf], np.nan)
                median = finite.median(skipna=True)
                fill = float(median) if pd.notna(median) and math.isfinite(float(median)) else 0.0
                self.numeric_.append(True)
                self.fill_values_.append(fill)
                self.categories_.append(None)
                self._mappings.append(None)
                columns.append(finite.fillna(fill).to_numpy(dtype=np.float32))
            else:
                text = raw.fillna(MISSING_CATEGORY).astype(str)
                vocabulary = sorted(set(text.tolist()))
                mapping = {value: code for code, value in enumerate(vocabulary)}
                self.numeric_.append(False)
                self.fill_values_.append(None)
                self.categories_.append(vocabulary)
                self._mappings.append(mapping)
                columns.append(text.map(mapping).to_numpy(dtype=np.float32))
        return self._stack(columns)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Encode ``X`` with the statistics learned during ``fit``.

        Parameters
        ----------
        X : pandas.DataFrame or array-like of shape (n_samples, n_features)
            Data with the same columns as the training DataFrame.

        Returns
        -------
        ndarray of shape (n_samples, n_features), dtype float32
        """
        X = self._check_frame(X)
        columns = []
        for index, numeric in enumerate(self.numeric_):
            raw = normalize_missing(X.iloc[:, index])
            if numeric:
                values = pd.to_numeric(raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
                columns.append(values.fillna(self.fill_values_[index]).to_numpy(dtype=np.float32))
            else:
                text = raw.fillna(MISSING_CATEGORY).astype(str)
                columns.append(text.map(self._mappings[index]).fillna(-1).to_numpy(dtype=np.float32))
        return self._stack(columns)

    @staticmethod
    def _stack(columns: List[np.ndarray]) -> np.ndarray:
        out = np.column_stack(columns).astype(np.float32, copy=False)
        if not np.isfinite(out).all():
            raise ValueError("Encoded features contain non-finite values (a numeric value may exceed the float32 range).")
        return out


class FrameCanonicalizer(_FrameTransformer):
    """Convert a DataFrame to a canonical DataFrame, fitted on the training data.

    For each column, missing-value markers are first replaced by NaN (see
    :func:`normalize_missing`). Then:

    - numeric columns (every non-missing training value parses as a number)
      become ``float64``; values that do not parse become NaN, and missing
      values are kept as NaN for the model's own preprocessing;
    - other columns become pandas ``string`` columns, with missing values
      replaced by :data:`MISSING_CATEGORY`.

    Output columns are named ``N0, N1, ...`` (numeric) and ``C0, C1, ...``
    (other) in their original order. Columns that are entirely missing in the
    training data are dropped from every frame. Infinite numeric values raise
    a ``ValueError``.

    Attributes
    ----------
    columns_ : list
        Column labels seen during ``fit``.

    numeric_ : list of bool
        Whether each column is treated as numeric.

    names_ : list of str
        Canonical name of each input column.

    dropped_ : list of str
        Canonical names of the columns that are entirely missing in the
        training data and therefore dropped.
    """

    def _fit(self, X: pd.DataFrame) -> pd.DataFrame:
        X = self._check_frame(X, fitting=True)
        self.columns_ = list(X.columns)
        self.numeric_: List[bool] = []
        self.names_: List[str] = []

        columns = {}
        n_numeric = n_other = 0
        for index in range(X.shape[1]):
            raw = normalize_missing(X.iloc[:, index])
            parsed = pd.to_numeric(raw, errors="coerce")
            if _is_numeric(raw, parsed):
                name = f"N{n_numeric}"
                n_numeric += 1
                columns[name] = parsed.astype(np.float64)
                self.numeric_.append(True)
            else:
                name = f"C{n_other}"
                n_other += 1
                columns[name] = raw.astype("string").fillna(MISSING_CATEGORY)
                self.numeric_.append(False)
            self.names_.append(name)

        frame = pd.DataFrame(columns)
        self._check_finite(frame)
        self.dropped_ = [name for name in frame.columns if bool(frame[name].isna().all())]
        if len(self.dropped_) == len(self.names_):
            raise ValueError("Every feature column is entirely missing in the training data.")
        if self.dropped_:
            frame = frame.drop(columns=self.dropped_)
        return frame

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Canonicalize ``X`` with the column kinds learned during ``fit``.

        Parameters
        ----------
        X : pandas.DataFrame or array-like of shape (n_samples, n_features)
            Data with the same columns as the training DataFrame.

        Returns
        -------
        pandas.DataFrame
            Canonical frame with the training-all-missing columns removed.
        """
        X = self._check_frame(X)
        dropped = set(self.dropped_)
        columns = {}
        for index, (numeric, name) in enumerate(zip(self.numeric_, self.names_)):
            if name in dropped:
                continue
            raw = normalize_missing(X.iloc[:, index])
            if numeric:
                columns[name] = pd.to_numeric(raw, errors="coerce").astype(np.float64)
            else:
                columns[name] = raw.astype("string").fillna(MISSING_CATEGORY)
        frame = pd.DataFrame(columns)
        self._check_finite(frame)
        return frame

    @staticmethod
    def _check_finite(frame: pd.DataFrame) -> None:
        numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64, copy=False)
        if np.isinf(numeric).any():
            raise ValueError("Numeric feature columns contain infinite values.")


@dataclass(frozen=True)
class RegressionTargetTransform:
    """Target transform for regression, chosen from the training targets.

    Targets with moderate skewness (``|skew| <= 2``) and light tails (the
    1%-99% quantile range is at most 25 times the interquartile range) are left
    unchanged (``kind="identity"``). Otherwise the targets are mapped through
    ``asinh((y - center) / scale)`` (``kind="asinh"``), where ``center`` is the
    training median and ``scale = max(IQR / 1.349, 0.05 * std, 1e-12)``.

    Use :meth:`fit` to build an instance from training targets.
    """

    kind: str
    center: float = 0.0
    scale: float = 1.0

    @staticmethod
    def fit(y: np.ndarray) -> "RegressionTargetTransform":
        """Choose the transform for the training targets ``y``."""
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        if y.size < 2 or not np.isfinite(y).all():
            raise ValueError("The target transform needs at least two training targets, all finite.")
        q01, q25, q50, q75, q99 = np.quantile(y, (0.01, 0.25, 0.5, 0.75, 0.99))
        iqr = max(float(q75 - q25), 1e-12)
        tail_ratio = float((q99 - q01) / iqr)
        std = max(float(np.std(y, ddof=0)), 1e-12)
        skew = float(np.mean(((y - np.mean(y)) / std) ** 3))
        if abs(skew) <= 2.0 and tail_ratio <= 25.0:
            return RegressionTargetTransform("identity")
        return RegressionTargetTransform(
            "asinh",
            center=float(q50),
            scale=max(iqr / 1.349, 0.05 * std, 1e-12),
        )

    def transform(self, y: np.ndarray) -> np.ndarray:
        """Map targets to the model scale. Returns ``float64``."""
        values = np.asarray(y, dtype=np.float64)
        result = values.copy() if self.kind == "identity" else np.arcsinh((values - self.center) / self.scale)
        if not np.isfinite(result).all():
            raise ValueError("The target transform produced non-finite values.")
        return result

    def inverse_transform(self, y: np.ndarray) -> np.ndarray:
        """Map model-scale values back to target units. Returns ``float64``."""
        values = np.asarray(y, dtype=np.float64)
        result = (
            values.copy()
            if self.kind == "identity"
            else self.center + self.scale * np.sinh(np.clip(values, -40.0, 40.0))
        )
        if not np.isfinite(result).all():
            raise ValueError("The inverse target transform produced non-finite values.")
        return result
