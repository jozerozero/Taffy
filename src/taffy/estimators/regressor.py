from __future__ import annotations

import warnings
from pathlib import Path
from collections import OrderedDict
from typing import Optional, List, Dict

import numpy as np
import torch

from sklearn.base import RegressorMixin
from sklearn.preprocessing import StandardScaler

from .base import TaffyBaseEstimator
from .preprocessing import TransformToNumerical, EnsembleGenerator
from .sklearn_utils import validate_data, _num_samples, _is_pandas_df

from taffy.hub import REGRESSOR_REPO
from taffy.model.inference_config import InferenceConfig
from taffy.model.kv_cache import TaffyCache


class TaffyRegressor(RegressorMixin, TaffyBaseEstimator):
    """Taffy, a tabular foundation model for in-context regression.

    The pretrained model is not trained on your data: ``fit`` stores the
    training set, and ``predict`` feeds it to the model together with the test
    rows as in-context examples. The model predicts a distribution over the
    target (as quantiles); predictions are averaged over an ensemble of views
    of the data that differ in feature normalization and feature order.

    The defaults reproduce the evaluation protocol of the paper.

    Parameters
    ----------
    n_estimators : int, default=8
        Number of ensemble members.

    norm_methods : str, list of str or None, default=None
        Feature normalizations to spread across the ensemble members. None
        uses ``["none", "power"]``. Available methods:

        - ``"none"``: no normalization;
        - ``"power"``: Yeo-Johnson power transform;
        - ``"quantile"``: quantile transform to an approximately normal distribution;
        - ``"quantile_rtdl"``: quantile transform fitted on slightly noised training data;
        - ``"robust"``: scaling by median and quantiles.

    feat_shuffle_method : str, default="latin"
        Feature order of the ensemble members: ``"none"``, ``"shift"``
        (circular shifts), ``"random"`` (random permutations) or ``"latin"``
        (Latin-square permutations).

    outlier_threshold : float, default=4.0
        Z-score threshold for clipping outlying feature values.

    batch_size : int or None, default=1
        Number of ensemble members processed per forward pass. None processes
        all members at once. Lower values use less memory.

    kv_cache : bool or str, default=False
        Cache computations on the training data during ``fit`` to speed up
        repeated predictions:

        - False: no caching;
        - True or ``"kv"``: cache the key-value projections of the column
          embedding and in-context learning layers (fastest, most memory);
        - ``"repr"``: cache the column-embedding projections and row
          representations (much less memory; re-runs the in-context learning
          stage at prediction time).

        A cache built under AMP holds float16 tensors; it is upcast to float32
        automatically when later used on CPU or without AMP.

    target_transform : "auto" or None, default="auto"
        Transform of the training targets before they reach the model. With
        ``"auto"``, a :class:`taffy.data.RegressionTargetTransform` is chosen
        from the training targets: targets that are strongly skewed or
        heavy-tailed are mapped through a scaled ``asinh``, others are left
        unchanged. Predictions are mapped back to target units with its
        inverse. None disables the transform.

    model_path : str, Path or None, default=None
        Pretrained checkpoint: a local directory with ``config.json`` and
        ``model.safetensors``, a local ``.safetensors`` file with
        ``config.json`` next to it, or a Hugging Face Hub repository id. None
        uses the default regression repository (``taffy.hub.REGRESSOR_REPO``).

    allow_auto_download : bool, default=True
        For Hub checkpoints, the local Hugging Face cache is tried first; the
        files are downloaded only if they are missing and this is True.

    device : str, torch.device or None, default=None
        Device for inference. None or ``"auto"`` selects CUDA when available,
        otherwise CPU. Apple-silicon ``"mps"`` must be requested explicitly.

    use_amp : bool or "auto", default=False
        Automatic mixed precision. ``"auto"`` enables it for larger inputs
        (more than 1024 samples or 60 features).

    use_fa3 : bool or "auto", default=False
        Flash Attention 3 (NVIDIA Hopper GPUs, when installed). ``"auto"``
        enables it for large inputs.

    offload_mode : str or bool, default="auto"
        Where the column-embedding output, the main memory bottleneck, is kept:
        ``"auto"`` (by available memory), ``"gpu"`` or False, ``"cpu"`` or
        True, or ``"disk"`` (memory-mapped files in ``disk_offload_dir``).

    disk_offload_dir : str or None, default=None
        Directory for memory-mapped files when offloading to disk.

    random_state : int or None, default=42
        Seed for the ensemble's feature orderings.

    n_jobs : int or None, default=None
        Number of PyTorch CPU threads used during prediction. None keeps the
        PyTorch default; a negative value uses
        ``max(1, n_logical_cores + 1 + n_jobs)`` threads (``-1`` = all).

    verbose : bool, default=False
        Print details during preprocessing and inference.

    inference_config : InferenceConfig, dict or None, default=None
        Advanced, fine-grained settings for the column, row and in-context
        learning stages. None builds one from ``device``, ``use_amp``,
        ``use_fa3``, ``offload_mode``, ``disk_offload_dir`` and ``verbose``. A
        dict with keys ``"COL_CONFIG"``, ``"ROW_CONFIG"`` and ``"ICL_CONFIG"``
        overrides those values per stage. An :class:`InferenceConfig` is used
        as given and the parameters above are ignored.

    Notes
    -----
    Input handling:

    - **pandas DataFrame**: canonicalized with :class:`taffy.data.FrameCanonicalizer`,
      fitted on the training frame. Column kinds are inferred from the values;
      numeric columns keep missing values as NaN, other columns are
      ordinal-encoded, and columns that are entirely missing in the training
      frame are dropped.
    - **NumPy array**: used as given.

    In both cases, test columns that are entirely missing (NaN) are treated as
    masked features and left out of inference, which is how SHAP-style
    explainers hide features.

    Attributes
    ----------
    n_features_in_ : int
        Number of input features.

    n_samples_in_ : int
        Number of training samples.

    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during ``fit``; only set when ``X`` has string
        column names.

    frame_canonicalizer_ : FrameCanonicalizer or None
        DataFrame canonicalizer fitted during ``fit``; None for array input.

    target_transform_ : RegressionTargetTransform or None
        Target transform fitted during ``fit``; None when ``target_transform``
        is None.

    X_encoder_ : TransformToNumerical
        Encoder of the features into numerical values.

    y_scaler_ : StandardScaler
        Standardization of the (transformed) targets.

    ensemble_generator_ : EnsembleGenerator
        Generator of the ensemble's views of the data.

    model_ : Taffy
        The pretrained model.

    model_path_ : Path
        Local path of the loaded weight file.

    model_config_ : dict
        Model configuration from ``config.json``.

    device_ : torch.device
        Device used for inference.

    inference_config_ : InferenceConfig
        Resolved inference configuration.

    cache_mode_ : str
        ``"kv"`` or ``"repr"``; only set when ``kv_cache`` is enabled.

    model_kv_cache_ : OrderedDict of str to TaffyCache, or None
        Cached computations on the training data, keyed by normalization
        method; None when ``kv_cache`` is disabled.
    """

    _default_repo = REGRESSOR_REPO
    _float32_model = True

    def __init__(
        self,
        n_estimators: int = 8,
        norm_methods: Optional[str | List[str]] = None,
        feat_shuffle_method: str = "latin",
        outlier_threshold: float = 4.0,
        batch_size: Optional[int] = 1,
        kv_cache: bool | str = False,
        target_transform: Optional[str] = "auto",
        model_path: Optional[str | Path] = None,
        allow_auto_download: bool = True,
        device: Optional[str | torch.device] = None,
        use_amp: bool | str = False,
        use_fa3: bool | str = False,
        offload_mode: str | bool = "auto",
        disk_offload_dir: Optional[str] = None,
        random_state: int | None = 42,
        n_jobs: Optional[int] = None,
        verbose: bool = False,
        inference_config: Optional[InferenceConfig | Dict] = None,
    ):
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.batch_size = batch_size
        self.kv_cache = kv_cache
        self.target_transform = target_transform
        self.model_path = model_path
        self.allow_auto_download = allow_auto_download
        self.device = device
        self.use_amp = use_amp
        self.use_fa3 = use_fa3
        self.offload_mode = offload_mode
        self.disk_offload_dir = disk_offload_dir
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.verbose = verbose
        self.inference_config = inference_config

    def fit(self, X, y) -> TaffyRegressor:
        """Prepare the regressor for prediction on the training data.

        Loads the pretrained model, prepares the features, transforms and
        standardizes the targets, and builds the ensemble's views of the
        training data (plus the KV cache when ``kv_cache`` is enabled). The
        model weights are not changed.

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Training features.

        y : array-like of shape (n_samples,)
            Training targets.

        Returns
        -------
        self : TaffyRegressor
            Fitted regressor.
        """
        if y is None:
            raise ValueError("This regressor requires y to be passed, but the target y is None.")
        if self.target_transform not in ("auto", None):
            raise ValueError(f"Invalid target_transform {self.target_transform!r}. Expected 'auto' or None.")

        X, y = validate_data(self, X, y, dtype=None, skip_check_array=True)

        # Transform the targets (in float64), then cast to float32
        if self.target_transform == "auto":
            from taffy.data import RegressionTargetTransform

            self.target_transform_ = RegressionTargetTransform.fit(y)
            y = self.target_transform_.transform(y)
        else:
            self.target_transform_ = None
        y = np.asarray(y, dtype=np.float32)

        # Warn and flatten 2D column-vector y
        if y.ndim == 2 and y.shape[1] == 1:
            from sklearn.exceptions import DataConversionWarning

            warnings.warn(
                "A column-vector y was passed when a 1d array was expected. Please change "
                "the shape of y to (n_samples, ), for example using ravel().",
                DataConversionWarning,
                stacklevel=2,
            )
            y = y.ravel()
        if y.ndim != 1:
            raise ValueError(f"y must be one-dimensional, got shape {y.shape}.")

        self._resolve_device()

        self.n_samples_in_ = _num_samples(X)
        self._build_inference_config()

        self._load_model()
        self.model_.to(self.device_)

        # Standardize target values
        self.y_scaler_ = StandardScaler()
        y_scaled = self.y_scaler_.fit_transform(y.reshape(-1, 1)).flatten()

        # Prepare features: DataFrames with the support-fitted canonicalizer, arrays as given
        if _is_pandas_df(X):
            from taffy.data import FrameCanonicalizer

            self.frame_canonicalizer_ = FrameCanonicalizer()
            X = self.frame_canonicalizer_.fit_transform(X)
        else:
            self.frame_canonicalizer_ = None

        self.X_encoder_ = TransformToNumerical(verbose=self.verbose)
        X = self.X_encoder_.fit_transform(X)

        # Fit ensemble generator to create multiple dataset views
        self.ensemble_generator_ = EnsembleGenerator(
            classification=False,
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods or ["none", "power"],
            feat_shuffle_method=self.feat_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            random_state=self.random_state,
        )
        self.ensemble_generator_.fit(X, y_scaled)

        self.model_kv_cache_ = None
        if self.kv_cache:
            if self.kv_cache is True or self.kv_cache == "kv":
                self.cache_mode_ = "kv"
            elif self.kv_cache == "repr":
                self.cache_mode_ = "repr"
            else:
                raise ValueError(f"Invalid kv_cache value '{self.kv_cache}'. Expected False, True, 'kv', or 'repr'.")
            self._build_kv_cache()

        return self

    def _build_kv_cache(self) -> None:
        """Pre-compute KV caches for the training data of every ensemble batch."""

        # X=None is required in transform() even though it is the default value
        # because sklearn's _SetOutputMixin wraps transform() with a signature
        # that enforces X as a positional argument.
        train_data = self.ensemble_generator_.transform(X=None, mode="train")
        self.model_kv_cache_ = OrderedDict()

        for norm_method, (Xs, ys) in train_data.items():
            batch_size = self.batch_size or Xs.shape[0]
            n_batches = int(np.ceil(Xs.shape[0] / batch_size))
            Xs_split = np.array_split(Xs, n_batches)
            ys_split = np.array_split(ys, n_batches)

            caches = []
            for X_batch, y_batch in zip(Xs_split, ys_split):
                X_batch = torch.from_numpy(X_batch).float().to(self.device_)
                y_batch = torch.from_numpy(y_batch).float().to(self.device_)
                with torch.no_grad():
                    self.model_.predict_stats_with_cache(
                        X_train=X_batch,
                        y_train=y_batch,
                        use_cache=False,
                        store_cache=True,
                        cache_mode=self.cache_mode_,
                        inference_config=self.inference_config_,
                    )
                caches.append(self.model_._cache)
                self.model_.clear_cache()

            # Merge all batch caches into a single cache
            self.model_kv_cache_[norm_method] = TaffyCache.concat(caches)

    @staticmethod
    def _collect(out, output_type: List[str], results: Dict[str, list]) -> None:
        if isinstance(out, dict):
            for key in output_type:
                results[key].append(out[key].float().cpu().numpy())
        else:
            results[output_type[0]].append(out.float().cpu().numpy())

    def _batch_forward(
        self,
        Xs: np.ndarray,
        ys: np.ndarray,
        output_type: List[str],
        alphas: Optional[List[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Run the model on the ensemble members in batches of ``batch_size``.

        Parameters
        ----------
        Xs : np.ndarray
            Features of shape ``(n_members, n_train + n_test, n_features)``.

        ys : np.ndarray
            Standardized training targets of shape ``(n_members, n_train)``.

        output_type : list of str
            Requested outputs (see :meth:`predict`).

        alphas : list of float or None, default=None
            Quantile levels for ``"quantiles"``.

        Returns
        -------
        dict of str to np.ndarray
            Model outputs per requested type, concatenated over batches.
        """
        batch_size = self.batch_size or Xs.shape[0]
        n_batches = int(np.ceil(Xs.shape[0] / batch_size))
        Xs = np.array_split(Xs, n_batches)
        ys = np.array_split(ys, n_batches)

        results = {key: [] for key in output_type}
        for X_batch, y_batch in zip(Xs, ys):
            X_batch = torch.from_numpy(X_batch).float().to(self.device_)
            y_batch = torch.from_numpy(y_batch).float().to(self.device_)

            with torch.no_grad():
                out = self.model_.predict_stats(
                    X_batch,
                    y_batch,
                    output_type=output_type,
                    alphas=alphas,
                    inference_config=self.inference_config_,
                )
                self._collect(out, output_type, results)

        return {key: np.concatenate(value, axis=0) for key, value in results.items()}

    def _batch_forward_with_cache(
        self,
        Xs: np.ndarray,
        kv_cache: TaffyCache,
        output_type: List[str],
        alphas: Optional[List[float]] = None,
    ) -> Dict[str, np.ndarray]:
        """Run the model on test data only, using the pre-computed KV cache.

        Parameters
        ----------
        Xs : np.ndarray
            Test features of shape ``(n_members, n_test, n_features)``.

        kv_cache : TaffyCache
            Cache of all ensemble members of one normalization method; it is
            sliced along the batch dimension to match each batch.

        output_type : list of str
            Requested outputs (see :meth:`predict`).

        alphas : list of float or None, default=None
            Quantile levels for ``"quantiles"``.

        Returns
        -------
        dict of str to np.ndarray
            Model outputs per requested type, concatenated over batches.
        """
        n_total = Xs.shape[0]
        batch_size = self.batch_size or n_total
        n_batches = int(np.ceil(n_total / batch_size))
        Xs_split = np.array_split(Xs, n_batches)

        results = {key: [] for key in output_type}
        offset = 0
        for X_batch in Xs_split:
            bs = X_batch.shape[0]
            cache_subset = kv_cache.slice_batch(offset, offset + bs)
            offset += bs

            X_batch = torch.from_numpy(X_batch).float().to(self.device_)
            with torch.no_grad():
                out = self.model_.predict_stats_with_cache(
                    X_test=X_batch,
                    output_type=output_type,
                    alphas=alphas,
                    cache=cache_subset,
                    inference_config=self.inference_config_,
                )
                self._collect(out, output_type, results)

        return {key: np.concatenate(value, axis=0) for key, value in results.items()}

    def predict(
        self, X, output_type: str | List[str] = "mean", alphas: Optional[List[float]] = None
    ) -> np.ndarray | Dict[str, np.ndarray]:
        """Predict target values.

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Test features, in the same format as in ``fit``. Columns that are
            entirely missing are treated as masked features and left out of
            inference.

        output_type : str or list of str, default="mean"
            What to return:

            - ``"mean"``: mean of the predicted distribution;
            - ``"median"``: median of the predicted distribution;
            - ``"quantiles"``: quantiles at the levels ``alphas``;
            - ``"raw_quantiles"``: the quantiles output directly by the model;
            - ``"variance"``: variance of the predicted quantiles (only
              available with ``target_transform=None``);
            - a list of the above, to get several outputs at once.

            With a target transform, every output is computed on the model
            scale and mapped back to target units through the inverse transform
            (the mean is therefore the inverse transform of the model-scale
            mean).

        alphas : list of float or None, default=None
            Quantile levels for ``"quantiles"``. None uses
            ``[0.1, 0.2, ..., 0.9]``.

        Returns
        -------
        np.ndarray or dict of str to np.ndarray
            An array of shape ``(n_samples,)`` for ``"mean"``, ``"median"`` and
            ``"variance"``, or ``(n_samples, n_quantiles)`` for quantiles. For
            a list of output types, a dict keyed by output type.
        """
        self._check_can_predict(X)

        output_type = [output_type] if isinstance(output_type, str) else list(output_type)
        if self.target_transform_ is not None and "variance" in output_type:
            raise ValueError(
                "output_type='variance' is not available with a target transform, because a variance cannot be "
                "mapped back through it. Use quantiles, or set target_transform=None."
            )

        with self._torch_threads():
            # Preserve DataFrame structure to retain column names and types for correct feature transformation
            X = validate_data(self, X, reset=False, dtype=None, skip_check_array=True)
            if self.frame_canonicalizer_ is not None:
                X = self.frame_canonicalizer_.transform(X)

            X, feature_mask = self._mask_all_nan_columns(X)
            X = self.X_encoder_.transform(X)

            # Skip KV cache when features are masked
            use_cache = self.model_kv_cache_ is not None and feature_mask is None

            results = {key: [] for key in output_type}
            if use_cache:
                # Forward only test data and reuse the pre-computed cache for training data
                test_data = self.ensemble_generator_.transform(X, mode="test")
                for norm_method, (Xs_test,) in test_data.items():
                    kv_cache = self.model_kv_cache_[norm_method]
                    batch_out = self._batch_forward_with_cache(Xs_test, kv_cache, output_type=output_type, alphas=alphas)
                    for key in output_type:
                        results[key].append(batch_out[key])
            else:
                # Forward both training and test data
                data = self.ensemble_generator_.transform(X, mode="both", feature_mask=feature_mask)
                for Xs, ys in data.values():
                    batch_out = self._batch_forward(Xs, ys, output_type=output_type, alphas=alphas)
                    for key in output_type:
                        results[key].append(batch_out[key])

        # Concatenate across ensemble members, undo the standardization and average
        final_results = {}
        for key in output_type:
            arr = np.concatenate(results[key], axis=0)
            if key == "variance":
                # A variance scales with the square of the standardization scale
                arr = arr * self.y_scaler_.scale_[0] ** 2
            else:
                arr = self.y_scaler_.inverse_transform(arr.reshape(-1, 1)).reshape(arr.shape)
            pred = np.mean(arr, axis=0)
            if self.target_transform_ is not None:
                pred = self.target_transform_.inverse_transform(pred)
            final_results[key] = pred

        if len(output_type) == 1:
            return final_results[output_type[0]]

        return final_results

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
