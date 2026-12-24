from __future__ import annotations

from pathlib import Path
from collections import OrderedDict
from typing import Optional, List, Dict

import numpy as np
import torch

from sklearn.base import ClassifierMixin
from sklearn.utils.multiclass import check_classification_targets
from sklearn.preprocessing import LabelEncoder

from .base import TaffyBaseEstimator
from .preprocessing import TransformToNumerical, EnsembleGenerator
from .sklearn_utils import validate_data, _num_samples, _is_pandas_df

from taffy.hub import CLASSIFIER_REPO
from taffy.model.inference_config import InferenceConfig
from taffy.model.kv_cache import TaffyCache


class TaffyClassifier(ClassifierMixin, TaffyBaseEstimator):
    """Taffy, a tabular foundation model for in-context classification.

    The pretrained model is not trained on your data: ``fit`` stores the
    training set, and ``predict_proba`` feeds it to the model together with the
    test rows as in-context examples. Predictions are averaged over an ensemble
    of views of the data that differ in feature normalization, feature order
    and class-label order.

    The defaults reproduce the evaluation protocol of the paper.

    Parameters
    ----------
    n_estimators : int, default=32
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

    class_shuffle_method : str, default="shift"
        Class-label order of the ensemble members: ``"none"``, ``"shift"``,
        ``"random"`` or ``"latin"``.

    outlier_threshold : float, default=4.0
        Z-score threshold for clipping outlying feature values.

    softmax_temperature : float, default=0.9
        Temperature :math:`\\tau` of the final softmax, applied as
        :math:`\\text{softmax}(x / \\tau)`.

    average_logits : bool, default=True
        Average the logits (True) or the probabilities (False) of the ensemble
        members.

    support_many_classes : bool, default=True
        Allow more classes than the model supports natively, using mixed-radix
        ensembling in the column embedding and hierarchical classification in
        the in-context learning stage.

    batch_size : int or None, default=8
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

    model_path : str, Path or None, default=None
        Pretrained checkpoint: a local directory with ``config.json`` and
        ``model.safetensors``, a local ``.safetensors`` file with
        ``config.json`` next to it, or a Hugging Face Hub repository id. None
        uses the default classification repository (``taffy.hub.CLASSIFIER_REPO``).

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
        Seed for the ensemble's feature and class orderings.

    n_jobs : int or None, default=1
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

    - **pandas DataFrame**: encoded with :class:`taffy.data.FrameOrdinalEncoder`,
      fitted on the training frame. Column kinds are inferred from the values;
      numeric columns are median-imputed and other columns are ordinal-encoded
      by their sorted training vocabulary (unseen test values become -1).
    - **NumPy array**: used as given. In a test array, columns that are
      entirely NaN are treated as masked features and left out of inference,
      which is how SHAP-style explainers hide features.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Class labels seen during ``fit``.

    n_classes_ : int
        Number of classes.

    n_features_in_ : int
        Number of input features.

    n_samples_in_ : int
        Number of training samples.

    feature_names_in_ : ndarray of shape (n_features_in_,)
        Feature names seen during ``fit``; only set when ``X`` has string
        column names.

    frame_encoder_ : FrameOrdinalEncoder or None
        DataFrame encoder fitted during ``fit``; None for array input.

    X_encoder_ : TransformToNumerical
        Encoder of the (array) features into numerical values.

    y_encoder_ : LabelEncoder
        Encoder of the class labels.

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

    _default_repo = CLASSIFIER_REPO

    def __init__(
        self,
        n_estimators: int = 32,
        norm_methods: Optional[str | List[str]] = None,
        feat_shuffle_method: str = "latin",
        class_shuffle_method: str = "shift",
        outlier_threshold: float = 4.0,
        softmax_temperature: float = 0.9,
        average_logits: bool = True,
        support_many_classes: bool = True,
        batch_size: Optional[int] = 8,
        kv_cache: bool | str = False,
        model_path: Optional[str | Path] = None,
        allow_auto_download: bool = True,
        device: Optional[str | torch.device] = None,
        use_amp: bool | str = False,
        use_fa3: bool | str = False,
        offload_mode: str | bool = "auto",
        disk_offload_dir: Optional[str] = None,
        random_state: int | None = 42,
        n_jobs: Optional[int] = 1,
        verbose: bool = False,
        inference_config: Optional[InferenceConfig | Dict] = None,
    ):
        self.n_estimators = n_estimators
        self.norm_methods = norm_methods
        self.feat_shuffle_method = feat_shuffle_method
        self.class_shuffle_method = class_shuffle_method
        self.outlier_threshold = outlier_threshold
        self.softmax_temperature = softmax_temperature
        self.average_logits = average_logits
        self.support_many_classes = support_many_classes
        self.batch_size = batch_size
        self.kv_cache = kv_cache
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

    def fit(self, X, y) -> TaffyClassifier:
        """Prepare the classifier for prediction on the training data.

        Loads the pretrained model, encodes the labels and features, and builds
        the ensemble's views of the training data (plus the KV cache when
        ``kv_cache`` is enabled). The model weights are not changed.

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Training features.

        y : array-like of shape (n_samples,)
            Training labels.

        Returns
        -------
        self : TaffyClassifier
            Fitted classifier.

        Raises
        ------
        ValueError
            If there are more classes than the model supports natively and
            ``support_many_classes`` is False (or ``kv_cache`` is enabled).
        """
        if y is None:
            raise ValueError("This classifier requires y to be passed, but the target y is None.")

        X, y = validate_data(self, X, y, dtype=None, skip_check_array=True)
        check_classification_targets(y)

        self._resolve_device()

        self.n_samples_in_ = _num_samples(X)
        self._build_inference_config()

        self._load_model()
        self.model_.to(self.device_)

        # Encode class labels
        self.y_encoder_ = LabelEncoder()
        y = self.y_encoder_.fit_transform(y)
        self.classes_ = self.y_encoder_.classes_
        self.n_classes_ = len(self.y_encoder_.classes_)

        if self.n_classes_ > self.model_.max_classes:
            if self.kv_cache:
                raise ValueError(
                    f"KV caching is not supported when the number of classes ({self.n_classes_}) exceeds the max number "
                    f"of classes ({self.model_.max_classes}) natively supported by the model."
                )

            if not self.support_many_classes:
                raise ValueError(
                    f"The number of classes ({self.n_classes_}) exceeds the max number of classes ({self.model_.max_classes}) "
                    f"natively supported by the model. Consider enabling many-class support which performs mixed-radix "
                    f"ensembling during column-wise embedding and hierarchical classification during in-context learning."
                )

            if self.verbose:
                print(
                    f"The number of classes ({self.n_classes_}) exceeds the max number of classes ({self.model_.max_classes}) "
                    f"natively supported by the model. Therefore, many-class strategy is enabled to perform mixed-radix "
                    f"ensembling during column-wise embedding and hierarchical classification during in-context learning."
                )

        # Encode features: DataFrames with the support-fitted ordinal encoder, arrays as given
        if _is_pandas_df(X):
            from taffy.data import FrameOrdinalEncoder

            self.frame_encoder_ = FrameOrdinalEncoder()
            X = self.frame_encoder_.fit_transform(X)
        else:
            self.frame_encoder_ = None

        self.X_encoder_ = TransformToNumerical(verbose=self.verbose)
        X = self.X_encoder_.fit_transform(X)

        # Fit ensemble generator to create multiple dataset views
        self.ensemble_generator_ = EnsembleGenerator(
            classification=True,
            n_estimators=self.n_estimators,
            norm_methods=self.norm_methods or ["none", "power"],
            feat_shuffle_method=self.feat_shuffle_method,
            class_shuffle_method=self.class_shuffle_method,
            outlier_threshold=self.outlier_threshold,
            random_state=self.random_state,
        )
        self.ensemble_generator_.fit(X, y)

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
                    self.model_.forward_with_cache(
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

    def _batch_forward(
        self, Xs: np.ndarray, ys: np.ndarray, feature_shuffles: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Run the model on the ensemble members in batches of ``batch_size``.

        Parameters
        ----------
        Xs : np.ndarray
            Features of shape ``(n_members, n_train + n_test, n_features)``.

        ys : np.ndarray
            Training labels of shape ``(n_members, n_train)``.

        feature_shuffles : list or None, default=None
            Feature permutation of each ensemble member, or None.

        Returns
        -------
        np.ndarray
            Logits or probabilities of shape ``(n_members, n_test, n_classes)``.
        """

        batch_size = self.batch_size or Xs.shape[0]
        n_batches = int(np.ceil(Xs.shape[0] / batch_size))
        Xs = np.array_split(Xs, n_batches)
        ys = np.array_split(ys, n_batches)
        if feature_shuffles is None:
            feature_shuffles = [None] * n_batches
        else:
            feature_shuffles = np.array_split(feature_shuffles, n_batches)

        outputs = []
        for X_batch, y_batch, shuffle_batch in zip(Xs, ys, feature_shuffles):
            X_batch = torch.from_numpy(X_batch).float().to(self.device_)
            y_batch = torch.from_numpy(y_batch).float().to(self.device_)
            if shuffle_batch is not None:
                shuffle_batch = shuffle_batch.tolist()

            with torch.no_grad():
                out = self.model_(
                    X=X_batch,
                    y_train=y_batch,
                    feature_shuffles=shuffle_batch,
                    return_logits=True if self.average_logits else False,
                    softmax_temperature=self.softmax_temperature,
                    inference_config=self.inference_config_,
                )
            outputs.append(out.float().cpu().numpy())

        return np.concatenate(outputs, axis=0)

    def _batch_forward_with_cache(self, Xs: np.ndarray, kv_cache: TaffyCache) -> np.ndarray:
        """Run the model on test data only, using the pre-computed KV cache.

        Parameters
        ----------
        Xs : np.ndarray
            Test features of shape ``(n_members, n_test, n_features)``.

        kv_cache : TaffyCache
            Cache of all ensemble members of one normalization method; it is
            sliced along the batch dimension to match each batch.

        Returns
        -------
        np.ndarray
            Logits or probabilities of shape ``(n_members, n_test, n_classes)``.
        """
        n_total = Xs.shape[0]
        batch_size = self.batch_size or n_total
        n_batches = int(np.ceil(n_total / batch_size))
        Xs_split = np.array_split(Xs, n_batches)

        outputs = []
        offset = 0
        for X_batch in Xs_split:
            bs = X_batch.shape[0]
            cache_subset = kv_cache.slice_batch(offset, offset + bs)
            offset += bs

            X_batch = torch.from_numpy(X_batch).float().to(self.device_)
            with torch.no_grad():
                out = self.model_.forward_with_cache(
                    X_test=X_batch,
                    cache=cache_subset,
                    return_logits=True if self.average_logits else False,
                    softmax_temperature=self.softmax_temperature,
                    inference_config=self.inference_config_,
                )
            outputs.append(out.float().cpu().numpy())
        return np.concatenate(outputs, axis=0)

    def predict_proba(self, X) -> np.ndarray:
        """Predict class probabilities.

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Test features, in the same format as in ``fit``. For array input,
            columns that are entirely NaN are treated as masked features and
            left out of inference.

        Returns
        -------
        np.ndarray of shape (n_samples, n_classes)
            Class probabilities, columns ordered as ``classes_``.
        """
        self._check_can_predict(X)

        with self._torch_threads():
            # Preserve DataFrame structure to retain column names and types for correct feature transformation
            X = validate_data(self, X, reset=False, dtype=None, skip_check_array=True)
            if self.frame_encoder_ is not None:
                X = self.frame_encoder_.transform(X)

            X, feature_mask = self._mask_all_nan_columns(X)
            X = self.X_encoder_.transform(X)

            # Skip KV cache when features are masked
            use_cache = self.model_kv_cache_ is not None and feature_mask is None

            if use_cache:
                # Forward only test data and reuse the pre-computed cache for training data
                test_data = self.ensemble_generator_.transform(X, mode="test")
                outputs = []
                for norm_method, (Xs_test,) in test_data.items():
                    kv_cache = self.model_kv_cache_[norm_method]
                    outputs.append(self._batch_forward_with_cache(Xs_test, kv_cache))
                outputs = np.concatenate(outputs, axis=0)
            else:
                # Forward both training and test data
                data = self.ensemble_generator_.transform(X, mode="both", feature_mask=feature_mask)
                outputs = []
                for norm_method, (Xs, ys) in data.items():
                    if feature_mask is None:
                        feature_shuffles = self.ensemble_generator_.feature_shuffles_[norm_method]
                    else:
                        feature_shuffles = self.ensemble_generator_.masked_feature_shuffles_[norm_method]

                    outputs.append(self._batch_forward(Xs, ys, feature_shuffles))
                outputs = np.concatenate(outputs, axis=0)

            # Undo the class shuffles and average over ensemble members (there may be
            # fewer members than requested when the data has few features and classes)
            class_shuffles = []
            for shuffles in self.ensemble_generator_.class_shuffles_.values():
                class_shuffles.extend(shuffles)

            avg = np.zeros_like(outputs[0])
            for i, shuffle in enumerate(class_shuffles):
                avg += outputs[i][..., shuffle]
            avg /= len(class_shuffles)

            if self.average_logits:
                avg = self.softmax(avg, axis=-1, temperature=self.softmax_temperature)
            return avg / avg.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        """Predict class labels.

        Parameters
        ----------
        X : array-like or pandas DataFrame of shape (n_samples, n_features)
            Test features, as in :meth:`predict_proba`.

        Returns
        -------
        np.ndarray of shape (n_samples,)
            Predicted class labels.
        """
        proba = self.predict_proba(X)
        y = np.argmax(proba, axis=1)

        return self.y_encoder_.inverse_transform(y)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        return tags
