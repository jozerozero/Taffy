from __future__ import annotations

import sys
import copy
import pickle
import warnings
import multiprocessing as mp
from contextlib import contextmanager
from pathlib import Path
from typing import Optional, Tuple
from collections import OrderedDict

import numpy as np
import torch

import sklearn
from sklearn.base import BaseEstimator
from sklearn.utils.validation import check_is_fitted

from taffy.hub import load_checkpoint
from taffy.model.inference_config import InferenceConfig
from taffy.model.network import Taffy


def _check_version_compatibility(metadata: dict) -> None:
    """Warn if saved versions differ from current environment."""
    checks = [
        ("sklearn_version", sklearn.__version__, "scikit-learn"),
        ("torch_version", torch.__version__, "torch"),
        ("numpy_version", np.__version__, "numpy"),
    ]
    for key, current, name in checks:
        saved = metadata.get(key)
        if saved is not None and saved != current:
            warnings.warn(
                f"This file was saved with {name}=={saved} but you are running {name}=={current}. "
                f"This may cause errors or incorrect results.",
                UserWarning,
                stacklevel=3,
            )


class TaffyBaseEstimator(BaseEstimator):
    """Shared implementation of :class:`TaffyClassifier` and :class:`TaffyRegressor`.

    Handles device selection, inference configuration, checkpoint loading,
    CPU thread control and persistence (pickle, ``save`` / ``load``).
    Do not instantiate it directly.
    """

    #: Hugging Face repository used when ``model_path`` is None (set by subclasses).
    _default_repo: str = ""

    #: Whether the model is cast to float32 before its weights are loaded.
    _float32_model: bool = False

    def _more_tags(self):
        return dict(non_deterministic=True)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.non_deterministic = True
        return tags

    def _resolve_device(self) -> None:
        """Resolve the target device from the ``device`` parameter."""
        if self.device is None or (isinstance(self.device, str) and self.device == "auto"):
            self.device_ = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(self.device, str):
            self.device_ = torch.device(self.device)
        else:
            self.device_ = self.device

    def _resolve_amp_fa3(self) -> Tuple[bool, bool]:
        """Resolve the ``"auto"`` option of ``use_amp`` and ``use_fa3``.

        Explicit booleans are returned as given. ``"auto"`` follows a simple
        size heuristic based on ``n_samples_in_`` and ``n_features_in_``:

        +--------------------------------------+-------+-------+
        | Regime                               |  AMP  |  FA3  |
        +======================================+=======+=======+
        | Small  (n < 1024 & feat < 60)        |  off  |  off  |
        +--------------------------------------+-------+-------+
        | Medium (above small, n < 10240)      |  on   |  off  |
        +--------------------------------------+-------+-------+
        | Large  (n >= 10240)                  |  on   |  on   |
        +--------------------------------------+-------+-------+

        When ``use_amp=False`` and the data is above the small regime,
        ``use_fa3="auto"`` enables Flash Attention 3 as the accelerator.

        Returns
        -------
        use_amp : bool
            Whether to enable automatic mixed precision.

        use_fa3 : bool
            Whether to enable Flash Attention 3.
        """
        n_samples = getattr(self, "n_samples_in_", 0)
        n_features = getattr(self, "n_features_in_", 0)
        small_data = n_samples < 1024 and n_features < 60

        if self.use_amp == "auto":
            use_amp = not small_data
        else:
            use_amp = bool(self.use_amp)

        if self.use_fa3 == "auto":
            if small_data:
                use_fa3 = False
            elif not use_amp:
                use_fa3 = True
            else:
                use_fa3 = n_samples >= 10240
        else:
            use_fa3 = bool(self.use_fa3)

        return use_amp, use_fa3

    def _build_inference_config(self) -> None:
        """Build ``inference_config_`` from the init parameters.

        Called by ``fit()`` and when a persisted estimator is loaded.
        """
        use_amp, use_fa3 = self._resolve_amp_fa3()

        init_config = {
            "COL_CONFIG": {
                "device": self.device_,
                "use_amp": use_amp,
                "use_fa3": use_fa3,
                "verbose": self.verbose,
                "offload": self.offload_mode,
                "disk_offload_dir": self.disk_offload_dir,
            },
            "ROW_CONFIG": {"device": self.device_, "use_amp": use_amp, "use_fa3": use_fa3, "verbose": self.verbose},
            "ICL_CONFIG": {"device": self.device_, "use_amp": use_amp, "use_fa3": use_fa3, "verbose": self.verbose},
        }
        if self.inference_config is None:
            self.inference_config_ = InferenceConfig()
            self.inference_config_.update_from_dict(init_config)
        elif isinstance(self.inference_config, dict):
            self.inference_config_ = InferenceConfig()
            for key, value in self.inference_config.items():
                if key in init_config:
                    init_config[key].update(value)
            self.inference_config_.update_from_dict(init_config)
        else:
            self.inference_config_ = self.inference_config

    def _build_model(self, config: dict, state_dict: dict) -> Taffy:
        """Construct a :class:`Taffy` model from its configuration and weights."""
        model = Taffy(**config)
        if self._float32_model:
            model = model.float()
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model

    def _load_model(self) -> None:
        """Load the pretrained checkpoint selected by ``model_path``.

        ``model_path`` may be a local directory with ``config.json`` and
        ``model.safetensors``, a local ``.safetensors`` file with
        ``config.json`` next to it, or a Hugging Face Hub repository id. When
        it is None, the default repository of the estimator is used. Hub files
        are read from the local cache when present and downloaded only if
        ``allow_auto_download`` is True.

        Sets ``model_``, ``model_config_`` and ``model_path_``.
        """
        config, state_dict, weights_path = load_checkpoint(
            self.model_path, self._default_repo, allow_auto_download=self.allow_auto_download
        )
        self.model_path_ = weights_path
        self.model_ = self._build_model(config, state_dict)
        self.model_config_ = config

    @contextmanager
    def _torch_threads(self):
        """Temporarily set the number of PyTorch CPU threads from ``n_jobs``."""
        if self.n_jobs is None:
            yield
            return
        if self.n_jobs == 0:
            raise ValueError("n_jobs=0 is not valid. Use None, a positive integer, or a negative integer.")

        old_n_threads = torch.get_num_threads()
        n_logical_cores = mp.cpu_count()
        if self.n_jobs > 0:
            if self.n_jobs > n_logical_cores:
                warnings.warn(
                    f"Taffy got n_jobs={self.n_jobs} but there are only {n_logical_cores} logical cores available."
                    f" Only {n_logical_cores} threads will be used."
                )
            n_threads = min(n_logical_cores, self.n_jobs)
        else:
            n_threads = max(1, n_logical_cores + 1 + self.n_jobs)

        torch.set_num_threads(n_threads)
        try:
            yield
        finally:
            torch.set_num_threads(old_n_threads)

    def _check_can_predict(self, X) -> None:
        """Validate the fitted state and the dimensionality of ``X`` before prediction."""
        check_is_fitted(self)
        if isinstance(X, np.ndarray) and X.ndim == 1:
            # Reject 1D arrays to maintain sklearn compatibility
            raise ValueError("The provided input X is one-dimensional. Reshape your data.")

        has_kv_cache = getattr(self, "model_kv_cache_", None) is not None
        has_training_data = (
            hasattr(self, "ensemble_generator_") and getattr(self.ensemble_generator_, "X_", None) is not None
        )
        if not has_kv_cache and not has_training_data:
            raise RuntimeError(
                "Cannot predict: this estimator was saved without training data and has no KV cache. "
                "Predictions require either cached KV projections or the original training data. "
                "Re-fit the estimator or load from a file saved with save_training_data=True or "
                "save_kv_cache=True."
            )

    @staticmethod
    def _mask_all_nan_columns(X):
        """Find all-NaN columns of ``X`` and fill them with 0.

        All-NaN test columns are treated as masked features and excluded from
        inference (this is how SHAP-style explainers hide features).

        Returns
        -------
        X : array-like
            ``X`` itself, or a copy with the masked columns set to 0.

        feature_mask : ndarray of bool or None
            True for masked columns; None when no column is masked.
        """
        if hasattr(X, "columns"):  # DataFrame, checked without importing pandas
            feature_mask = X.isna().all(axis=0).to_numpy()
        else:
            arr = np.asarray(X)
            if np.issubdtype(arr.dtype, np.number):
                feature_mask = np.isnan(arr).all(axis=0)
            else:
                # object dtype: v != v is True only for NaN in IEEE 754, safe for strings too
                feature_mask = np.array([all(v != v for v in arr[:, i]) for i in range(arr.shape[1])])

        if not np.any(feature_mask):
            return X, None

        # Fill masked columns (on a copy) so that the feature encoders do not see NaN
        if hasattr(X, "columns"):
            X = X.copy()
            X.iloc[:, feature_mask] = 0.0
        else:
            X = arr.copy()
            X[:, feature_mask] = 0.0
        return X, feature_mask

    def __getstate__(self):
        """Customize pickle serialization.

        **Always excluded (rebuilt by ``__setstate__``):** ``model_`` (reloaded
        from the checkpoint, since inference never changes the weights),
        ``device_``, ``inference_config_`` and ``model_path_``.

        **Optional (see ``save()``):** model weights (off by default), the KV
        cache (on by default, stored on CPU) and the training data (on by
        default; can be left out when a KV cache is saved).

        **Always included:** the fitted encoders and ensemble generator, class
        or target information, all init parameters, and version metadata.
        """
        state = self.__dict__.copy()

        # Read save options set by save(), or use defaults for direct pickle
        save_model_weights = state.pop("_save_model_weights", False)
        save_kv_cache = state.pop("_save_kv_cache", True)
        save_training_data = state.pop("_save_training_data", True)

        # Always exclude device-specific and reconstructable attributes
        state.pop("device_", None)
        state.pop("inference_config_", None)
        state.pop("model_path_", None)

        if save_model_weights:
            state["_model_state_dict"] = {k: v.cpu() for k, v in self.model_.state_dict().items()}
        else:
            state.pop("model_config_", None)
        state.pop("model_", None)

        if save_kv_cache and state.get("model_kv_cache_") is not None:
            cpu_cache = OrderedDict()
            for method, cache in state["model_kv_cache_"].items():
                cpu_cache[method] = cache.to("cpu")
            state["model_kv_cache_"] = cpu_cache
        else:
            state["model_kv_cache_"] = None

        if not save_training_data:
            eg = copy.deepcopy(state["ensemble_generator_"])
            eg.X_ = None
            eg.y_ = None
            for prep in eg.preprocessors_.values():
                prep.X_transformed_ = None
            state["ensemble_generator_"] = eg

        state["_persistence_metadata"] = {
            "sklearn_version": sklearn.__version__,
            "torch_version": torch.__version__,
            "numpy_version": np.__version__,
            "python_version": sys.version,
            "saved_model_weights": save_model_weights,
            "saved_kv_cache": save_kv_cache,
            "saved_training_data": save_training_data,
        }

        return state

    def __setstate__(self, state):
        """Customize pickle deserialization: rebuild the model, device and inference config."""
        metadata = state.pop("_persistence_metadata", None)
        model_state_dict = state.pop("_model_state_dict", None)

        self.__dict__.update(state)

        if metadata:
            _check_version_compatibility(metadata)

        self._resolve_device()

        if model_state_dict is not None and hasattr(self, "model_config_"):
            # Weights were saved with the estimator
            self.model_ = self._build_model(self.model_config_, model_state_dict)
        else:
            # Reload the weights from the checkpoint
            self._load_model()
        self.model_.to(self.device_)

        self._build_inference_config()
        self._move_cache_to_device()

    def _move_cache_to_device(self) -> None:
        """Move the KV cache to the current device, upcasting to float32 if needed.

        Reduced-precision caches (float16/bfloat16, produced under AMP) are
        upcast with a warning when the target environment cannot use them
        (CPU, MPS, or CUDA without AMP).
        """
        if getattr(self, "model_kv_cache_", None) is None:
            return

        use_amp, _ = self._resolve_amp_fa3()
        # CPU and MPS do not support float16 attention; CUDA needs AMP on
        needs_upcast = self.device_.type in ("cpu", "mps") or not use_amp
        upcast_dtype = torch.float32 if needs_upcast else None

        if upcast_dtype is not None:
            first_cache = next(iter(self.model_kv_cache_.values()))
            cache_dtype = next(iter(first_cache.col_cache.kv.values())).key.dtype
            if cache_dtype != torch.float32:
                if self.device_.type in ("cpu", "mps"):
                    reason = f"{self.device_.type.upper()} does not support float16/bfloat16 attention"
                else:
                    reason = "AMP is not enabled"
                warnings.warn(
                    f"KV cache contains {cache_dtype} tensors (typically from AMP). "
                    f"Automatically upcasting to float32 because {reason}.",
                    UserWarning,
                    stacklevel=3,
                )

        device_cache = OrderedDict()
        for method, cache in self.model_kv_cache_.items():
            device_cache[method] = cache.to(self.device_, dtype=upcast_dtype)
        self.model_kv_cache_ = device_cache

    def save(
        self,
        path: str | Path,
        save_model_weights: bool = False,
        save_training_data: bool = True,
        save_kv_cache: bool = True,
    ) -> None:
        """Save the fitted estimator to a file.

        The file can be read back with the class's ``load()`` method,
        ``pickle.load()`` or ``joblib.load()``.

        Parameters
        ----------
        path : str or Path
            File path to save to.

        save_model_weights : bool, default=False
            If True, store the model weights in the file so that it is
            self-contained. If False, the weights are reloaded from
            ``model_path`` when the file is loaded.

        save_training_data : bool, default=True
            If False, leave out the training data used as in-context examples.
            Only allowed when a KV cache exists and is saved, since prediction
            needs either the cache or the training data.

        save_kv_cache : bool, default=True
            If True and a KV cache exists, store it in the file.

        Raises
        ------
        NotFittedError
            If the estimator has not been fitted.

        ValueError
            If training data is excluded without a KV cache to fall back on.
        """
        check_is_fitted(self)

        has_kv_cache = getattr(self, "model_kv_cache_", None) is not None
        if not save_training_data and not (save_kv_cache and has_kv_cache):
            raise ValueError(
                "Cannot exclude training data when KV cache is not available or not being saved. "
                "Either set save_training_data=True, or set kv_cache=True during init and save_kv_cache=True."
            )

        # Temporary flags read by __getstate__
        self._save_model_weights = save_model_weights
        self._save_kv_cache = save_kv_cache
        self._save_training_data = save_training_data
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump(self, f, protocol=5)
        finally:
            del self._save_model_weights
            del self._save_kv_cache
            del self._save_training_data

    @classmethod
    def load(cls, path: str | Path, device: Optional[str | torch.device] = None) -> TaffyBaseEstimator:
        """Load a fitted estimator saved with :meth:`save`.

        Parameters
        ----------
        path : str or Path
            File path to load from.

        device : str, torch.device or None, default=None
            Device to use after loading. If None, the estimator's ``device``
            parameter decides.

        Returns
        -------
        estimator : TaffyBaseEstimator
            The loaded, fitted estimator.
        """
        with open(path, "rb") as f:
            obj = pickle.load(f)

        if device is not None:
            obj.device = device
            obj._resolve_device()
            obj.model_.to(obj.device_)
            obj._build_inference_config()
            obj._move_cache_to_device()

        return obj

    @staticmethod
    def softmax(x: np.ndarray, axis: int = -1, temperature: float = 0.9) -> np.ndarray:
        """Softmax of ``x / temperature`` along ``axis``, computed with NumPy."""
        x = x / temperature
        # Subtract max for numerical stability
        x_max = np.max(x, axis=axis, keepdims=True)
        e_x = np.exp(x - x_max)
        return e_x / np.sum(e_x, axis=axis, keepdims=True)
