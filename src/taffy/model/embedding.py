from __future__ import annotations

from typing import List, Optional
from collections import OrderedDict
import math

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from .layers import SkippableLinear, OneHotAndLinear
from .encoders import SetTransformer
from .kv_cache import KVCache
from .inference import InferenceManager
from .inference_config import MgrConfig, InferenceConfig


class ColEmbedding(nn.Module):
    """Distribution-aware, target-aware column-wise embedding.

    This module maps each cell of a table to a high-dimensional embedding while
    capturing statistical regularities within its column. Instead of separate
    embedding layers per column, a single set transformer shared by all columns
    processes each column as a set of cells:

    1. Features are grouped: group ``j`` holds features ``(j + 2**i) % H`` for
       ``i = 0, ..., feature_group_size - 1`` (circular permutation, one group per feature).
    2. Each group of cells is linearly projected into the embedding dimension.
    3. The embedded training targets are added to the training cells.
    4. The set transformer processes each column. Its inducing points attend only
       to training rows, so test rows never influence each other.

    Parameters
    ----------
    embed_dim : int
        Embedding dimension.

    num_blocks : int
        Number of induced self-attention blocks used in the set transformer.

    nhead : int
        Number of attention heads of the set transformer.

    dim_feedforward : int
        Dimension of the feedforward network of the set transformer.

    num_inds : int
        Number of inducing points used in self-attention blocks of the set transformer.

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable.

    feature_group_size : int, default=3
        Number of features per group.

    max_classes : int, default=10
        Number of classes for classification task. If 0, assumes regression task.

    reserve_cls_tokens : int, default=4
        Number of slots to reserve for CLS tokens of the row interaction, to avoid
        a later concatenation.

    ssmax : str, default="qassmax-mlp-elementwise"
        Scalable softmax used in the first attention stage of each induced
        self-attention block: ``"none"`` or ``"qassmax-mlp-elementwise"``.

    Notes
    -----
    Many-class classification: when the number of classes exceeds ``max_classes``,
    labels are decomposed into D digits via a mixed-radix representation with
    balanced bases :math:`[k_0, \\ldots, k_{D-1}]` where each :math:`k_i \\leq`
    max_classes and :math:`\\prod_i k_i \\geq` num_classes. Each digit defines a
    coarser grouping of the original classes. The set transformer is run once per
    digit, and the outputs are averaged across digits.
    """

    def __init__(
        self,
        embed_dim: int,
        num_blocks: int,
        nhead: int,
        dim_feedforward: int,
        num_inds: int,
        activation: str | callable = "gelu",
        feature_group_size: int = 3,
        max_classes: int = 10,
        reserve_cls_tokens: int = 4,
        ssmax: str = "qassmax-mlp-elementwise",
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.reserve_cls_tokens = reserve_cls_tokens
        self.feature_group_size = feature_group_size
        self.max_classes = max_classes
        self.in_linear = SkippableLinear(feature_group_size, embed_dim)

        self.tf_col = SetTransformer(
            num_blocks=num_blocks,
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            num_inds=num_inds,
            activation=activation,
            ssmax=ssmax,
        )

        if max_classes > 0:  # Classification
            self.y_encoder = OneHotAndLinear(max_classes, embed_dim)
        else:  # Regression
            self.y_encoder = nn.Linear(1, embed_dim)

        self.inference_mgr = InferenceManager(enc_name="tf_col", out_dim=embed_dim)

    def feature_grouping(self, X: Tensor) -> Tensor:
        """Group features through circular permutation.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (columns)

        Returns
        -------
        Tensor
            Grouped tensor of shape (B, T, H, feature_group_size), where group ``j``
            holds features ``(j + 2**i) % H`` for ``i = 0, ..., feature_group_size - 1``.
        """
        H = X.shape[-1]
        idxs = torch.arange(H, dtype=torch.long, device=X.device)
        return torch.stack([X[:, :, (idxs + 2**i) % H] for i in range(self.feature_group_size)], dim=-1)

    def _prepare_features(self, X: Tensor) -> Tensor:
        """Group features and reserve CLS slots: (B, T, H) -> (B, H+C, T, feature_group_size)."""
        X = self.feature_grouping(X)  # (B, T, H, group_size)
        if self.reserve_cls_tokens > 0:
            X = F.pad(X, (0, 0, self.reserve_cls_tokens, 0), value=-100.0)
        return X.transpose(1, 2)  # (B, H+C, T, group_size)

    def _compute_mixed_radix_bases(self, num_classes: int) -> List[int]:
        """Compute balanced bases for mixed-radix decomposition.

        For :math:`C >` max_classes, computes balanced bases :math:`[k_0, \\ldots, k_{D-1}]` where each
        :math:`k_i \\leq` max_classes and :math:`\\prod_i k_i \\geq C`. Each digit in the mixed-radix
        representation defines a coarser grouping of the original classes.

        For example, with num_classes=25 and max_classes=10, this method returns
        bases=[5, 5], i.e., both digits have 5 possible values.

        Detailed mapping for 25 classes with bases=[5, 5]:
        Each class label y is decomposed as (y // 5, y % 5) in mixed-radix representation:

            Class | Digit 0 (y//5) | Digit 1 (y%5)
            ------|----------------|---------------
              0   |       0        |       0
              1   |       0        |       1
              2   |       0        |       2
              3   |       0        |       3
              4   |       0        |       4
              5   |       1        |       0
              6   |       1        |       1
              ...
             24   |       4        |       4

        Each digit provides a different view (coarser grouping) of the original classes:
        - Digit 0 groups: {0-4}, {5-9}, {10-14}, {15-19}, {20-24}
        - Digit 1 groups: {0,5,10,15,20}, {1,6,11,16,21}, {2,7,12,17,22}, {3,8,13,18,23}, {4,9,14,19,24}
        Both digits have exactly 5 distinct values {0,1,2,3,4}.

        Parameters
        ----------
        num_classes : int
            Total number of unique classes.

        Returns
        -------
        List[int]
            List of bases :math:`[k_0, \\ldots, k_{D-1}]`, all <= max_classes, product >= num_classes.
        """
        if num_classes <= self.max_classes:
            return [num_classes]

        D = math.ceil(math.log(num_classes) / math.log(self.max_classes))
        k = math.ceil(num_classes ** (1.0 / D))
        k = min(k, self.max_classes)

        # If product is insufficient, increment bases one by one
        bases = [k] * D
        product = k**D
        idx = 0
        while product < num_classes and idx < D:
            if bases[idx] < self.max_classes:
                product = product // bases[idx] * (bases[idx] + 1)
                bases[idx] += 1
            idx += 1

        return bases

    def _extract_mixed_radix_digit(self, y: Tensor, digit_idx: int, bases: List[int]) -> Tensor:
        """Extract a specific digit from the mixed-radix representation of labels.

        For bases :math:`[k_0, k_1, \\ldots, k_{D-1}]`:

        .. math::

            \\text{Digit } 0 &: y \\mathbin{//} (k_1 \\cdot k_2 \\cdots k_{D-1}) \\mod k_0 \\\\
            \\text{Digit } 1 &: y \\mathbin{//} (k_2 \\cdot k_3 \\cdots k_{D-1}) \\mod k_1 \\\\
            &\\;\\vdots \\\\
            \\text{Digit } D{-}1 &: y \\mod k_{D-1}

        Parameters
        ----------
        y : Tensor
            Original class labels of shape (...).

        digit_idx : int
            Digit index.

        bases : List[int]
            List of bases :math:`[k_0, \\ldots, k_{D-1}]`.

        Returns
        -------
        Tensor
            Digit values in [0, bases[digit_idx]-1], same shape as y.
        """
        # Compute divisor: product of all bases after this digit
        divisor = 1
        for i in range(digit_idx + 1, len(bases)):
            divisor *= bases[i]

        return (y.long() // divisor) % bases[digit_idx]

    def _embed_targets(self, y_train: Tensor) -> Tensor:
        if self.max_classes > 0:
            return self.y_encoder(y_train.float())
        return self.y_encoder(y_train.unsqueeze(-1))

    def _compute_embeddings(
        self, features: Tensor, train_size: int, y_train: Tensor, embed_with_test: bool = False
    ) -> Tensor:
        """Feature embedding using a shared set transformer.

        Parameters
        ----------
        features : Tensor
            Input features of shape (..., T, feature_group_size) where:
             - ... represents arbitrary batch dimensions
             - T is the number of samples (rows)

        train_size : int
            Position to split the input into training and test data.
            Inducing points will only attend to training data (positions < train_size)
            in the set transformer to prevent information leakage from test data.

        y_train : Tensor
            Target values of shape (..., train_size).
            For classification, contains class labels. For regression, contains target values.

        embed_with_test : bool, default=False
            If True, inducing points attend to all samples (train + test).
            If False, inducing points only attend to training samples.

        Returns
        -------
        Tensor
            Embeddings of shape (..., T, E) where E is the embedding dimension.
        """

        src = self.in_linear(features)  # (..., T, in_dim) -> (..., T, E)
        isab_train_size = None if embed_with_test else train_size

        # Computed for regression too (where it is unused): the reduction's temporary GPU allocations are part of
        # the memory layout that the memory-based batch sizes of the inference manager depend on.
        num_classes = int(y_train.max().item()) + 1
        if not (self.max_classes > 0 and num_classes > self.max_classes):
            # Standard target-aware embedding
            # ``y_emb`` is deliberately bound to a name so that it stays allocated during the set transformer, as in
            # the reference implementation (this keeps the GPU memory layout, and so the batch sizes, identical).
            y_emb = self._embed_targets(y_train)
            src[..., :train_size, :] = src[..., :train_size, :] + y_emb
            return self.tf_col(src, train_size=isab_train_size)

        # Mixed-radix ensembling for many-class classification
        bases = self._compute_mixed_radix_bases(num_classes)
        num_digits = len(bases)
        src_accum = torch.zeros_like(src)
        src_with_y = src.clone()

        # Run the set transformer for each digit, accumulate, and average
        for digit_idx in range(num_digits):
            y_digit = self._extract_mixed_radix_digit(y_train, digit_idx, bases)
            y_emb = self.y_encoder(y_digit.float())
            src_with_y[..., :train_size, :] = src[..., :train_size, :] + y_emb
            src_accum = src_accum + self.tf_col(src_with_y, train_size=isab_train_size)

        return src_accum / num_digits

    def forward(
        self,
        X: Tensor,
        y_train: Tensor,
        embed_with_test: bool = False,
        mgr_config: MgrConfig = None,
    ) -> Tensor:
        """Transform input table into embeddings.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (columns)

        y_train : Tensor
            Target values for training samples of shape (B, train_size).

        embed_with_test : bool, default=False
            If True, inducing points attend to all samples (train + test) in the set transformer.
            If False, inducing points only attend to training samples.

        mgr_config : MgrConfig, default=None
            Configuration for InferenceManager.

        Returns
        -------
        Tensor
            Embeddings of shape (B, T, H+C, E) where:
             - B is the number of tables
             - T is the number of samples (rows)
             - H is the number of features (one group per feature)
             - C is the number of reserved CLS slots
             - E is embedding dimension.
        """
        if mgr_config is None:
            mgr_config = InferenceConfig().COL_CONFIG
        self.inference_mgr.configure(**mgr_config)

        train_size = y_train.shape[1]
        features = self._prepare_features(X)  # (B, H+C, T, group_size)
        y_train = y_train.unsqueeze(1).expand(-1, features.shape[1], -1)

        embeddings = self.inference_mgr(
            self._compute_embeddings,
            inputs=OrderedDict(
                [
                    ("features", features),
                    ("train_size", train_size),
                    ("y_train", y_train),
                    ("embed_with_test", embed_with_test),
                ]
            ),
        )

        return embeddings.transpose(1, 2)  # (B, T, H+C, E)

    def _compute_embeddings_with_cache(
        self,
        features: Tensor,
        col_cache: KVCache,
        train_size: Optional[int] = None,
        y_train: Optional[Tensor] = None,
        use_cache: bool = False,
        store_cache: bool = True,
    ) -> Tensor:
        """Feature embedding using a shared set transformer with KV caching.

        Parameters
        ----------
        features : Tensor
            Input features of shape (..., T, feature_group_size).

        col_cache : KVCache
            Cache object for storing/retrieving ISAB K/V projections.

        train_size : Optional[int], default=None
            Position to split the input into training and test data.

        y_train : Optional[Tensor], default=None
            Target values of shape (..., train_size). Required when
            store_cache=True; ignored when use_cache=True.

        use_cache : bool, default=False
            Whether to use cached values to avoid redundant computation.

        store_cache : bool, default=True
            Whether to store computed values in cache.

        Returns
        -------
        Tensor
            Embeddings of shape (..., T, E).
        """
        src = self.in_linear(features)

        # When using the cache, the target embedding is already baked into the
        # cached K/V projections from the store_cache pass.
        if store_cache:
            assert y_train is not None, "y_train must be provided when store_cache=True."
            src[..., :train_size, :] = src[..., :train_size, :] + self._embed_targets(y_train)

        return self.tf_col.forward_with_cache(
            src, col_cache=col_cache, train_size=train_size, use_cache=use_cache, store_cache=store_cache
        )

    def forward_with_cache(
        self,
        X: Tensor,
        col_cache: KVCache,
        y_train: Optional[Tensor] = None,
        use_cache: bool = False,
        store_cache: bool = True,
        mgr_config: MgrConfig = None,
    ) -> Tensor:
        """Transform input table into embeddings with KV caching support.

        Parameters
        ----------
        X : Tensor
            Input tensor of shape (B, T, H).

        col_cache : KVCache
            Cache object for storing/retrieving ISAB K/V projections.

        y_train : Optional[Tensor], default=None
            Target values for training samples of shape (B, train_size).
            Required when store_cache=True; ignored when use_cache=True.

        use_cache : bool, default=False
            Whether to use cached values to avoid redundant computation.

        store_cache : bool, default=True
            Whether to store computed values in cache.

        mgr_config : MgrConfig, default=None
            Configuration for InferenceManager. If None, uses the default
            COL_CONFIG from InferenceConfig.

        Returns
        -------
        Tensor
            Embeddings of shape (B, T, H+C, E).
        """

        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True")

        if store_cache:
            assert y_train is not None, "y_train must be provided when store_cache=True"
            # many-class classification is not supported with caching
            if self.max_classes > 0:
                num_classes = int(y_train.max().item()) + 1
                if num_classes > self.max_classes:
                    raise ValueError(
                        f"KV caching is not supported for classification with more classes "
                        f"({num_classes}) than max_classes ({self.max_classes}). Mixed-radix ensemble "
                        f"requires multiple forward passes which is incompatible with caching."
                    )

        if mgr_config is None:
            mgr_config = InferenceConfig().COL_CONFIG
        self.inference_mgr.configure(**mgr_config)

        features = self._prepare_features(X)  # (B, H+C, T, group_size)

        if store_cache:
            train_size = y_train.shape[1]
            y_train = y_train.unsqueeze(1).expand(-1, features.shape[1], -1)
        else:
            train_size = None
            y_train = None

        embeddings = self.inference_mgr(
            self._compute_embeddings_with_cache,
            inputs=OrderedDict(
                [
                    ("features", features),
                    ("col_cache", col_cache),
                    ("train_size", train_size),
                    ("y_train", y_train),
                    ("use_cache", use_cache),
                    ("store_cache", store_cache),
                ]
            ),
        )
        return embeddings.transpose(1, 2)
