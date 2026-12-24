from __future__ import annotations

from typing import Optional

import torch
from torch import nn, Tensor

from .rope import RotaryEmbedding
from .layers import MultiheadAttentionBlock, InducedSelfAttentionBlock
from .kv_cache import KVCacheEntry, KVCache


class Encoder(nn.Module):
    """Stack of multihead attention blocks, optionally applied several times in a loop.

    With ``num_loops > 1`` the same stack of blocks is applied ``num_loops`` times
    (weights are shared across loops). Every loop after the first is mixed with its
    input through a gated residual,

    .. math::

        h \\leftarrow h + \\alpha_D \\cdot (\\text{blocks}(h) - h),
        \\qquad
        \\alpha_D = \\tanh\\bigl(g + 0.1 \\cdot (2\\,\\sigma(w^\\top c_D) - 1)\\bigr),

    where :math:`g` is a learned scalar gate, :math:`w` a learned weight vector, and
    :math:`c_D` a vector of statistics of the training (support) set of each table
    (see :class:`~taffy.model.dataset_stats.DatasetStatistics`). The gate therefore
    adapts the strength of the extra loops to each dataset.

    Parameters
    ----------
    num_blocks : int
        Number of multihead attention blocks in the stack.

    d_model : int
        Model dimension.

    nhead : int
        Number of attention heads and should be a divisor of ``d_model``.

    dim_feedforward : int
        Dimension of the feedforward network in each block.

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable.

    use_rope : bool, default=False
        Whether to use rotary positional encoding.

    rope_base : float, default=100000
        A base scaling factor for rotary position encoding.

    ssmax : str, default="none"
        Scalable softmax used in every block: ``"none"`` or ``"qassmax-mlp-elementwise"``.

    num_loops : int, default=1
        Number of times the stack of blocks is applied.

    loop_context_dim : Optional[int], default=None
        Dimension of the per-table context vector that conditions the loop gate.
        Required when ``num_loops > 1``.
    """

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        activation: str | callable = "gelu",
        use_rope: bool = False,
        rope_base: float = 100000,
        ssmax: str = "none",
        num_loops: int = 1,
        loop_context_dim: Optional[int] = None,
    ):
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if num_loops > 1 and loop_context_dim is None:
            raise ValueError("loop_context_dim is required when num_loops > 1")

        self.blocks = nn.ModuleList(
            [
                MultiheadAttentionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    activation=activation,
                    ssmax=ssmax,
                )
                for _ in range(num_blocks)
            ]
        )
        self.rope = RotaryEmbedding(dim=d_model // nhead, theta=rope_base) if use_rope else None

        self.num_loops = int(num_loops)
        if self.num_loops > 1:
            # g and w of the loop gate. With zero initialization every extra loop
            # starts as an identity map.
            self.shared_depth_gate = nn.Parameter(torch.zeros(()))
            self.shared_depth_condition_weight = nn.Parameter(torch.zeros(int(loop_context_dim)))
        else:
            self.register_parameter("shared_depth_gate", None)
            self.register_parameter("shared_depth_condition_weight", None)

    def _loop_gate(self, dataset_context: Optional[Tensor], reference: Tensor) -> Tensor:
        """Per-table residual gate of shape (B, 1, 1) for the loops after the first."""
        if dataset_context is None:
            raise ValueError("dataset_context is required when num_loops > 1")
        weight = self.shared_depth_condition_weight
        context = dataset_context.to(device=weight.device, dtype=weight.dtype)
        if context.ndim != 2 or context.shape[-1] != weight.numel():
            raise ValueError(
                f"dataset_context must have shape [B, {weight.numel()}], got {tuple(context.shape)}"
            )
        support_logit = (context * weight).sum(dim=-1)
        bounded_support = 0.1 * (2.0 * torch.sigmoid(support_logit) - 1.0)
        return torch.tanh(self.shared_depth_gate + bounded_support).view(-1, 1, 1).to(dtype=reference.dtype)

    def forward(
        self,
        src: Tensor,
        train_size: Optional[int] = None,
        dataset_context: Optional[Tensor] = None,
    ) -> Tensor:
        """Process input through the (looped) stack of blocks.

        Parameters
        ----------
        src : Tensor
            Input tensor of shape (..., seq_len, d_model).

        train_size : Optional[int], default=None
            Positive integer indicating the number of training samples.
            When provided, queries attend only to the first ``train_size``
            positions. Used in the ICL transformer where only training
            samples serve as context.

        dataset_context : Optional[Tensor], default=None
            Per-table context of shape (B, loop_context_dim) for the loop gate.
            Required when ``num_loops > 1``.

        Returns
        -------
        Tensor
            Output tensor with same shape as ``src``.
        """
        out = src
        for loop_idx in range(self.num_loops):
            previous = out
            for block in self.blocks:
                out = block(q=out, train_size=train_size, rope=self.rope)
            if loop_idx > 0:
                gate = self._loop_gate(dataset_context, out)
                out = previous + gate * (out - previous)

        return out

    def forward_with_cache(
        self,
        src: Tensor,
        icl_cache: KVCache,
        train_size: Optional[int] = None,
        use_cache: bool = False,
        store_cache: bool = True,
        dataset_context: Optional[Tensor] = None,
    ) -> Tensor:
        """Process input through the (looped) stack of blocks with KV caching support.

        1. If ``store_cache=True``, this method processes the full sequence and
           stores K/V projections from training data (positions
           ``[0:train_size]``) at each layer of each loop.

        2. If ``use_cache=True``, this method assumes ``src`` only contains test
           data and uses cached K/V from training data for attention at each layer.

        Parameters
        ----------
        src : Tensor
            Input tensor of shape (..., seq_len, d_model).

        icl_cache : KVCache
            Cache object for storing/retrieving K/V projections per layer and loop.

        train_size : Optional[int], default=None
            Positive integer indicating the number of training samples.
            When provided, queries attend only to the first ``train_size``
            positions.

        use_cache : bool, default=False
            Whether to use cached values to avoid redundant computation.

        store_cache : bool, default=True
            Whether to store computed values in cache.

        dataset_context : Optional[Tensor], default=None
            Per-table context of shape (B, loop_context_dim) for the loop gate.
            Required when ``num_loops > 1``.

        Returns
        -------
        Tensor
            Output tensor with same shape as ``src``.
        """

        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True")

        if store_cache and train_size is None:
            raise ValueError("train_size must be provided when store_cache=True")

        out = src
        for loop_idx in range(self.num_loops):
            previous = out
            for layer_idx, block in enumerate(self.blocks):
                cache_idx = loop_idx * len(self.blocks) + layer_idx
                if use_cache:
                    out = block(q=out, rope=self.rope, cached_kv=icl_cache.kv[cache_idx])
                else:
                    out, k_proj, v_proj = block(q=out, train_size=train_size, rope=self.rope, need_kv=True)
                    icl_cache.kv[cache_idx] = KVCacheEntry(key=k_proj, value=v_proj)
            if loop_idx > 0:
                gate = self._loop_gate(dataset_context, out)
                out = previous + gate * (out - previous)

        return out


class SetTransformer(nn.Module):
    """Stack of induced self-attention blocks.

    A set transformer uses induced self-attention mechanism to efficiently
    process variable-sized sets while maintaining permutation invariance.

    Parameters
    ----------
    num_blocks : int
        Number of induced self-attention blocks in the stack.

    d_model : int
        Model dimension.

    nhead : int
        Number of attention heads and should be a divisor of ``d_model``.

    dim_feedforward : int
        Dimension of the feedforward network in each block.

    num_inds : int, default=16
        Number of inducing points used in self-attention blocks.

    activation : str or unary callable, default="gelu"
        The activation function used in the feedforward network, can be
        either string ("relu" or "gelu") or unary callable.

    ssmax : str, default="none"
        Scalable softmax used in the first attention stage of each induced
        self-attention block: ``"none"`` or ``"qassmax-mlp-elementwise"``.

    References
    ----------
    .. [1] Lee et al. "Set Transformer: A Framework for Attention-based
           Permutation-Invariant Neural Networks", ICML 2019
    """

    def __init__(
        self,
        num_blocks: int,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        num_inds: int = 16,
        activation: str | callable = "gelu",
        ssmax: str = "none",
    ):
        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by nhead ({nhead})")

        self.blocks = nn.ModuleList(
            [
                InducedSelfAttentionBlock(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    num_inds=num_inds,
                    activation=activation,
                    ssmax=ssmax,
                )
                for _ in range(num_blocks)
            ]
        )

    def forward(self, src: Tensor, train_size: Optional[int] = None) -> Tensor:
        """Process input through the stacked blocks.

        Parameters
        ----------
        src : Tensor
            Input tensor of shape (..., seq_len, d_model).

        train_size : Optional[int], default=None
            Position to split the input into training and test data. When provided,
            inducing points will only attend to training data in the first attention
            stage of induced self-attention blocks to prevent information leakage.

        Returns
        -------
        Tensor
            Output tensor with same shape as ``src``.
        """
        out = src
        for block in self.blocks:
            out = block(out, train_size)

        return out

    def forward_with_cache(
        self,
        src: Tensor,
        col_cache: KVCache,
        train_size: Optional[int] = None,
        use_cache: bool = False,
        store_cache: bool = True,
    ) -> Tensor:
        """Process input through the stacked ISAB blocks with KV caching support.

        Each block has two attention stages:

        1. Stage 1: Inducing points attend to training data, producing ``hidden``.
        2. Stage 2: Input attends to ``hidden``, producing the output.

        The K/V projections of ``hidden`` used in Stage 2 are cached, which allows
        test samples to reuse them without recomputing Stage 1.

        If ``store_cache=True``, this method:

        - Runs Stage 1: inducing points attend to training data to produce ``hidden``.
        - Caches K/V projections of ``hidden`` for each block.
        - Runs Stage 2: all samples attend to ``hidden``.

        If ``use_cache=True``, this method:

        - Skips Stage 1 (uses cached K/V from ``hidden``).
        - Runs Stage 2: test samples attend to cached K/V.

        Parameters
        ----------
        src : Tensor
            Input tensor of shape (..., seq_len, d_model).

        col_cache : KVCache
            Cache object for storing/retrieving K/V projections of ``hidden``.

        train_size : Optional[int], default=None
            Position to split the input into training and test data. If storing
            cache, it must be provided to ensure the cache is populated with
            training data correctly. If using cache, it is ignored.

        use_cache : bool, default=False
            Whether to use cached values to avoid redundant computation.

        store_cache : bool, default=True
            Whether to store computed values in cache.

        Returns
        -------
        Tensor
            Output tensor with same shape as ``src``.
        """

        if use_cache == store_cache:
            raise ValueError("Exactly one of use_cache or store_cache must be True")

        if store_cache and train_size is None:
            raise ValueError("train_size must be provided when store_cache=True")

        out = src
        for block_idx, block in enumerate(self.blocks):
            out = block.forward_with_cache(out, col_cache, block_idx, train_size, use_cache, store_cache)

        return out
