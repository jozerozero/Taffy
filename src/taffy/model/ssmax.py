from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


SSMAX_TYPES = ("none", "qassmax-mlp-elementwise")


def _logn(n: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Compute :math:`\\log(n)` safely, avoiding fp16 overflow for large ``n``."""
    return torch.tensor(math.log(max(n, 1)), device=device, dtype=dtype)


class QASSMaxMLP(nn.Module):
    """Query-aware scalable softmax with elementwise scaling.

    Scales the queries before attention as

    .. math::

        q_{\\text{scaled}} = q \\cdot \\text{base\\_mlp}(\\log n)
        \\cdot \\bigl(1 + \\tanh(\\text{query\\_mlp}(q))\\bigr)

    where :math:`n` is the number of keys. The base MLP gives a length-dependent
    scale for every head dimension and the query MLP gives a query-dependent
    modulation. Intermediate values are clamped for numerical safety and always
    computed in float32.

    Parameters
    ----------
    num_heads : int
        Number of attention heads.

    head_dim : int
        Dimension of each attention head.

    n_hidden : int, default=64
        Number of hidden units in the MLPs.

    max_abs_base_scale : float, default=16.0
        Clamp bound for the length-dependent scale.

    max_abs_scale : float, default=16.0
        Clamp bound for the final scale.

    max_abs_query_logit : float, default=8.0
        Clamp bound for the query MLP output before the tanh.

    References
    ----------
    .. [1] "Scalable-Softmax Is Superior for Attention", https://arxiv.org/abs/2501.19399
    """

    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        n_hidden: int = 64,
        max_abs_base_scale: float = 16.0,
        max_abs_scale: float = 16.0,
        max_abs_query_logit: float = 8.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_abs_base_scale = max_abs_base_scale
        self.max_abs_scale = max_abs_scale
        self.max_abs_query_logit = max_abs_query_logit

        self.base_mlp = nn.Sequential(nn.Linear(1, n_hidden), nn.GELU(), nn.Linear(n_hidden, num_heads * head_dim))
        self.query_mlp = nn.Sequential(nn.Linear(head_dim, n_hidden), nn.GELU(), nn.Linear(n_hidden, head_dim))

        # Zero initial modulation
        nn.init.zeros_(self.query_mlp[-1].weight)
        nn.init.zeros_(self.query_mlp[-1].bias)

    def forward(self, q: torch.Tensor, n: int) -> torch.Tensor:
        """Scale the queries.

        Parameters
        ----------
        q : torch.Tensor
            Query tensor after projection, shape ``(bs, n_heads, seq_len, head_dim)``.

        n : int
            Source sequence length.

        Returns
        -------
        torch.Tensor
            Scaled query tensor, same shape and dtype as ``q``.
        """
        if q.dtype == torch.float32:
            return self._forward_float(q, n)

        q_dtype = q.dtype
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            return self._forward_float(q.float(), n).to(q_dtype)

    def _forward_float(self, q_float: torch.Tensor, n: int) -> torch.Tensor:
        logn = _logn(n, q_float.device, torch.float32).reshape(1, 1)

        # base_scales: (1, num_heads * head_dim) -> (1, num_heads, 1, head_dim)
        base_scales = self.base_mlp(logn).view(1, self.num_heads, 1, self.head_dim)
        base_scales = torch.nan_to_num(
            base_scales,
            nan=0.0,
            posinf=self.max_abs_base_scale,
            neginf=-self.max_abs_base_scale,
        ).clamp(-self.max_abs_base_scale, self.max_abs_base_scale)

        query_logits = self.query_mlp(q_float)
        query_logits = torch.nan_to_num(
            query_logits,
            nan=0.0,
            posinf=self.max_abs_query_logit,
            neginf=-self.max_abs_query_logit,
        ).clamp(-self.max_abs_query_logit, self.max_abs_query_logit)
        modulation = 1 + torch.tanh(query_logits)

        scales = torch.nan_to_num(
            base_scales * modulation,
            nan=0.0,
            posinf=self.max_abs_scale,
            neginf=-self.max_abs_scale,
        ).clamp(-self.max_abs_scale, self.max_abs_scale)

        return q_float * scales


def create_ssmax_layer(ssmax_type: str, num_heads: int, embed_dim: int) -> Optional[nn.Module]:
    """Create the scalable softmax layer for an attention module.

    Parameters
    ----------
    ssmax_type : str
        ``"none"`` (no scaling) or ``"qassmax-mlp-elementwise"``.

    num_heads : int
        Number of attention heads.

    embed_dim : int
        Total embedding dimension of the attention module.
    """
    if ssmax_type == "none":
        return None
    if ssmax_type == "qassmax-mlp-elementwise":
        return QASSMaxMLP(num_heads, embed_dim // num_heads)
    raise ValueError(f"Unknown ssmax_type={ssmax_type!r}; expected one of {SSMAX_TYPES}.")
