"""Rotary positional embedding (RoPE).

Adapted from https://github.com/lucidrains/rotary-embedding-torch, keeping only the
non-interleaved variant: the head dimension is split into a first half ``[0:d//2]``
and a second half ``[d//2:d]`` that are rotated against each other.
"""

from __future__ import annotations

import torch
from torch import nn, einsum, Tensor


def rotate_half(x: Tensor) -> Tensor:
    """Rotate by splitting into contiguous halves.

    Given input ``[..., d]``, returns ``[-x2, x1]`` where ``x1 = x[..., :d/2]`` and
    ``x2 = x[..., d/2:]``.
    """
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([-x2, x1], dim=-1)


@torch.autocast("cuda", enabled=False)
def apply_rotary_emb(freqs: Tensor, t: Tensor) -> Tensor:
    """Apply rotary embeddings to a tensor.

    Computes :math:`x \\cdot \\cos(\\theta) + \\text{rotate}(x) \\cdot \\sin(\\theta)`.

    Parameters
    ----------
    freqs : Tensor
        Rotation angles of shape ``(seq_len, d // 2)``.

    t : Tensor
        Input tensor of shape ``(..., seq_len, d)``.

    Returns
    -------
    Tensor
        Rotated tensor with the same shape and dtype as ``t``.
    """
    # The operation sequence (including the unit scale and the final concatenation) is kept exactly as in the
    # reference implementation: it determines the temporary GPU allocations, which can change the memory-based
    # batch sizes of the inference manager and hence floating-point rounding.
    dtype = t.dtype
    scale = 1.0
    if t.ndim == 3:
        freqs = freqs[-t.shape[-2]:]
    rot_dim = freqs.shape[-1] * 2
    assert rot_dim <= t.shape[-1], f"feature dimension {t.shape[-1]} is smaller than the rotary dimension {rot_dim}"

    t_left = t[..., :0]
    t_middle = t[..., 0:rot_dim]
    t_right = t[..., rot_dim:]
    cos_freq = torch.cat([freqs.cos(), freqs.cos()], dim=-1) * scale
    sin_freq = torch.cat([freqs.sin(), freqs.sin()], dim=-1) * scale
    t_transformed = (t_middle * cos_freq) + (rotate_half(t_middle) * sin_freq)
    out = torch.cat((t_left, t_transformed, t_right), dim=-1)
    return out.type(dtype)


class RotaryEmbedding(nn.Module):
    """Rotary positional embeddings.

    Parameters
    ----------
    dim : int
        Dimension to rotate (the attention head dimension).

    theta : float, default=10000
        Base of the geometric frequency progression.
    """

    def __init__(self, dim: int, theta: float = 10000):
        super().__init__()
        freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.freqs = nn.Parameter(freqs, requires_grad=False)
        # Scalar buffer marking the module's device. It is kept (in this registration order) because it takes part
        # in the GPU memory layout produced by ``.to(device)``.
        self.register_buffer("dummy", torch.tensor(0), persistent=False)

    def rotate_queries_or_keys(self, t: Tensor) -> Tensor:
        """Rotate queries or keys of shape ``(..., seq_len, dim)`` by their position along ``seq_len``."""
        seq = (torch.arange(t.shape[-2], device=t.device, dtype=t.dtype) + 0) / 1.0
        freqs = einsum("..., f -> ... f", seq.type(self.freqs.dtype), self.freqs)
        return apply_rotary_emb(freqs, t)
