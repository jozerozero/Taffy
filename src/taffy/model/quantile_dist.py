from typing import List, Tuple, Optional

import torch
from torch import nn, Tensor
from torch.distributions import Distribution


class QuantileDistributionConfig:
    """Numerical constants of :class:`QuantileDistribution`.

    TOL : float, default=1e-6
        General numerical tolerance for avoiding division by zero and log(0).

    MIN_BETA, MAX_BETA : float, default=0.01, 100.0
        Bounds of the exponential tail scale :math:`\\beta`; they prevent degenerate
        (zero-width) and overflowing tails.

    TAIL_QUANTILES_FOR_ESTIMATION : int, default=20
        Number of outer quantiles on each side used to estimate the tail scale.
    """

    TOL: float = 1e-6
    MIN_BETA: float = 0.01
    MAX_BETA: float = 100.0
    TAIL_QUANTILES_FOR_ESTIMATION: int = 20


def enforce_monotonicity(quantiles: Tensor, method: str = "sort") -> Tensor:
    """Enforce monotonicity of quantiles to fix crossing.

    Parameters
    ----------
    quantiles : Tensor
        Predicted quantiles that may have crossing violations.
        Shape: ``(*batch_shape, num_quantiles)``.

    method : str, default="sort"
        Method for fixing crossing:

        - ``"sort"``: Sort values (fast, default)
        - ``"cummax"``: Cumulative maximum (fast but distorts distribution)

    Returns
    -------
    Tensor
        Monotonically non-decreasing quantiles.
        Shape: ``(*batch_shape, num_quantiles)``.
    """
    if method == "cummax":
        return torch.cummax(quantiles, dim=-1).values
    elif method == "sort":
        return torch.sort(quantiles, dim=-1).values
    else:
        raise ValueError(f"Unknown method: {method}. Use 'cummax' or 'sort'.")


def estimate_exp_tail_params(
    quantiles: Tensor,
    alpha_levels: Tensor,
    num_tail_quantiles: int = 20,
) -> Tuple[Tensor, Tensor]:
    """Estimate exponential tail parameters using log-space linear regression.

    For exponential tails:

    .. math::

        \\text{Left:} \\quad Q(\\alpha) = \\beta_L \\cdot \\ln(\\alpha) + c_L

        \\text{Right:} \\quad Q(\\alpha) = -\\beta_R \\cdot \\ln(1 - \\alpha) + c_R

    We estimate :math:`\\beta` by regressing :math:`Q` against
    :math:`\\ln(\\alpha)` (or :math:`\\ln(1 - \\alpha)` for right tail).

    Parameters
    ----------
    quantiles : Tensor
        Quantile values after monotonicity correction.
        Shape: ``(*batch_shape, num_quantiles)``.

    alpha_levels : Tensor
        Probability levels corresponding to quantiles.
        Shape: ``(num_quantiles,)``.

    num_tail_quantiles : int, default=20
        Number of quantiles in each tail to use for estimation.

    Returns
    -------
    beta_l : Tensor
        Left tail scale parameter. Shape: ``(*batch_shape,)``.

    beta_r : Tensor
        Right tail scale parameter. Shape: ``(*batch_shape,)``.
    """
    cfg = QuantileDistributionConfig
    n = quantiles.shape[-1]
    k = min(num_tail_quantiles, n // 4)

    # === Left tail: Q(α) = β_L·ln(α) + c_L ===
    alpha_left = alpha_levels[:k]
    q_left = quantiles[..., :k]  # Shape: (*batch_shape, k)

    # Log-transform alpha
    ln_alpha_left = torch.log(alpha_left.clamp(min=cfg.TOL))  # Shape: (k,)

    # Linear regression: β = Cov(Q, ln(α)) / Var(ln(α))
    ln_alpha_mean = ln_alpha_left.mean()
    ln_alpha_centered = ln_alpha_left - ln_alpha_mean  # Shape: (k,)

    q_left_mean = q_left.mean(dim=-1, keepdim=True)  # Shape: (*batch_shape, 1)
    q_left_centered = q_left - q_left_mean  # Shape: (*batch_shape, k)

    # Compute covariance and variance
    cov_left = (q_left_centered * ln_alpha_centered).mean(dim=-1)  # Shape: (*batch_shape,)
    var_ln_alpha_left = (ln_alpha_centered**2).mean()  # Scalar

    beta_l = cov_left / var_ln_alpha_left.clamp(min=cfg.TOL)
    beta_l = torch.clamp(beta_l.abs(), min=cfg.MIN_BETA, max=cfg.MAX_BETA)

    # === Right tail: Q(α) = -β_R·ln(1-α) + c_R ===
    alpha_right = alpha_levels[-k:]
    q_right = quantiles[..., -k:]  # Shape: (*batch_shape, k)

    # Log-transform (1 - alpha)
    ln_one_minus_alpha = torch.log((1 - alpha_right).clamp(min=cfg.TOL))  # Shape: (k,)

    # Linear regression
    ln_1ma_mean = ln_one_minus_alpha.mean()
    ln_1ma_centered = ln_one_minus_alpha - ln_1ma_mean

    q_right_mean = q_right.mean(dim=-1, keepdim=True)
    q_right_centered = q_right - q_right_mean

    cov_right = (q_right_centered * ln_1ma_centered).mean(dim=-1)
    var_ln_1ma = (ln_1ma_centered**2).mean()

    # Note: Q = -β·ln(1-α) + c, so coefficient is -β
    beta_r = -cov_right / var_ln_1ma.clamp(min=cfg.TOL)
    beta_r = torch.clamp(beta_r.abs(), min=cfg.MIN_BETA, max=cfg.MAX_BETA)

    return beta_l, beta_r


class QuantileDistribution(Distribution):
    """Probability distribution constructed from predicted quantiles.

    Wraps a set of predicted quantiles into a proper distribution with:

    - Monotonicity enforcement (fixes quantile crossing)
    - Exponential tail extrapolation with parameters inferred from the outer quantiles
    - The quantile function (inverse CDF) at arbitrary probability levels

    Parameters
    ----------
    quantiles : Tensor
        Predicted quantile values.
        Shape: ``(*batch_shape, num_quantiles)``.

    alpha_levels : Tensor, optional
        Probability levels corresponding to each quantile.
        Shape: ``(num_quantiles,)``.
        Default: ``linspace(0.0, 1.0, num_quantiles + 2)[1:-1]``.

    fix_crossing : bool, default=True
        Whether to enforce monotonicity to fix quantile crossing.

    crossing_method : str, default="sort"
        Method for fixing crossing: ``"sort"`` or ``"cummax"``.
    """

    arg_constraints = {}
    support = torch.distributions.constraints.real
    has_rsample = False

    def __init__(
        self,
        quantiles: Tensor,
        alpha_levels: Optional[Tensor] = None,
        fix_crossing: bool = True,
        crossing_method: str = "sort",
    ):
        self.cfg = QuantileDistributionConfig
        self.tol = self.cfg.TOL

        # Store shapes
        self._batch_shape = quantiles.shape[:-1]
        self.num_quantiles = quantiles.shape[-1]

        # Default alpha levels
        if alpha_levels is None:
            alpha_levels = torch.linspace(
                0.0, 1.0, self.num_quantiles + 2, device=quantiles.device, dtype=quantiles.dtype
            )[1:-1]
        self.alpha_levels = alpha_levels

        # Fix quantile crossing
        if fix_crossing:
            quantiles = enforce_monotonicity(quantiles, method=crossing_method)

        self.quantiles = quantiles

        # Setup internal structures
        self._setup_spline()
        self._setup_tails()

        super().__init__(batch_shape=self._batch_shape, validate_args=False)

    def _setup_spline(self):
        """Setup linear spline segments between quantile knots.

        Creates segment boundaries and slopes for piecewise linear interpolation.
        """
        # Expand alpha_levels for batch operations
        alpha = self.alpha_levels
        while alpha.dim() < len(self._batch_shape) + 1:
            alpha = alpha.unsqueeze(0)
        alpha = alpha.expand(*self._batch_shape, -1)

        # Segment boundaries: (*batch_shape, num_segments) where num_segments = num_quantiles - 1
        self.alpha_lo = alpha[..., :-1]  # α_i for segment i
        self.alpha_hi = alpha[..., 1:]  # α_{i+1} for segment i
        self.q_lo = self.quantiles[..., :-1]  # Q(α_i)
        self.q_hi = self.quantiles[..., 1:]  # Q(α_{i+1})

        # Segment properties
        self.delta_alpha = self.alpha_hi - self.alpha_lo  # Shape: (*batch_shape, num_segments)
        self.delta_q = self.q_hi - self.q_lo
        self.slopes = self.delta_q / torch.clamp(self.delta_alpha, min=self.tol)

        self.num_segments = self.num_quantiles - 1

        # Boundary values (scalars for alpha, tensors for q)
        self.alpha_l = self.alpha_levels[0].item()
        self.alpha_r = self.alpha_levels[-1].item()
        self.q_l = self.quantiles[..., 0]  # Shape: (*batch_shape,)
        self.q_r = self.quantiles[..., -1]  # Shape: (*batch_shape,)

        # 1D boundaries for searchsorted (same value for all batch elements)
        self.alpha_lo_1d = self.alpha_levels[:-1]  # (S,)
        self.alpha_hi_1d = self.alpha_levels[1:]  # (S,)

    def _setup_tails(self):
        """Setup tail parameters inferred from boundary quantiles."""
        cfg = self.cfg
        device = self.quantiles.device
        dtype = self.quantiles.dtype

        num_tail_q = cfg.TAIL_QUANTILES_FOR_ESTIMATION

        # Estimate β using log-space regression
        self.beta_l, self.beta_r = estimate_exp_tail_params(
            self.quantiles,
            self.alpha_levels,
            num_tail_quantiles=num_tail_q,
        )

        # Compute tail coefficients
        # Left: Q(α) = a_l·ln(α) + b_l where a_l = β_l
        alpha_l_safe = max(self.alpha_l, self.tol)
        self.tail_a_l = self.beta_l
        self.tail_b_l = self.q_l - self.tail_a_l * torch.log(torch.tensor(alpha_l_safe, device=device, dtype=dtype))

        # Right: Q(α) = a_r·ln(1-α) + b_r where a_r = -β_r
        alpha_r_safe = min(self.alpha_r, 1 - self.tol)
        self.tail_a_r = -self.beta_r
        self.tail_b_r = self.q_r - self.tail_a_r * torch.log(
            torch.tensor(1 - alpha_r_safe, device=device, dtype=dtype)
        )

    def icdf(self, alpha: Tensor) -> Tensor:
        """Compute quantile function :math:`Q(\\alpha) = F^{-1}(\\alpha)`.

        Parameters
        ----------
        alpha : Tensor
            Probability levels at which to evaluate quantiles.
            Shape: scalar, ``(n,)``, or ``(*batch_shape, n)``.

            If shape is ``(n,)``, broadcasts to ``(*batch_shape, n)``.
            If shape is ``(*batch_shape, n)``, must match distribution batch shape.

        Returns
        -------
        Tensor
            Quantile values :math:`Q(\\alpha)`.
            Shape: ``(*batch_shape, n)`` or ``(*batch_shape,)`` if alpha is scalar.
        """

        squeeze_output = False
        if alpha.dim() == 0:
            alpha = alpha.unsqueeze(0)
            squeeze_output = True

        alpha_shape = alpha.shape

        # Expand alpha for batch dimensions if needed
        if alpha.dim() == 1:
            # Shape (n,) -> (*batch_shape, n)
            alpha_expanded = alpha
            for _ in range(len(self._batch_shape)):
                alpha_expanded = alpha_expanded.unsqueeze(0)
            alpha_expanded = alpha_expanded.expand(*self._batch_shape, *alpha_shape)
        else:
            alpha_expanded = alpha

        # Compute in each region
        q_left = self._icdf_left_tail(alpha_expanded)
        q_right = self._icdf_right_tail(alpha_expanded)
        q_spline = self._icdf_spline(alpha_expanded)

        # Select based on region
        result = torch.where(
            alpha_expanded < self.alpha_l, q_left, torch.where(alpha_expanded > self.alpha_r, q_right, q_spline)
        )

        if squeeze_output:
            result = result.squeeze(-1)

        return result

    def _expand_to_alpha(self, param: Tensor, alpha: Tensor) -> Tensor:
        """Expand batch parameter to match alpha shape.

        Parameters
        ----------
        param : Tensor
            Parameter with shape ``(*batch_shape,)`` or ``(*batch_shape, k)``.

        alpha : Tensor
            Target tensor with shape ``(*batch_shape, n)``.

        Returns
        -------
        Tensor
            Expanded parameter matching alpha shape.
        """
        n_expand = alpha.dim() - param.dim()
        result = param
        for _ in range(n_expand):
            result = result.unsqueeze(-1)
        return result.expand_as(alpha)

    def _icdf_left_tail(self, alpha: Tensor) -> Tensor:
        """Left tail quantile :math:`Q(\\alpha)` for :math:`\\alpha < \\alpha_L`."""
        a = self._expand_to_alpha(self.tail_a_l, alpha)
        b = self._expand_to_alpha(self.tail_b_l, alpha)
        alpha_safe = torch.clamp(alpha, min=self.tol)
        return a * torch.log(alpha_safe) + b

    def _icdf_right_tail(self, alpha: Tensor) -> Tensor:
        """Right tail quantile :math:`Q(\\alpha)` for :math:`\\alpha > \\alpha_R`."""
        a = self._expand_to_alpha(self.tail_a_r, alpha)
        b = self._expand_to_alpha(self.tail_b_r, alpha)
        one_m_alpha = torch.clamp(1 - alpha, min=self.tol)
        return a * torch.log(one_m_alpha) + b


    def _icdf_spline(self, alpha: Tensor) -> Tensor:
        """Piecewise linear quantile interpolation for :math:`\\alpha_L \\le \\alpha \\le \\alpha_R`.

        Parameters
        ----------
        alpha : Tensor
            Shape: ``(*batch_shape, n)``.

        Returns
        -------
        Tensor
            Shape: ``(*batch_shape, n)``.
        """
        seg_idx = (
            torch.searchsorted(
                self.alpha_lo_1d.contiguous(),
                alpha.contiguous(),
                right=True,
            )
            - 1
        )
        seg_idx = seg_idx.clamp(0, self.num_segments - 1)  # (*batch_shape, n)

        q_lo_g = self.q_lo.gather(-1, seg_idx)
        q_hi_g = self.q_hi.gather(-1, seg_idx)
        alpha_lo_g = self.alpha_lo.gather(-1, seg_idx)
        alpha_hi_g = self.alpha_hi.gather(-1, seg_idx)

        t = (alpha - alpha_lo_g) / (alpha_hi_g - alpha_lo_g).clamp(min=self.tol)
        result = q_lo_g + t.clamp(0.0, 1.0) * (q_hi_g - q_lo_g)

        q_r_exp = self._expand_to_alpha(self.q_r, alpha)
        return torch.where(alpha >= self.alpha_r, q_r_exp, result)


class QuantileToDistribution(nn.Module):
    """Module wrapper that converts predicted quantiles to QuantileDistribution.

    Wraps the model's predicted quantiles into a distribution whose quantile
    function can be evaluated at arbitrary probability levels.

    Parameters
    ----------
    alpha_levels : List[float] or Tensor, optional
        The quantile levels corresponding to predictions.
        Default: ``linspace(0.0, 1.0, num_quantiles + 2)[1:-1]``.

    num_quantiles : int, default=999
        Number of quantile levels (used if ``alpha_levels`` not provided).

    fix_crossing : bool, default=True
        Whether to enforce monotonicity.

    crossing_method : str, default="sort"
        Method for fixing crossing: ``"cummax"`` or ``"sort"``.
    """

    def __init__(
        self,
        alpha_levels: Optional[List[float]] = None,
        num_quantiles: int = 999,
        fix_crossing: bool = True,
        crossing_method: str = "sort",
    ):
        super().__init__()

        self.fix_crossing = fix_crossing
        self.crossing_method = crossing_method

        # Register alpha levels as buffer
        if alpha_levels is None:
            self.alpha_levels = torch.linspace(0.0, 1.0, num_quantiles + 2)[1:-1]
        else:
            self.alpha_levels = torch.tensor(alpha_levels)

    def forward(self, quantiles: Tensor) -> QuantileDistribution:
        """Convert predicted quantiles to distribution.

        Parameters
        ----------
        quantiles : Tensor
            Predicted quantiles from your model.
            Shape: ``(*batch_shape, num_quantiles)``.

        Returns
        -------
        QuantileDistribution
            Distribution object with analytical methods.
        """
        return QuantileDistribution(
            quantiles=quantiles,
            alpha_levels=self.alpha_levels.to(quantiles.device, dtype=quantiles.dtype),
            fix_crossing=self.fix_crossing,
            crossing_method=self.crossing_method,
        )
