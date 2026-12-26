"""Settings of the iterated unscented Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from parameter_validator import ParameterValidator

from ...method import KalmanFilterMethod
from ..unscented.settings import UnscentedKalmanFilterSettings


@dataclass(frozen=True)
class IteratedUnscentedKalmanFilterSettings(
    UnscentedKalmanFilterSettings, method=KalmanFilterMethod.ITERATED_UNSCENTED
):
    """
    Settings of :class:`IteratedUnscentedKalmanFilter`.

    Attributes
    ----------
    fading_memory_factor : float
        Covariance inflation applied before each prediction (``>= 1``).
    sigma_point_scheme : SigmaPointSchemeConfig
        Sigma point placement; Merwe-scaled points by default.
    max_iterations : int
        Upper bound on linearizations per update; ``1`` is the plain unscented filter.
    tolerance : float
        Convergence threshold on the state change, in prior standard deviations.

    Raises
    ------
    TypeError
        If ``max_iterations`` is not an integer or ``tolerance`` not a real number.
    ValueError
        If ``max_iterations`` is smaller than 1 or ``tolerance`` is not positive.
    """

    max_iterations: int = 10
    tolerance: float = 1e-6

    @override
    def __post_init__(self) -> None:
        """Validate the fields."""
        super().__post_init__()
        ParameterValidator.require_integers(max_iterations=self.max_iterations)
        ParameterValidator.require_real_numbers(tolerance=self.tolerance)
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations must be at least 1, got {self.max_iterations}")
        if self.tolerance <= 0.0:
            raise ValueError(f"tolerance must be positive, got {self.tolerance}")
