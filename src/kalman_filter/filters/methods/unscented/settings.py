"""Settings of the unscented Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import override

from parameter_validator import ParameterValidator

from ...method import KalmanFilterMethod
from ...settings import KalmanFilterSettings
from ...sigma_points import SigmaPointMethod, SigmaPointSchemeConfig


@dataclass(frozen=True)
class UnscentedKalmanFilterSettings(KalmanFilterSettings, method=KalmanFilterMethod.UNSCENTED):
    """
    Settings of :class:`UnscentedKalmanFilter`.

    Attributes
    ----------
    fading_memory_factor : float
        Covariance inflation applied before each prediction (``>= 1``).
    sigma_point_scheme : SigmaPointSchemeConfig
        Sigma point placement; Merwe-scaled points by default. The cubature
        scheme gives the cubature Kalman filter, Gauss-Hermite the GHKF.

    Raises
    ------
    TypeError
        If ``sigma_point_scheme`` is not a ``SigmaPointSchemeConfig``.
    """

    sigma_point_scheme: SigmaPointSchemeConfig = field(
        default_factory=lambda: SigmaPointSchemeConfig(SigmaPointMethod.MERWE_SCALED)
    )

    @override
    def __post_init__(self) -> None:
        """Validate the fields."""
        super().__post_init__()
        ParameterValidator.require_instances(
            SigmaPointSchemeConfig, sigma_point_scheme=self.sigma_point_scheme
        )
