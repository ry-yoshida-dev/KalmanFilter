"""Settings of the extended Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from parameter_validator import ParameterValidator

from ...covariance_update import CovarianceUpdate
from ...method import KalmanFilterMethod
from ...settings import KalmanFilterSettings


@dataclass(frozen=True)
class ExtendedKalmanFilterSettings(KalmanFilterSettings, method=KalmanFilterMethod.EXTENDED):
    """
    Settings of :class:`ExtendedKalmanFilter`.

    Attributes
    ----------
    fading_memory_factor : float
        Covariance inflation applied before each prediction (``>= 1``).
    covariance_update : CovarianceUpdate
        Form of the posterior covariance update.

    Raises
    ------
    TypeError
        If ``covariance_update`` is not a ``CovarianceUpdate``.
    """

    covariance_update: CovarianceUpdate = CovarianceUpdate.JOSEPH

    @override
    def __post_init__(self) -> None:
        """Validate the fields."""
        super().__post_init__()
        ParameterValidator.require_instances(
            CovarianceUpdate, covariance_update=self.covariance_update
        )
