"""Settings of the standard (linear) Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass

from ...method import KalmanFilterMethod
from ..extended.settings import ExtendedKalmanFilterSettings


@dataclass(frozen=True)
class LinearKalmanFilterSettings(ExtendedKalmanFilterSettings, method=KalmanFilterMethod.LINEAR):
    """
    Settings of :class:`LinearKalmanFilter`.

    Attributes
    ----------
    fading_memory_factor : float
        Covariance inflation applied before each prediction (``>= 1``).
    covariance_update : CovarianceUpdate
        Form of the posterior covariance update.
    """
