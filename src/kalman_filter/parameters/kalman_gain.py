"""Kalman gain ``K``."""

from __future__ import annotations

from dataclasses import dataclass

from .parameter import KalmanFilterParameter


@dataclass(eq=False, repr=False)
class KalmanGain(KalmanFilterParameter):
    """
    Kalman gain ``K`` of the latest update.

    Attributes
    ----------
    value : Float64Array
        Gain with shape ``(n, observed)``.
    """
