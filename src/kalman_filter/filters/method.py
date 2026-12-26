"""Kalman filters that can be selected by name."""

from __future__ import annotations

from enum import Enum


class KalmanFilterMethod(Enum):
    """
    Kalman filter, written by value in a config section.

    Attributes
    ----------
    LINEAR
        Standard Kalman filter for linear models.
    EXTENDED
        Extended Kalman filter, linearizing with Jacobians.
    ITERATED_EXTENDED
        Extended Kalman filter that relinearizes the update at the posterior.
    UNSCENTED
        Unscented (sigma point) Kalman filter.
    ITERATED_UNSCENTED
        Iterated posterior linearization filter built on the unscented transform.
    """

    LINEAR = "linear"
    EXTENDED = "extended"
    ITERATED_EXTENDED = "iterated_extended"
    UNSCENTED = "unscented"
    ITERATED_UNSCENTED = "iterated_unscented"
