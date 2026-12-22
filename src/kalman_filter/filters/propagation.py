"""Prior produced by one prediction."""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class Propagation:
    """
    Prior produced by one prediction.

    Attributes
    ----------
    x : Float64Array
        Predicted state ``x_{k|k-1}``.
    P : Float64Array
        Predicted covariance ``P_{k|k-1}``.
    F : Float64Array
        State transition matrix: the Jacobian of the motion model, or its
        statistical linearization for sigma point filters.
    Q : Float64Array
        Process noise covariance applied in this step.
    """

    x: Float64Array
    P: Float64Array
    F: Float64Array
    Q: Float64Array
