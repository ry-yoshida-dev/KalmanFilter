"""Predicted measurement of a state estimate."""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class Projection:
    """
    Predicted measurement of the prior, expressed as an affine model of the state.

    Attributes
    ----------
    z : Float64Array
        Expected measurement with shape ``(m,)``.
    S : Float64Array
        Innovation covariance with shape ``(m, m)``.
    cross_covariance : Float64Array
        State-measurement cross covariance ``P H^T`` with shape ``(n, m)``.
    H : Float64Array
        Measurement matrix with shape ``(m, n)``: the Jacobian of the
        measurement model, or its statistical linearization for sigma point
        filters.
    R : Float64Array
        Measurement noise covariance of the sensor with shape ``(m, m)``.
    """

    z: Float64Array
    S: Float64Array
    cross_covariance: Float64Array
    H: Float64Array
    R: Float64Array
