"""Moments of a Gaussian pushed through a function by the unscented transform."""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class TransformedMoments:
    """
    Output moments of the unscented transform of ``N(x, P)`` through ``g``.

    Attributes
    ----------
    mean : Float64Array
        Output mean with shape ``(m,)``.
    covariance : Float64Array
        Output covariance without added noise, with shape ``(m, m)``.
    cross_covariance : Float64Array
        Input-output cross covariance ``Cov(x, g(x))`` with shape ``(n, m)``.
    """

    mean: Float64Array
    covariance: Float64Array
    cross_covariance: Float64Array
