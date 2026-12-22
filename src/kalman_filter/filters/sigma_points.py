"""Weighted sigma point set."""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class SigmaPoints:
    """
    Deterministic samples that match a Gaussian's mean and covariance.

    The points are stored as offsets from the mean. Filters place them with the
    motion model's :meth:`MotionModel.add`, so states with their own arithmetic
    (wrapped angles, rotations) receive the same perturbations as the covariance
    describes.

    Attributes
    ----------
    offsets : Float64Array
        Deviations from the mean with shape ``(k, n)``.
    mean_weights : Float64Array
        Weights for recovering the mean, shape ``(k,)``.
    covariance_weights : Float64Array
        Weights for recovering the covariance, shape ``(k,)``.
    """

    offsets: Float64Array
    mean_weights: Float64Array
    covariance_weights: Float64Array
