"""Estimates of a batch of independent filters."""

from __future__ import annotations

from dataclasses import dataclass

from array_type import Float64Array


@dataclass(frozen=True)
class BatchEstimate:
    """
    States and covariances of ``N`` independent estimates.

    Attributes
    ----------
    x : Float64Array
        States with shape ``(N, n)``.
    P : Float64Array
        Covariances with shape ``(N, n, n)``.
    """

    x: Float64Array
    P: Float64Array

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.x.ndim != 2:
            raise ValueError(f"x must have shape (N, n), got {self.x.shape}")
        rows, dimension = self.x.shape
        if self.P.shape != (rows, dimension, dimension):
            raise ValueError(
                f"P must have shape {(rows, dimension, dimension)}, got {self.P.shape}"
            )
