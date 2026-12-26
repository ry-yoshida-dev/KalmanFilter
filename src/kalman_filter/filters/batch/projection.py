"""Predicted measurements of a batch of independent filters."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import Float64Array


@dataclass(frozen=True)
class BatchProjection:
    """
    Predicted measurements and innovation covariances of ``N`` estimates.

    Attributes
    ----------
    z : Float64Array
        Predicted measurements ``H x`` with shape ``(N, m)``.
    S : Float64Array
        Innovation covariances ``H P H^T + R`` with shape ``(N, m, m)``.
    """

    z: Float64Array
    S: Float64Array

    def __post_init__(self) -> None:
        """Validate the fields."""
        if self.z.ndim != 2:
            raise ValueError(f"z must have shape (N, m), got {self.z.shape}")
        rows, dimension = self.z.shape
        if self.S.shape != (rows, dimension, dimension):
            raise ValueError(
                f"S must have shape {(rows, dimension, dimension)}, got {self.S.shape}"
            )

    def squared_mahalanobis(self, candidates: Float64Array) -> Float64Array:
        """
        Squared Mahalanobis distance from every estimate to every candidate.

        Compare the result with a chi-square quantile of ``m`` degrees of freedom to gate.

        Parameters
        ----------
        candidates : Float64Array
            Measurements with shape ``(M, m)``.

        Returns
        -------
        Float64Array
            Distances with shape ``(N, M)``.

        Raises
        ------
        ValueError
            If ``candidates`` does not have ``m`` columns.
        numpy.linalg.LinAlgError
            If an innovation covariance is singular.
        """
        if candidates.ndim != 2 or candidates.shape[1] != self.z.shape[1]:
            raise ValueError(
                f"candidates must have shape (M, {self.z.shape[1]}), got {candidates.shape}"
            )
        difference = candidates[None, :, :] - self.z[:, None, :]
        inverse = np.linalg.inv(self.S)
        distances: Float64Array = np.einsum("nmi,nij,nmj->nm", difference, inverse, difference)
        return distances
