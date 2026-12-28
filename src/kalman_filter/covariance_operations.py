"""Covariance matrix conversion, validation, and factorization."""

from __future__ import annotations

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from scipy.linalg.lapack import dpotrf

_SYMMETRY_TOLERANCE: float = 1e-9
_SEMIDEFINITE_TOLERANCE: float = float(np.sqrt(np.finfo(np.float64).eps))


class CovarianceOperations:
    """Operations on covariance matrices shared by models and filters."""

    @staticmethod
    def parse(value: ArrayLike, name: str, dimension: int | None = None) -> Float64Array:
        """
        Convert ``value`` into a validated symmetric covariance matrix.

        A scalar or 1-D input is interpreted as the diagonal (variances).

        Parameters
        ----------
        value : ArrayLike
            Covariance matrix, or its diagonal.
        name : str
            Name of the input in error messages.
        dimension : int | None
            Required dimension, or ``None`` for any.

        Returns
        -------
        Float64Array
            The ``(n, n)`` covariance.

        Raises
        ------
        ValueError
            If the input is not square, has another dimension, or is not a valid covariance.
        """
        array = np.array(value, dtype=np.float64)
        if array.ndim == 0:
            array = array.reshape(1)
        matrix: Float64Array = np.diag(array) if array.ndim == 1 else array
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"{name} must be a square matrix or a 1-D variance vector")
        if dimension is not None and matrix.shape[0] != dimension:
            raise ValueError(f"{name} must have dimension {dimension}, got {matrix.shape[0]}")
        CovarianceOperations.validate(matrix, name)
        return matrix

    @staticmethod
    def validate(matrix: Float64Array, name: str) -> None:
        """
        Check an ``(n, n)`` covariance for finiteness, symmetry, and positive semi-definiteness.

        Parameters
        ----------
        matrix : Float64Array
            The covariance.
        name : str
            Name of the covariance in error messages.

        Raises
        ------
        ValueError
            If a value is not finite, the matrix is not symmetric, a variance is
            negative, or an eigenvalue is clearly below zero.
        """
        magnitude = float(np.max(np.abs(matrix), initial=0.0))
        if not np.isfinite(magnitude):
            raise ValueError(f"{name} must contain only finite values")
        asymmetry = float(np.max(np.abs(matrix - matrix.T), initial=0.0))
        if asymmetry > _SYMMETRY_TOLERANCE * max(magnitude, 1e-3):
            raise ValueError(f"{name} must be symmetric")
        if np.any(np.diag(matrix) < 0.0):
            raise ValueError(f"{name} must have non-negative variances on its diagonal")
        eigenvalues = np.linalg.eigvalsh(matrix)
        if float(eigenvalues[0]) < -_SEMIDEFINITE_TOLERANCE * float(np.max(np.abs(eigenvalues))):
            raise ValueError(
                f"{name} must be positive semi-definite, got eigenvalue {float(eigenvalues[0])}"
            )

    @staticmethod
    def symmetrize(matrix: Float64Array) -> Float64Array:
        """
        Symmetric part of one ``(n, n)`` or stacked ``(..., n, n)`` square matrix.

        Parameters
        ----------
        matrix : Float64Array
            The matrix or stack of matrices.

        Returns
        -------
        Float64Array
            ``(matrix + matrix^T) / 2``.
        """
        return 0.5 * (matrix + np.swapaxes(matrix, -1, -2))

    @staticmethod
    def square_root(covariance: Float64Array) -> Float64Array:
        """
        Factor ``L`` with ``L @ L.T == covariance``.

        Cholesky is used when the matrix is positive definite. Otherwise an
        eigendecomposition gives a square root of the positive semi-definite part,
        so covariances with exactly known components (zero variance) still work.

        Parameters
        ----------
        covariance : Float64Array
            Covariance with shape ``(n, n)``.

        Returns
        -------
        Float64Array
            The ``(n, n)`` factor.

        Raises
        ------
        numpy.linalg.LinAlgError
            If the matrix has an eigenvalue clearly below zero.
        """
        factor, info = dpotrf(covariance, lower=True)
        if info == 0:
            cholesky: Float64Array = factor
            return cholesky
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        scale = float(np.max(np.abs(eigenvalues), initial=0.0))
        if float(eigenvalues[0]) < -_SEMIDEFINITE_TOLERANCE * max(scale, 1.0):
            raise np.linalg.LinAlgError("covariance is not positive semi-definite")
        root: Float64Array = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
        return root
