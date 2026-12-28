"""Linear Kalman filter steps applied to many independent estimates at once."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array
from parameter_validator import ParameterValidator

from ...covariance_operations import CovarianceOperations
from ..covariance_update import CovarianceUpdate
from .estimate import BatchEstimate
from .projection import BatchProjection


@dataclass(frozen=True)
class BatchLinearKalmanFilter:
    """
    Linear Kalman filter that predicts and corrects ``N`` independent estimates in one step.

    Unlike :class:`LinearKalmanFilter`, it holds no estimate: every step takes the states and
    covariances, so the caller keeps them in its own arrays (for example, one row per tracked
    object) and steps any subset by indexing. Matrices are given per step, either shared by every
    row or stacked with one per row, so noise that depends on each state, such as on an object's
    size, is supported.

    Parameters
    ----------
    covariance_update : CovarianceUpdate
        Form of the posterior covariance update; Joseph by default.
    fading_memory_factor : float
        Covariance inflation ``alpha >= 1``; covariances are multiplied by ``alpha^2`` before each
        prediction.

    Raises
    ------
    ValueError
        If ``fading_memory_factor`` is smaller than 1.

    Examples
    --------
    >>> kf = BatchLinearKalmanFilter()
    >>> F = np.array([[1.0, 1.0], [0.0, 1.0]])
    >>> prior = kf.predict(np.zeros((3, 2)), np.tile(np.eye(2), (3, 1, 1)), F, 0.1 * np.eye(2))
    >>> posterior = kf.update(prior.x, prior.P, np.ones((3, 1)), np.array([[1.0, 0.0]]), np.eye(1))
    """

    covariance_update: CovarianceUpdate = CovarianceUpdate.JOSEPH
    fading_memory_factor: float = 1.0

    def __post_init__(self) -> None:
        """Validate the fields."""
        ParameterValidator.require_instances(
            CovarianceUpdate, covariance_update=self.covariance_update
        )
        ParameterValidator.require_finite_numbers(fading_memory_factor=self.fading_memory_factor)
        if self.fading_memory_factor < 1.0:
            raise ValueError(f"fading_memory_factor must be >= 1, got {self.fading_memory_factor}")

    def predict(
        self, x: Float64Array, P: Float64Array, F: Float64Array, Q: Float64Array
    ) -> BatchEstimate:
        """
        Predict every estimate one step ahead.

        Parameters
        ----------
        x : Float64Array
            States with shape ``(N, n)``.
        P : Float64Array
            Covariances with shape ``(N, n, n)``.
        F : Float64Array
            Transition matrix with shape ``(n, n)``, or one per row with shape ``(N, n, n)``.
        Q : Float64Array
            Process noise covariance with shape ``(n, n)``, or one per row with shape
            ``(N, n, n)``.

        Returns
        -------
        BatchEstimate
            Prior states and covariances.

        Raises
        ------
        ValueError
            If the shapes do not match.
        """
        rows, dimension = self._validate_estimate(x, P)
        self._validate_matrix(F, "F", rows, (dimension, dimension))
        self._validate_matrix(Q, "Q", rows, (dimension, dimension))
        covariance = P * self.fading_memory_factor**2 if self.fading_memory_factor != 1.0 else P
        state = self._apply(F, x)
        predicted = F @ covariance @ np.swapaxes(F, -1, -2) + Q
        return BatchEstimate(x=state, P=CovarianceOperations.symmetrize(predicted))

    def project(
        self, x: Float64Array, P: Float64Array, H: Float64Array, R: Float64Array
    ) -> BatchProjection:
        """
        Predict the measurement of every estimate.

        Parameters
        ----------
        x : Float64Array
            States with shape ``(N, n)``.
        P : Float64Array
            Covariances with shape ``(N, n, n)``.
        H : Float64Array
            Measurement matrix with shape ``(m, n)``, or one per row with shape ``(N, m, n)``.
        R : Float64Array
            Measurement noise covariance with shape ``(m, m)``, or one per row with shape
            ``(N, m, m)``.

        Returns
        -------
        BatchProjection
            Predicted measurements and innovation covariances.

        Raises
        ------
        ValueError
            If the shapes do not match.
        """
        rows, dimension = self._validate_estimate(x, P)
        measurement_dimension = self._measurement_dimension(H, dimension)
        self._validate_matrix(H, "H", rows, (measurement_dimension, dimension))
        self._validate_matrix(R, "R", rows, (measurement_dimension, measurement_dimension))
        z = self._apply(H, x)
        S = H @ P @ np.swapaxes(H, -1, -2) + R
        return BatchProjection(
            z=z, S=CovarianceOperations.symmetrize(np.broadcast_to(S, (rows, *S.shape[-2:])).copy())
        )

    def update(
        self,
        x: Float64Array,
        P: Float64Array,
        z: Float64Array,
        H: Float64Array,
        R: Float64Array,
    ) -> BatchEstimate:
        """
        Correct every estimate with its measurement.

        NaN components of ``z`` are unobserved, and each row may miss different components; a row
        with every component missing keeps its prior.

        Parameters
        ----------
        x : Float64Array
            States with shape ``(N, n)``.
        P : Float64Array
            Covariances with shape ``(N, n, n)``.
        z : Float64Array
            Measurements with shape ``(N, m)``.
        H : Float64Array
            Measurement matrix with shape ``(m, n)``, or one per row with shape ``(N, m, n)``.
        R : Float64Array
            Measurement noise covariance with shape ``(m, m)``, or one per row with shape
            ``(N, m, m)``.

        Returns
        -------
        BatchEstimate
            Posterior states and covariances.

        Raises
        ------
        ValueError
            If the shapes do not match or ``z`` is infinite.
        numpy.linalg.LinAlgError
            If an innovation covariance is singular.
        """
        rows, dimension = self._validate_estimate(x, P)
        measurement_dimension = self._measurement_dimension(H, dimension)
        if z.shape != (rows, measurement_dimension):
            raise ValueError(f"z must have shape {(rows, measurement_dimension)}, got {z.shape}")
        if np.any(np.isinf(z)):
            raise ValueError("z must not be infinite (use NaN for missing components)")
        self._validate_matrix(H, "H", rows, (measurement_dimension, dimension))
        self._validate_matrix(R, "R", rows, (measurement_dimension, measurement_dimension))

        is_missing = np.isnan(z)
        measurement_matrix, noise = H, R
        if np.any(is_missing):
            # Zeroing a missing component's row of H and decoupling it in R with unit variance
            # gives it zero gain, which is exactly the update without that component.
            measurement_matrix = self._masked_measurement_matrix(H, is_missing)
            noise = self._masked_noise(R, is_missing)
            z = np.where(is_missing, 0.0, z)
        predicted = self._apply(measurement_matrix, x)

        cross_covariance = P @ np.swapaxes(measurement_matrix, -1, -2)
        S = CovarianceOperations.symmetrize(measurement_matrix @ cross_covariance + noise)
        solved = np.linalg.solve(S, np.swapaxes(cross_covariance, -1, -2))
        gain = np.swapaxes(solved, -1, -2)
        state = x + self._apply(gain, z - predicted)
        match self.covariance_update:
            case CovarianceUpdate.JOSEPH:
                residual = np.eye(dimension, dtype=np.float64) - gain @ measurement_matrix
                covariance = residual @ P @ np.swapaxes(residual, -1, -2)
                covariance = covariance + gain @ noise @ np.swapaxes(gain, -1, -2)
            case CovarianceUpdate.STANDARD:
                covariance = P - gain @ S @ np.swapaxes(gain, -1, -2)
        return BatchEstimate(x=state, P=CovarianceOperations.symmetrize(covariance))

    @staticmethod
    def _masked_measurement_matrix(H: Float64Array, is_missing: BoolArray) -> Float64Array:
        """Per-row measurement matrices with the rows of missing components zeroed."""
        rows = is_missing.shape[0]
        masked: Float64Array = np.where(
            is_missing[:, :, None], 0.0, np.broadcast_to(H, (rows, *H.shape[-2:]))
        )
        return masked

    @staticmethod
    def _masked_noise(R: Float64Array, is_missing: BoolArray) -> Float64Array:
        """Per-row noise covariances with missing components decoupled at unit variance."""
        rows, dimension = is_missing.shape
        is_kept = ~(is_missing[:, :, None] | is_missing[:, None, :])
        noise = np.where(is_kept, np.broadcast_to(R, (rows, dimension, dimension)), 0.0)
        masked: Float64Array = noise + np.eye(dimension, dtype=np.float64) * is_missing[:, None, :]
        return masked

    @staticmethod
    def _apply(matrix: Float64Array, vectors: Float64Array) -> Float64Array:
        """Multiply rows of ``vectors`` by a shared ``(a, b)`` or per-row ``(N, a, b)`` matrix."""
        if matrix.ndim == 2:
            shared: Float64Array = vectors @ matrix.T
            return shared
        per_row: Float64Array = (matrix @ vectors[:, :, None])[:, :, 0]
        return per_row

    @staticmethod
    def _validate_estimate(x: Float64Array, P: Float64Array) -> tuple[int, int]:
        """Return the number of rows and the state dimension of matching states and covariances."""
        if x.ndim != 2:
            raise ValueError(f"x must have shape (N, n), got {x.shape}")
        rows, dimension = x.shape
        if P.shape != (rows, dimension, dimension):
            raise ValueError(f"P must have shape {(rows, dimension, dimension)}, got {P.shape}")
        return rows, dimension

    @staticmethod
    def _measurement_dimension(H: Float64Array, dimension: int) -> int:
        """Measurement dimension of a shared or per-row measurement matrix."""
        if H.ndim not in (2, 3) or H.shape[-1] != dimension:
            raise ValueError(
                f"H must have shape (m, {dimension}) or (N, m, {dimension}), got {H.shape}"
            )
        return int(H.shape[-2])

    @staticmethod
    def _validate_matrix(
        matrix: Float64Array, name: str, rows: int, shape: tuple[int, int]
    ) -> None:
        """Check that a matrix is shared with ``shape`` or stacked per row."""
        if matrix.shape != shape and matrix.shape != (rows, *shape):
            expected = f"{shape} or {(rows, *shape)}"
            raise ValueError(f"{name} must have shape {expected}, got {matrix.shape}")
