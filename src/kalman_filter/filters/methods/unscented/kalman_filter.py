"""Unscented (sigma point) Kalman filter."""

from __future__ import annotations

from collections.abc import Callable
from typing import override

import numpy as np
from array_type import Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....covariance_operations import CovarianceOperations
from ....models import MeasurementModel, MotionModel
from ...kalman_filter import KalmanFilter
from ...projection import Projection
from ...propagation import Propagation
from ...sigma_points import SigmaPointScheme
from .moments import TransformedMoments
from .settings import UnscentedKalmanFilterSettings


class UnscentedKalmanFilter(KalmanFilter):
    """
    Kalman filter that propagates deterministic sigma points through the models.

    It needs no Jacobians and captures nonlinearities to second order. Select
    the cubature scheme in the settings to obtain the cubature Kalman filter.
    ``F`` and ``H`` hold the statistical linearization of the models over
    the sigma points (the regression slope ``Cov(x, f(x)) P^-1``), which
    equals the models' matrices when they are linear. ``R`` is the sensor
    noise; ``S`` also contains the linearization error of the measurement.

    Parameters
    ----------
    motion_model : MotionModel
        Process model.
    measurement_model : MeasurementModel
        Default sensor model.
    x : ArrayLike
        Initial state with shape ``(n,)``.
    P : ArrayLike
        Initial covariance with shape ``(n, n)``, or its diagonal.
    settings : UnscentedKalmanFilterSettings | None
        Settings, or ``None`` for the defaults (Merwe-scaled points, no fading memory).

    Raises
    ------
    TypeError
        If ``settings`` is not an ``UnscentedKalmanFilterSettings``.

    Examples
    --------
    >>> settings = UnscentedKalmanFilterSettings(
    ...     sigma_point_scheme=SigmaPointSchemeConfig.from_scheme(CubatureSigmaPointScheme())
    ... )
    >>> kf = UnscentedKalmanFilter(motion, sensor, x=[0.0, 0.0], P=[1.0, 1.0], settings=settings)
    """

    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        x: ArrayLike,
        P: ArrayLike,
        settings: UnscentedKalmanFilterSettings | None = None,
    ) -> None:
        resolved = UnscentedKalmanFilterSettings() if settings is None else settings
        ParameterValidator.require_instances(UnscentedKalmanFilterSettings, settings=resolved)
        super().__init__(motion_model, measurement_model, x, P, resolved)
        self._sigma_point_scheme: SigmaPointScheme = resolved.sigma_point_scheme.build_scheme()

    @property
    @override
    def settings(self) -> UnscentedKalmanFilterSettings:
        """Settings of the filter."""
        return self._typed_settings(UnscentedKalmanFilterSettings)

    @property
    def sigma_point_scheme(self) -> SigmaPointScheme:
        """Sigma point placement built from the settings."""
        return self._sigma_point_scheme

    @override
    def _propagate(
        self, x: Float64Array, P: Float64Array, dt: float, control: Float64Array | None
    ) -> Propagation:
        model = self.motion_model
        moments = self._transform(
            x, P, lambda states: model.transition(states, dt, control), model.mean, model.residual
        )
        process_noise = model.process_noise(x, dt)
        return Propagation(
            x=moments.mean,
            P=moments.covariance + process_noise,
            F=self._regression_slope(P, moments.cross_covariance),
            Q=process_noise,
        )

    @override
    def _project(self, x: Float64Array, P: Float64Array, model: MeasurementModel) -> Projection:
        moments = self._transform(x, P, model.measure, model.mean, model.residual)
        noise_covariance = model.noise_covariance(x)
        return Projection(
            z=moments.mean,
            S=CovarianceOperations.symmetrize(moments.covariance + noise_covariance),
            cross_covariance=moments.cross_covariance,
            H=self._regression_slope(P, moments.cross_covariance),
            R=noise_covariance,
        )

    def _transform(
        self,
        x: Float64Array,
        P: Float64Array,
        function: Callable[[Float64Array], Float64Array],
        mean: Callable[[Float64Array, Float64Array], Float64Array],
        residual: Callable[[Float64Array, Float64Array], Float64Array],
    ) -> TransformedMoments:
        """
        Unscented transform of ``N(x, P)`` through ``function``.

        The sigma points are placed with the motion model's state arithmetic,
        and the outputs averaged and differenced with ``mean`` and ``residual``.
        """
        sigma_points = self._sigma_point_scheme.generate(P)
        count = sigma_points.offsets.shape[0]
        outputs = function(self.motion_model.add(np.tile(x, (count, 1)), sigma_points.offsets))
        output_mean = mean(outputs, sigma_points.mean_weights)
        deviation = residual(outputs, output_mean)
        weighted_deviation = deviation * sigma_points.covariance_weights[:, None]
        return TransformedMoments(
            mean=output_mean,
            covariance=weighted_deviation.T @ deviation,
            cross_covariance=sigma_points.offsets.T @ weighted_deviation,
        )

    @staticmethod
    def _regression_slope(covariance: Float64Array, cross_covariance: Float64Array) -> Float64Array:
        """
        Slope ``A`` of the statistical linear regression ``g(x) ~ A x + b``.

        ``A = C^T P^+`` for the input covariance ``P`` and the cross covariance
        ``C = Cov(x, g(x))``; the pseudo-inverse keeps exactly known components
        (zero variance) well defined.
        """
        precision = np.linalg.pinv(covariance, hermitian=True)
        slope: Float64Array = (precision @ cross_covariance).T
        return slope
