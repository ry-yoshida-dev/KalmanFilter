"""Extended Kalman filter."""

from __future__ import annotations

from typing import override

from array_type import Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....covariance_operations import CovarianceOperations
from ....models import MeasurementModel, MotionModel
from ...covariance_update import CovarianceUpdate
from ...kalman_filter import KalmanFilter
from ...projection import Projection
from ...propagation import Propagation
from .settings import ExtendedKalmanFilterSettings


class ExtendedKalmanFilter(KalmanFilter):
    """
    Kalman filter that linearizes the models with their Jacobians.

    ``F`` and ``H`` hold the Jacobians evaluated in the latest step. With
    linear models the Jacobians are exact and the result equals
    :class:`LinearKalmanFilter`, which also checks that the models are linear.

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
    settings : ExtendedKalmanFilterSettings | None
        Settings, or ``None`` for the defaults (Joseph form, no fading memory).

    Raises
    ------
    TypeError
        If ``settings`` is not an ``ExtendedKalmanFilterSettings``.

    Examples
    --------
    >>> motion = ConstantTurnRateVelocityMotionModel(1.0, 0.1)
    >>> sensor = RangeBearingMeasurementModel([0, 1], [0.1, 0.01])
    >>> kf = ExtendedKalmanFilter(motion, sensor, x=[10, 0, 1, 0, 0], P=[1, 1, 1, 0.1, 0.01])
    >>> kf.predict(dt=0.1)
    >>> kf.update([10.1, 0.02])
    >>> kf.x, kf.P, kf.K
    """

    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        x: ArrayLike,
        P: ArrayLike,
        settings: ExtendedKalmanFilterSettings | None = None,
    ) -> None:
        resolved = ExtendedKalmanFilterSettings() if settings is None else settings
        ParameterValidator.require_instances(ExtendedKalmanFilterSettings, settings=resolved)
        super().__init__(motion_model, measurement_model, x, P, resolved)

    @property
    @override
    def settings(self) -> ExtendedKalmanFilterSettings:
        """Settings of the filter."""
        return self._typed_settings(ExtendedKalmanFilterSettings)

    @property
    def covariance_update(self) -> CovarianceUpdate:
        """Form of the posterior covariance update."""
        return self.settings.covariance_update

    @override
    def _uses_joseph_form(self) -> bool:
        return self.settings.covariance_update is CovarianceUpdate.JOSEPH

    @override
    def _propagate(
        self, x: Float64Array, P: Float64Array, dt: float, control: Float64Array | None
    ) -> Propagation:
        transition_matrix = self.motion_model.jacobian(x, dt, control)
        process_noise = self.motion_model.process_noise(x, dt)
        return Propagation(
            x=self.motion_model.transition(x, dt, control),
            P=transition_matrix @ P @ transition_matrix.T + process_noise,
            F=transition_matrix,
            Q=process_noise,
        )

    @override
    def _project(self, x: Float64Array, P: Float64Array, model: MeasurementModel) -> Projection:
        return self._linearize_at(x, P, x, model)

    def _linearize_at(
        self,
        x: Float64Array,
        P: Float64Array,
        linearization_point: Float64Array,
        model: MeasurementModel,
    ) -> Projection:
        """First-order expansion of ``model`` at ``linearization_point``, against the prior."""
        measurement_matrix = model.jacobian(linearization_point, self.motion_model.add)
        noise_covariance = model.noise_covariance(linearization_point)
        offset = self.motion_model.residual(x, linearization_point)
        cross_covariance = P @ measurement_matrix.T
        return Projection(
            z=model.measure(linearization_point) + measurement_matrix @ offset,
            S=CovarianceOperations.symmetrize(
                measurement_matrix @ cross_covariance + noise_covariance
            ),
            cross_covariance=cross_covariance,
            H=measurement_matrix,
            R=noise_covariance,
        )
