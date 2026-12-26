"""Standard (linear) Kalman filter."""

from __future__ import annotations

from typing import override

from array_type import Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....models import (
    KinematicMotionModel,
    LinearMeasurementModel,
    LinearMotionModel,
    MeasurementModel,
    MotionModel,
)
from ...projection import Projection
from ..extended.kalman_filter import ExtendedKalmanFilter
from .settings import LinearKalmanFilterSettings


class LinearKalmanFilter(ExtendedKalmanFilter):
    """
    Standard Kalman filter for linear-Gaussian models.

    It accepts only models given by exact matrices (:class:`LinearMotionModel`,
    :class:`KinematicMotionModel`, and :class:`LinearMeasurementModel`), so
    the result is the exact posterior and nothing is approximated. ``F`` and
    ``H`` are the models' matrices. For nonlinear models use
    :class:`ExtendedKalmanFilter` or :class:`UnscentedKalmanFilter`.

    Parameters
    ----------
    motion_model : MotionModel
        Process model; a ``LinearMotionModel`` or ``KinematicMotionModel``.
    measurement_model : MeasurementModel
        Default sensor model; a ``LinearMeasurementModel``.
    x : ArrayLike
        Initial state with shape ``(n,)``.
    P : ArrayLike
        Initial covariance with shape ``(n, n)``, or its diagonal.
    settings : LinearKalmanFilterSettings | None
        Settings, or ``None`` for the defaults (Joseph form, no fading memory).

    Raises
    ------
    TypeError
        If a model is not linear, here or in a later :meth:`update`, or
        ``settings`` is not a ``LinearKalmanFilterSettings``.
    ValueError
        If the measurement matrix does not have one column per state variable.

    Examples
    --------
    >>> motion = KinematicMotionModel.constant_velocity(["x"], noise_intensity=0.1)
    >>> sensor = LinearMeasurementModel.from_observed_states(motion.layout, ["x"], [0.5])
    >>> kf = LinearKalmanFilter(motion, sensor, x=[0.0, 0.0], P=[1.0, 1.0])
    >>> kf.predict(dt=0.1)
    >>> kf.update([0.2])
    """

    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        x: ArrayLike,
        P: ArrayLike,
        settings: LinearKalmanFilterSettings | None = None,
    ) -> None:
        resolved = LinearKalmanFilterSettings() if settings is None else settings
        ParameterValidator.require_instances(LinearKalmanFilterSettings, settings=resolved)
        self._require_linear_motion(motion_model)
        self._require_linear_measurement(measurement_model, motion_model.dimension)
        super().__init__(motion_model, measurement_model, x, P, resolved)

    @property
    @override
    def settings(self) -> LinearKalmanFilterSettings:
        """Settings of the filter."""
        return self._typed_settings(LinearKalmanFilterSettings)

    @override
    def _project(self, x: Float64Array, P: Float64Array, model: MeasurementModel) -> Projection:
        self._require_linear_measurement(model, self.motion_model.dimension)
        return super()._project(x, P, model)

    @staticmethod
    def _require_linear_motion(model: MotionModel) -> None:
        """Reject a motion model that is not given by exact matrices."""
        if not isinstance(model, LinearMotionModel | KinematicMotionModel):
            raise TypeError(
                "LinearKalmanFilter needs a LinearMotionModel or KinematicMotionModel, "
                + f"got {type(model).__name__}; use ExtendedKalmanFilter or UnscentedKalmanFilter"
            )

    @staticmethod
    def _require_linear_measurement(model: MeasurementModel, state_dimension: int) -> None:
        """Reject a measurement model that is not a matrix with one column per state variable."""
        if not isinstance(model, LinearMeasurementModel):
            raise TypeError(
                f"LinearKalmanFilter needs a LinearMeasurementModel, got {type(model).__name__}; "
                + "use ExtendedKalmanFilter or UnscentedKalmanFilter"
            )
        columns = model.measurement_matrix.shape[1]
        if columns != state_dimension:
            raise ValueError(
                f"measurement_matrix must have {state_dimension} columns (one per state variable), "
                + f"got {columns}"
            )
