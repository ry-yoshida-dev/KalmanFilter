"""Iterated extended Kalman filter."""

from __future__ import annotations

from typing import override

from array_type import BoolArray, Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....models import MeasurementModel, MotionModel
from ..extended.kalman_filter import ExtendedKalmanFilter
from .settings import IteratedExtendedKalmanFilterSettings


class IteratedExtendedKalmanFilter(ExtendedKalmanFilter):
    """
    Extended Kalman filter that relinearizes the measurement model at the posterior.

    Each update is a Gauss-Newton search for the maximum a posteriori state:
    the measurement Jacobian is re-evaluated at the latest estimate until it
    stops moving. This removes most of the EKF's bias when the measurement is
    strongly nonlinear and precise. ``H``, ``y``, ``S``, and ``K`` refer to the
    final linearization. With a linear measurement model it equals the
    extended filter.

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
    settings : IteratedExtendedKalmanFilterSettings | None
        Settings, or ``None`` for the defaults.

    Raises
    ------
    TypeError
        If ``settings`` is not an ``IteratedExtendedKalmanFilterSettings``.
    """

    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        x: ArrayLike,
        P: ArrayLike,
        settings: IteratedExtendedKalmanFilterSettings | None = None,
    ) -> None:
        resolved = IteratedExtendedKalmanFilterSettings() if settings is None else settings
        ParameterValidator.require_instances(
            IteratedExtendedKalmanFilterSettings, settings=resolved
        )
        super().__init__(motion_model, measurement_model, x, P, resolved)

    @property
    @override
    def settings(self) -> IteratedExtendedKalmanFilterSettings:
        """Settings of the filter."""
        return self._typed_settings(IteratedExtendedKalmanFilterSettings)

    @property
    def max_iterations(self) -> int:
        """Upper bound on linearizations per update."""
        return self.settings.max_iterations

    @property
    def tolerance(self) -> float:
        """Convergence threshold on the state change, in prior standard deviations."""
        return self.settings.tolerance

    @override
    def _correct(
        self, observation: Float64Array, is_observed: BoolArray, model: MeasurementModel
    ) -> None:
        prior_x, prior_P = self._state, self._covariance
        self._iterate_correction(
            observation,
            is_observed,
            model,
            lambda x, _: self._linearize_at(prior_x, prior_P, x, model),
            self.settings.max_iterations,
            self.settings.tolerance,
        )
