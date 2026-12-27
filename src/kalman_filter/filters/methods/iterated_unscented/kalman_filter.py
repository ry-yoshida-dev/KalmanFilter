"""Iterated unscented Kalman filter (iterated posterior linearization)."""

from __future__ import annotations

from typing import override

from array_type import BoolArray, Float64Array
from numpy.typing import ArrayLike
from parameter_validator import ParameterValidator

from ....covariance_operations import CovarianceOperations
from ....models import MeasurementModel, MotionModel
from ...projection import Projection
from ..unscented.kalman_filter import UnscentedKalmanFilter
from .settings import IteratedUnscentedKalmanFilterSettings


class IteratedUnscentedKalmanFilter(UnscentedKalmanFilter):
    """
    Unscented filter that refits the measurement model around the posterior.

    This is the iterated posterior linearization filter (IPLF): each iteration
    places sigma points on the current posterior, fits the measurement function
    by statistical linear regression ``h(x) ~ A x + b + e``, ``e ~ N(0, Omega)``,
    and redoes the update of the prior with that affine model. The fit is made
    where the posterior mass is, so precise nonlinear measurements no longer
    produce overconfident or biased estimates. The first iteration is the plain
    unscented update. ``H`` holds the slope ``A`` of the final fit and ``S``
    contains its linearization error ``Omega``.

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
    settings : IteratedUnscentedKalmanFilterSettings | None
        Settings, or ``None`` for the defaults.

    Raises
    ------
    TypeError
        If ``settings`` is not an ``IteratedUnscentedKalmanFilterSettings``.
    """

    def __init__(
        self,
        motion_model: MotionModel,
        measurement_model: MeasurementModel,
        x: ArrayLike,
        P: ArrayLike,
        settings: IteratedUnscentedKalmanFilterSettings | None = None,
    ) -> None:
        resolved = IteratedUnscentedKalmanFilterSettings() if settings is None else settings
        ParameterValidator.require_instances(
            IteratedUnscentedKalmanFilterSettings, settings=resolved
        )
        super().__init__(motion_model, measurement_model, x, P, resolved)

    @property
    @override
    def settings(self) -> IteratedUnscentedKalmanFilterSettings:
        """Settings of the filter."""
        return self._typed_settings(IteratedUnscentedKalmanFilterSettings)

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
            lambda x, P: self._fit_at(prior_x, prior_P, x, P, model),
            self.settings.max_iterations,
            self.settings.tolerance,
        )

    def _fit_at(
        self,
        x: Float64Array,
        P: Float64Array,
        linearization_x: Float64Array,
        linearization_P: Float64Array,
        model: MeasurementModel,
    ) -> Projection:
        """Statistical linear regression of ``model`` over the posterior, against the prior."""
        # The unscented projection of the posterior holds the regression: its H is the
        # slope A, and its S = A P A^T + Omega + R, so Omega + R = S - A P A^T.
        moments = self._project(linearization_x, linearization_P, model)
        slope = moments.H
        error_and_noise = CovarianceOperations.symmetrize(
            moments.S - slope @ linearization_P @ slope.T
        )
        offset = self.motion_model.residual(x, linearization_x)
        cross_covariance = P @ slope.T
        return Projection(
            z=moments.z + slope @ offset,
            S=CovarianceOperations.symmetrize(slope @ cross_covariance + error_and_noise),
            cross_covariance=cross_covariance,
            H=slope,
            R=moments.R,
        )
